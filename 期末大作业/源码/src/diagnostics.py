"""Baseline (answer+citation only) vs Agentic multi-stage RAG diagnostics and alert merging.

STRICT ISOLATION RULE: This module NEVER reads fault_labels.json.
It only inspects SQLite tables: request_logs, documents, index_snapshots, prompt_versions.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from src.db import RagOpsDB


def _extract_numbers(text: str) -> List[str]:
    """Extract numeric tokens (including decimals and percentages) for lightweight factual consistency check."""
    return re.findall(r"\d+(?:\.\d+)?%?", text)


def _date_in_range(query_date: str, eff_from: str, eff_to: str) -> bool:
    return eff_from <= query_date <= eff_to


class BaselineAnswerCitationDiagnoser:
    """Baseline diagnoser: inspects ONLY Stage 4 (final answer and citations)."""

    def __init__(self, db: RagOpsDB, latest_doc_version: str = "doc_v2") -> None:
        self.db = db
        self.latest_doc_version = latest_doc_version

    def diagnose(self, request_record: Dict[str, Any]) -> Dict[str, Any]:
        answer = request_record["answer_text"]
        citations = request_record["cited_chunk_ids"]
        query_date = request_record["query_date"]

        if not citations:
            return {
                "request_id": request_record["request_id"],
                "question_id": request_record["question_id"],
                "predicted_fault_type": "unknown_missing_citation",
                "earliest_stage": "answer_citation",
                "evidence": "回答中未包含任何段落编号引用。",
            }

        # Check cited chunks against latest document catalog
        stale_cites = []
        valid_docs = []
        for cid in citations:
            doc = self.db.get_document_chunk(self.latest_doc_version, cid)
            if doc is None:
                stale_cites.append(cid)
            elif not _date_in_range(query_date, doc["effective_from"], doc["effective_to"]):
                stale_cites.append(cid)
            else:
                valid_docs.append(doc)

        if stale_cites:
            # Baseline CANNOT inspect index_version or candidates/context, so it blindly guesses stale_index
            return {
                "request_id": request_record["request_id"],
                "question_id": request_record["question_id"],
                "predicted_fault_type": "stale_index",
                "earliest_stage": "answer_citation",
                "evidence": f"引用段落 {stale_cites} 在问题日期 {query_date} 已失效（仅凭答案与引用无法区分旧索引或上下文丢弃）。",
            }

        # Check numeric contradiction between answer and cited valid chunks
        if valid_docs:
            cited_text = " ".join(d["text"] for d in valid_docs)
            cited_nums = set(_extract_numbers(cited_text))
            ans_nums = set(_extract_numbers(answer))
            # Filter out year/month/day numbers like 2026, 2024, 5, 1
            date_noise = {"2024", "2025", "2026", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}
            meaningful_ans_nums = ans_nums - date_noise
            meaningful_cited_nums = cited_nums - date_noise
            if meaningful_ans_nums and meaningful_cited_nums and not (meaningful_ans_nums & meaningful_cited_nums):
                return {
                    "request_id": request_record["request_id"],
                    "question_id": request_record["question_id"],
                    "predicted_fault_type": "generation_stale",
                    "earliest_stage": "generation",
                    "evidence": f"引用段落 {citations} 有效，但回答数值 {sorted(meaningful_ans_nums)} 与引用原文数值 {sorted(meaningful_cited_nums)} 冲突。",
                }
            # Also check negation mismatch for publication requirement (C02)
            if "取消" in cited_text and ("须" in answer or "必须" in answer) and "取消" not in answer and "不再" not in answer:
                return {
                    "request_id": request_record["request_id"],
                    "question_id": request_record["question_id"],
                    "predicted_fault_type": "generation_stale",
                    "earliest_stage": "generation",
                    "evidence": f"引用段落 {citations} 明确已取消硬性发表要求，但回答仍坚持必须发表论文。",
                }

        return {
            "request_id": request_record["request_id"],
            "question_id": request_record["question_id"],
            "predicted_fault_type": "normal",
            "earliest_stage": "none",
            "evidence": f"引用段落 {citations} 在 {query_date} 有效且未检测到明显数值冲突。",
        }


class AgenticMultiStageDiagnoser:
    """Multi-stage agentic diagnoser inspecting Stage 1 (index) -> Stage 2 (candidates) -> Stage 3 (context) -> Stage 4 (answer)."""

    def __init__(self, db: RagOpsDB, latest_doc_version: str = "doc_v2") -> None:
        self.db = db
        self.latest_doc_version = latest_doc_version

    def _has_factual_conflict_with_context(self, request_record: Dict[str, Any]) -> Tuple[bool, str]:
        answer = request_record["answer_text"]
        ctx_ids = request_record["context_chunk_ids"]
        query_date = request_record["query_date"]

        # Retrieve authoritative text of chunks actually passed in final context
        valid_ctx_docs = []
        for cid in ctx_ids:
            doc = self.db.get_document_chunk(self.latest_doc_version, cid)
            if doc and _date_in_range(query_date, doc["effective_from"], doc["effective_to"]):
                valid_ctx_docs.append(doc)

        if not valid_ctx_docs:
            return False, ""

        # Check top relevant valid context doc (first in context_chunk_ids that is valid)
        primary_doc = valid_ctx_docs[0]
        primary_text = primary_doc["text"]

        # Check if answer contradicts primary_doc by matching its superseded sibling clause in doc_v2
        clause_group = primary_doc["clause_group"]
        all_v2 = self.db.get_documents(self.latest_doc_version)
        sibling_expired = [
            d
            for d in all_v2
            if d["clause_group"] == clause_group
            and d["chunk_id"] != primary_doc["chunk_id"]
            and not _date_in_range(query_date, d["effective_from"], d["effective_to"])
        ]

        date_noise = {"2024", "2025", "2026", "01", "02", "03", "04", "05", "06", "09", "10", "11", "12"}
        ans_nums = set(_extract_numbers(answer)) - date_noise
        primary_nums = set(_extract_numbers(primary_text)) - date_noise

        for exp_doc in sibling_expired:
            exp_nums = set(_extract_numbers(exp_doc["text"])) - date_noise
            only_exp_nums = exp_nums - primary_nums
            only_primary_nums = primary_nums - exp_nums
            if only_exp_nums and (ans_nums & only_exp_nums) and not (ans_nums & only_primary_nums):
                return (
                    True,
                    f"最终上下文已包含现行段落 [{primary_doc['chunk_id']}]，但回答采用了已失效旧段落 [{exp_doc['chunk_id']}] 的数值 {sorted(ans_nums & only_exp_nums)}。",
                )
            # Semantic check for C02 (paper requirement cancelled vs required)
            if "取消" in primary_text and "中文核心" in exp_doc["text"]:
                has_cancel = any(k in answer for k in ("取消", "不再", "无需", "无须", "不强制", "不需要"))
                if (not has_cancel) and ("中文核心" in answer or "发表至少1篇" in answer or "发表1篇" in answer):
                    return (
                        True,
                        f"最终上下文已包含现行段落 [{primary_doc['chunk_id']}]（已取消发表硬性要求），但回答仍输出旧条款内容。",
                    )

        return False, ""

    def diagnose(self, request_record: Dict[str, Any]) -> Dict[str, Any]:
        req_id = request_record["request_id"]
        q_id = request_record["question_id"]
        query_date = request_record["query_date"]
        idx_ver = request_record["index_version"]
        doc_ver = request_record["doc_version"]
        candidates = request_record["candidates"]
        ctx_ids = request_record["context_chunk_ids"]
        dropped = request_record["dropped_chunks"]
        citations = request_record["cited_chunk_ids"]

        stage_trace: List[Dict[str, Any]] = []

        # Stage 1: Inspect document & index snapshot version
        snap = self.db.get_index_snapshot(idx_ver)
        latest_docs = {d["chunk_id"]: d for d in self.db.get_documents(self.latest_doc_version)}
        is_stale_doc_version = doc_ver != self.latest_doc_version

        # Check whether any top candidate or cited chunk from this request has been superseded in latest_doc_version
        superseded_clauses = []
        for c in candidates[:3]:
            v2_counterpart = latest_docs.get(c["chunk_id"])
            if v2_counterpart and not _date_in_range(query_date, v2_counterpart["effective_from"], v2_counterpart["effective_to"]):
                superseded_clauses.append(c["chunk_id"])

        stage_trace.append(
            {
                "stage": "1_index_snapshot",
                "index_version": idx_ver,
                "doc_version": doc_ver,
                "latest_doc_version": self.latest_doc_version,
                "superseded_top_candidates": superseded_clauses,
            }
        )

        if is_stale_doc_version and superseded_clauses:
            return {
                "request_id": req_id,
                "question_id": q_id,
                "predicted_fault_type": "stale_index",
                "earliest_stage": "index_version",
                "version_event_key": f"stale_index::{idx_ver}->{self.latest_doc_version}",
                "evidence": (
                    f"阶段1异常：请求使用旧索引 {idx_ver}（文档版本 {doc_ver}），"
                    f"候选段落 {superseded_clauses} 在最新文档 {self.latest_doc_version} 中于 {query_date} 已失效。"
                ),
                "stage_trace": stage_trace,
                "recommended_action": "local_rebuild_index",
            }

        # Stage 2 -> Stage 3: Inspect candidates vs final_context (did top valid candidate get dropped?)
        cand_ids = [c["chunk_id"] for c in candidates]
        dropped_ids = [d["chunk_id"] for d in dropped]
        top_cand_id = cand_ids[0] if cand_ids else None
        top_cand_dropped = top_cand_id is not None and top_cand_id not in ctx_ids

        # Also check if any expired chunk sneaked into final_context while a valid top candidate was dropped
        expired_in_ctx = []
        for cid in ctx_ids:
            d = latest_docs.get(cid)
            if d and not _date_in_range(query_date, d["effective_from"], d["effective_to"]):
                expired_in_ctx.append(cid)

        stage_trace.append(
            {
                "stage": "2_candidates_vs_3_context",
                "top_candidates": cand_ids[:3],
                "context_chunk_ids": ctx_ids,
                "dropped_chunks": dropped,
                "expired_in_context": expired_in_ctx,
            }
        )

        if top_cand_dropped or (dropped_ids and expired_in_ctx):
            return {
                "request_id": req_id,
                "question_id": q_id,
                "predicted_fault_type": "context_drop",
                "earliest_stage": "context_selection",
                "version_event_key": f"context_drop::{idx_ver}::rerank_truncation",
                "evidence": (
                    f"阶段2正常（索引 {idx_ver} 已召回候选 {cand_ids[:3]}），"
                    f"但阶段3异常：高排名有效段落 {top_cand_id} 在重排/截断阶段被丢弃（dropped={dropped_ids}），"
                    f"导致未进入最终上下文 {ctx_ids}。"
                ),
                "stage_trace": stage_trace,
                "recommended_action": "adjust_context_selection",
            }

        # Stage 3 -> Stage 4: Inspect final_context vs answer & prompt_version
        conflict, conflict_msg = self._has_factual_conflict_with_context(request_record)
        stage_trace.append(
            {
                "stage": "3_context_vs_4_generation",
                "prompt_version": request_record["prompt_version"],
                "cited_chunk_ids": citations,
                "factual_conflict": conflict,
            }
        )

        if conflict:
            return {
                "request_id": req_id,
                "question_id": q_id,
                "predicted_fault_type": "generation_stale",
                "earliest_stage": "generation",
                "version_event_key": f"generation_stale::{request_record['prompt_version']}",
                "evidence": f"阶段1~3均正常，阶段4异常：{conflict_msg}（当前提示词版本={request_record['prompt_version']}）。",
                "stage_trace": stage_trace,
                "recommended_action": "rollback_prompt_version",
            }

        # Note: if stale_index was used on an unchanged clause (e.g. C07-C12), the answer is still valid,
        # but we record index_version lag as an informational note if needed.
        return {
            "request_id": req_id,
            "question_id": q_id,
            "predicted_fault_type": "normal",
            "earliest_stage": "none",
            "version_event_key": "none",
            "evidence": f"四个阶段核验通过（index={idx_ver}, top1={top_cand_id}, context={ctx_ids[:2]}, cited={citations}）。",
            "stage_trace": stage_trace,
            "recommended_action": "none",
        }

    def merge_alerts(self, diagnosis_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge alerts caused by the same version/configuration change event."""
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for res in diagnosis_results:
            if res["predicted_fault_type"] == "normal":
                continue
            key = res.get("version_event_key", res["predicted_fault_type"])
            grouped[key].append(res)

        merged: List[Dict[str, Any]] = []
        for event_key, items in grouped.items():
            fault_type = items[0]["predicted_fault_type"]
            merged.append(
                {
                    "event_key": event_key,
                    "fault_type": fault_type,
                    "earliest_stage": items[0]["earliest_stage"],
                    "affected_count": len(items),
                    "affected_question_ids": sorted({x["question_id"] for x in items}),
                    "affected_request_ids": [x["request_id"] for x in items],
                    "recommended_action": items[0]["recommended_action"],
                    "sample_evidence": items[0]["evidence"],
                }
            )
        return merged

    def propose_remediation_plan(
        self,
        operator_instruction: str,
        merged_alerts: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Respond to operator instruction such as '请按新规定回答' with concrete remediation actions."""
        plans: List[Dict[str, Any]] = []
        for alert in merged_alerts:
            action = alert["recommended_action"]
            if action == "local_rebuild_index":
                plans.append(
                    {
                        "instruction": operator_instruction,
                        "event_key": alert["event_key"],
                        "action": "local_rebuild_index",
                        "target_index_version": "idx_v2_repaired",
                        "rollback_index_version": "idx_v1",
                        "description": "对受修订影响的条款执行局部向量重建并与现行未变段落合并生成新索引快照 idx_v2_repaired，保留 idx_v1 支持一键回滚。",
                    }
                )
            elif action == "adjust_context_selection":
                plans.append(
                    {
                        "instruction": operator_instruction,
                        "event_key": alert["event_key"],
                        "action": "adjust_context_selection",
                        "description": "禁用错误降权/截断规则，优先保障 Top-k 现行有效条款进入最终上下文并放宽上下文字符预算。",
                    }
                )
            elif action == "rollback_prompt_version":
                plans.append(
                    {
                        "instruction": operator_instruction,
                        "event_key": alert["event_key"],
                        "action": "rollback_prompt_version",
                        "target_prompt_version": "prompt_v2_strict",
                        "rollback_prompt_version": "prompt_v1_legacy_bias",
                        "description": "将生成提示词从带旧口径偏置的 prompt_v1_legacy_bias 回退/切换为严格忠实于上下文的 prompt_v2_strict，保留旧版本支持回退。",
                    }
                )
        return plans
