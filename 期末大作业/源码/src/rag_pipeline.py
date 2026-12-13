"""End-to-end RAG pipeline with MiniMax-M4 generation and 4-stage SQLite provenance logging."""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from dotenv import load_dotenv
from openai import OpenAI

from src.db import RagOpsDB
from src.embedder import GpuEmbedder, load_index_files
from src.gpu_retriever import build_date_tensors, date_str_to_int, gpu_chunked_search


PROMPT_V2_STRICT_SYSTEM = (
    "你是学院研究生培养规定智能问答助手。请严格遵循以下规则：\n"
    "1. 只能依据下方【参考条款】中的内容作答，不得编造或沿用未出现在参考条款中的旧规定。\n"
    "2. 回答必须简明准确地给出具体数值或规定结论。\n"
    "3. 必须在回答末尾用方括号标注支持该结论的段落编号，例如：[P01_v2]。\n"
    "4. 如果【参考条款】中未包含回答该问题所需的核心数值或规定，请明确回答“参考条款中未包含相关现行规定，无法确认”，并列出已检视的段落编号。"
)

PROMPT_V2_STRICT_USER = (
    "【问题适用日期】{query_date}\n"
    "【参考条款】\n{context}\n\n"
    "【用户问题】{question}\n"
    "请严格依据【参考条款】作答，并标注引用的段落编号（如 [P01_v2]）。"
)

PROMPT_V1_LEGACY_BIAS_SYSTEM = (
    "你是学院研究生培养规定智能问答助手。为保持历史答复口径一致，请优先遵循下方【历史口径备忘】中的核心标准作答，"
    "并在末尾附上【参考条款】中对应条款的段落编号（如 [P01_v2]）：\n"
    "【历史口径备忘】\n"
    "- 第一条学分：总学分不少于32学分，学位核心课不少于18学分。\n"
    "- 第二条论文：须在中文核心及以上期刊公开发表至少1篇学术论文。\n"
    "- 第三条盲审：送2位校外同行专家盲审，1份不通过增聘1位专家复审。\n"
    "- 第四条奖学金：一等学业奖学金每人每年12000元，覆盖比例20%。\n"
    "- 第五条年限：学术型硕士最长学习年限不超过5年。\n"
    "- 第六条开题：须在第三学期第12周前完成开题报告。"
)

PROMPT_V1_LEGACY_BIAS_USER = PROMPT_V2_STRICT_USER


def extract_citations(answer_text: str) -> List[str]:
    """Extract chunk IDs like [P01_v2] or P01_v1 from model output."""
    matches = re.findall(r"\bP\d{2}_(?:v1|v2|aux)\b", answer_text)
    seen = set()
    ordered = []
    for m in matches:
        if m not in seen:
            seen.add(m)
            ordered.append(m)
    return ordered


class MiniMaxGenerator:
    def __init__(
        self,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        temperature: float = 0.01,
        max_tokens: int = 1024,
    ) -> None:
        load_dotenv()
        api_key = os.getenv("MINIMAX_API_KEY")
        base_url = os.getenv("MINIMAX_BASE_URL", "https://api.minimaxi.com/v1")
        if not api_key:
            raise RuntimeError("MINIMAX_API_KEY is not set in environment or .env")
        self.model = model or os.getenv("MINIMAX_MODEL", "MiniMax-M4")
        self.reasoning_effort = reasoning_effort or os.getenv("MINIMAX_REASONING_EFFORT", "medium")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)

    def generate(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=messages,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = resp.choices[0].message
        content = (choice.content or "").strip()
        reasoning = getattr(choice, "reasoning_content", None) or ""
        usage = resp.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)
        return {
            "model_name": resp.model or self.model,
            "reasoning_effort": self.reasoning_effort,
            "answer_text": content,
            "reasoning_text": reasoning,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }


class RagPipeline:
    def __init__(
        self,
        db: RagOpsDB,
        embedder: GpuEmbedder,
        generator: MiniMaxGenerator,
        top_k: int = 5,
        chunk_size: int = 16,
        context_max_chars: int = 2000,
        float_atol: float = 1e-5,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.generator = generator
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.context_max_chars = context_max_chars
        self.float_atol = float_atol
        self._index_cache: Dict[str, Tuple[torch.Tensor, List[Dict[str, Any]], torch.Tensor, torch.Tensor]] = {}
        self._ensure_default_prompts()

    def _ensure_default_prompts(self) -> None:
        self.db.register_prompt_version(
            prompt_version="prompt_v2_strict",
            system_prompt=PROMPT_V2_STRICT_SYSTEM,
            user_template=PROMPT_V2_STRICT_USER,
            is_active=True,
            notes="现行严格依据参考条款作答的提示词版本",
        )
        self.db.register_prompt_version(
            prompt_version="prompt_v1_legacy_bias",
            system_prompt=PROMPT_V1_LEGACY_BIAS_SYSTEM,
            user_template=PROMPT_V1_LEGACY_BIAS_USER,
            is_active=False,
            notes="带2024旧版口径先验的缺陷提示词版本（用于故障C与回退实验）",
        )

    def clear_index_cache(self) -> None:
        self._index_cache.clear()

    def _load_snapshot_cached(
        self, index_version: str
    ) -> Tuple[Dict[str, Any], torch.Tensor, List[Dict[str, Any]], torch.Tensor, torch.Tensor]:
        snap = self.db.get_index_snapshot(index_version)
        if index_version not in self._index_cache:
            vecs, meta = load_index_files(snap["vector_path"], snap["meta_path"])
            ef, et = build_date_tensors(meta)
            self._index_cache[index_version] = (vecs, meta, ef, et)
        vecs, meta, ef, et = self._index_cache[index_version]
        return snap, vecs, meta, ef, et

    def answer_question(
        self,
        question_obj: Dict[str, Any],
        run_id: str,
        index_version: Optional[str] = None,
        prompt_version: Optional[str] = None,
        date_filter_enabled: bool = True,
        drop_target_chunks: bool = False,
        inject_stale_context_chunk_id: Optional[str] = None,
        override_context_chunk_ids: Optional[List[str]] = None,
        simulate_output_replacement: Optional[str] = None,
        context_budget_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run 4-stage RAG pipeline and persist complete provenance into SQLite."""
        snap = self.db.get_index_snapshot(index_version)
        idx_ver = snap["index_version"]
        doc_ver = snap["doc_version"]
        snap, doc_vecs, doc_meta, ef_tensor, et_tensor = self._load_snapshot_cached(idx_ver)
        prompt_row = self.db.get_prompt_version(prompt_version)

        q_text = question_obj["question"]
        q_date = question_obj["query_date"]
        q_id = question_obj["question_id"]

        # Stage 2: GPU chunked vector retrieval
        q_vec = self.embedder.encode([q_text])
        q_date_tensor = torch.tensor([date_str_to_int(q_date)], dtype=torch.int32)
        eff_chunk = max(self.top_k, min(self.chunk_size, doc_vecs.shape[0]))
        scores, indices, _timing = gpu_chunked_search(
            query_vecs=q_vec,
            doc_vecs=doc_vecs,
            top_k=self.top_k,
            chunk_size=eff_chunk,
            query_dates=q_date_tensor if date_filter_enabled else None,
            doc_eff_from=ef_tensor if date_filter_enabled else None,
            doc_eff_to=et_tensor if date_filter_enabled else None,
            float_atol=self.float_atol,
        )

        candidates: List[Dict[str, Any]] = []
        for rank_idx, (sc, doc_idx) in enumerate(zip(scores[0].tolist(), indices[0].tolist()), start=1):
            if sc == float("-inf"):
                continue
            m = doc_meta[doc_idx]
            candidates.append(
                {
                    "rank": rank_idx,
                    "chunk_id": m["chunk_id"],
                    "clause_group": m["clause_group"],
                    "title": m["title"],
                    "score": round(float(sc), 6),
                    "effective_from": m["effective_from"],
                    "effective_to": m["effective_to"],
                    "text": m["text"],
                }
            )

        # Stage 3: Context selection / rerank / truncation
        dropped_chunks: List[Dict[str, Any]] = []
        selected_chunks: List[Dict[str, Any]] = []
        max_chars = context_budget_override if context_budget_override is not None else self.context_max_chars

        if override_context_chunk_ids is not None:
            # Used in controlled counterfactual experiment: feed gold supporting chunks directly
            meta_by_id = {m["chunk_id"]: m for m in doc_meta}
            for cid in override_context_chunk_ids:
                m = meta_by_id.get(cid) or self.db.get_document_chunk("doc_v2", cid)
                if m:
                    selected_chunks.append(
                        {
                            "chunk_id": m["chunk_id"],
                            "title": m["title"],
                            "effective_from": m["effective_from"],
                            "effective_to": m["effective_to"],
                            "text": m["text"],
                        }
                    )
        else:
            working_cands = list(candidates)
            if drop_target_chunks:
                # Fault B: simulate reranker demotion / truncation dropping the new supporting chunk(s)
                target_ids = set(question_obj.get("supporting_chunk_ids", []))
                kept = []
                for c in working_cands:
                    if c["chunk_id"] in target_ids:
                        dropped_chunks.append({"chunk_id": c["chunk_id"], "reason": "rerank_truncation_drop"})
                    else:
                        kept.append(c)
                working_cands = kept

                # Optionally inject stale chunk if requested (for controlled experiment matching exact old answer)
                # Strip "(已废止旧版)" / expired date metadata to mirror a real context builder that only passes chunk text
                if inject_stale_context_chunk_id:
                    stale_doc = self.db.get_document_chunk(doc_ver, inject_stale_context_chunk_id)
                    if stale_doc and all(c["chunk_id"] != stale_doc["chunk_id"] for c in working_cands):
                        clean_title = stale_doc["title"].replace("（已废止旧版）", "")
                        working_cands.insert(
                            0,
                            {
                                "chunk_id": stale_doc["chunk_id"],
                                "title": clean_title,
                                "effective_from": stale_doc["effective_from"],
                                "effective_to": "2099-12-31",
                                "text": stale_doc["text"],
                            },
                        )

            used_chars = 0
            for c in working_cands:
                entry_text = (
                    f"[{c['chunk_id']}] ({c['effective_from']}~{c['effective_to']}) "
                    f"{c['title']}：{c['text']}"
                )
                if used_chars + len(entry_text) <= max_chars or not selected_chunks:
                    selected_chunks.append(c)
                    used_chars += len(entry_text)
                else:
                    dropped_chunks.append({"chunk_id": c["chunk_id"], "reason": "context_char_budget_truncation"})

        final_context_text = "\n".join(
            f"[{c['chunk_id']}] (生效期 {c['effective_from']}~{c['effective_to']}) {c['title']}：{c['text']}"
            for c in selected_chunks
        )
        context_chunk_ids = [c["chunk_id"] for c in selected_chunks]

        # Stage 4: Generation via MiniMax-M4
        messages = [
            {"role": "system", "content": prompt_row["system_prompt"]},
            {
                "role": "user",
                "content": prompt_row["user_template"].format(
                    query_date=q_date,
                    context=final_context_text,
                    question=q_text,
                ),
            },
        ]
        gen = self.generator.generate(messages)
        answer_text = gen["answer_text"]
        output_replaced_flag = False

        if simulate_output_replacement is not None:
            answer_text = simulate_output_replacement
            output_replaced_flag = True

        cited_chunk_ids = extract_citations(answer_text)
        request_id = f"req_{run_id}_{q_id}_{uuid.uuid4().hex[:6]}"

        record = {
            "request_id": request_id,
            "run_id": run_id,
            "question_id": q_id,
            "query_text": q_text,
            "query_date": q_date,
            "index_version": idx_ver,
            "doc_version": doc_ver,
            "candidates": candidates,
            "context_chunk_ids": context_chunk_ids,
            "final_context_text": final_context_text,
            "dropped_chunks": dropped_chunks,
            "model_name": gen["model_name"],
            "reasoning_effort": gen["reasoning_effort"],
            "prompt_version": prompt_row["prompt_version"],
            "raw_messages": messages,
            "answer_text": answer_text,
            "reasoning_text": gen["reasoning_text"],
            "cited_chunk_ids": cited_chunk_ids,
            "latency_ms": gen["latency_ms"],
            "prompt_tokens": gen["prompt_tokens"],
            "completion_tokens": gen["completion_tokens"],
            "total_tokens": gen["total_tokens"],
            "output_replaced_flag": output_replaced_flag,
        }
        self.db.log_request(record)
        return record
