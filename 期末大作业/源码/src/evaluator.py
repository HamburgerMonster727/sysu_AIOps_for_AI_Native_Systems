"""Evaluation metrics for RAG retrieval, context preservation, answer accuracy, citation support, and diagnosis."""

from __future__ import annotations

from typing import Any, Dict, List


def is_answer_correct(answer_text: str, question_obj: Dict[str, Any]) -> bool:
    """Deterministic keyword-based grading with number comma normalization and stale-value conflict guard."""
    if not answer_text:
        return False
    norm_text = answer_text.replace(",", "").replace("，", "")
    acc_kws = question_obj.get("acceptable_keywords", [])
    stale_kws = question_obj.get("stale_keywords", [])

    # Special handling for C02_1 ("取消发表论文硬性要求"): accept synonyms like 取消/不再/无需/不强制
    if question_obj["question_id"] == "Q_C02_1":
        has_new = any(k in norm_text for k in ("取消", "不再", "无须", "无需", "不需要", "不强制"))
        return has_new and any(k in norm_text for k in ("盲审", "评定", "不强制", "不再", "无需"))

    # All acceptable keywords must appear
    if not all(kw in norm_text for kw in acc_kws):
        return False

    if question_obj.get("changed_in_v2") and stale_kws:
        if "无法确认" in norm_text:
            return False
    return True


def is_citation_supported(record: Dict[str, Any], question_obj: Dict[str, Any]) -> bool:
    """True iff the cited chunk IDs contain the gold supporting chunk AND answer is correct."""
    gold_chunks = set(question_obj.get("supporting_chunk_ids", []))
    cited_chunks = set(record.get("cited_chunk_ids", []))
    return bool(gold_chunks & cited_chunks) and is_answer_correct(record["answer_text"], question_obj)


def evaluate_request_batch(
    records: List[Dict[str, Any]],
    questions_by_id: Dict[str, Dict[str, Any]],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute Recall@k, Context Recall, Answer Accuracy, Citation Support, Latency, and Token usage."""
    n = len(records)
    recall_k_hits = 0
    ctx_hits = 0
    ans_hits = 0
    cite_hits = 0
    total_latency_ms = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    per_item: List[Dict[str, Any]] = []
    for rec in records:
        q_obj = questions_by_id[rec["question_id"]]
        gold_chunks = set(q_obj["supporting_chunk_ids"])
        cand_ids = [c["chunk_id"] for c in rec["candidates"][:top_k]]
        ctx_ids = rec["context_chunk_ids"]

        hit_k = bool(gold_chunks & set(cand_ids))
        hit_ctx = bool(gold_chunks & set(ctx_ids))
        hit_ans = is_answer_correct(rec["answer_text"], q_obj)
        hit_cite = is_citation_supported(rec, q_obj)

        recall_k_hits += int(hit_k)
        ctx_hits += int(hit_ctx)
        ans_hits += int(hit_ans)
        cite_hits += int(hit_cite)

        total_latency_ms += rec["latency_ms"]
        total_prompt_tokens += rec["prompt_tokens"]
        total_completion_tokens += rec["completion_tokens"]
        total_tokens += rec["total_tokens"]

        per_item.append(
            {
                "request_id": rec["request_id"],
                "question_id": rec["question_id"],
                "clause_group": q_obj["clause_group"],
                "changed_in_v2": q_obj["changed_in_v2"],
                "index_version": rec["index_version"],
                "prompt_version": rec["prompt_version"],
                "recall_at_k": hit_k,
                "in_final_context": hit_ctx,
                "answer_correct": hit_ans,
                "citation_supported": hit_cite,
                "cited_chunk_ids": rec["cited_chunk_ids"],
                "latency_ms": round(rec["latency_ms"], 1),
                "total_tokens": rec["total_tokens"],
                "output_replaced_flag": rec["output_replaced_flag"],
                "answer_preview": rec["answer_text"][:160],
            }
        )

    denom = max(n, 1)
    return {
        "k": top_k,
        "denominator": n,
        "recall_at_k_count": recall_k_hits,
        "recall_at_k_rate": round(recall_k_hits / denom, 4),
        "context_recall_count": ctx_hits,
        "context_recall_rate": round(ctx_hits / denom, 4),
        "answer_correct_count": ans_hits,
        "answer_correct_rate": round(ans_hits / denom, 4),
        "citation_supported_count": cite_hits,
        "citation_supported_rate": round(cite_hits / denom, 4),
        "avg_latency_ms": round(total_latency_ms / denom, 1),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "items": per_item,
    }


def evaluate_diagnosis(
    diag_results: List[Dict[str, Any]],
    labels_by_req_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare predicted_fault_type against ground-truth fault_labels (evaluator-only)."""
    n = len(diag_results)
    correct = 0
    by_fault: Dict[str, Dict[str, int]] = {}
    details: List[Dict[str, Any]] = []

    for d in diag_results:
        req_id = d["request_id"]
        truth = labels_by_req_id[req_id]["fault_type"]
        pred = d["predicted_fault_type"]
        ok = pred == truth
        correct += int(ok)
        bucket = by_fault.setdefault(truth, {"total": 0, "correct": 0})
        bucket["total"] += 1
        bucket["correct"] += int(ok)
        details.append(
            {
                "request_id": req_id,
                "question_id": d["question_id"],
                "truth_fault_type": truth,
                "predicted_fault_type": pred,
                "correct": ok,
                "evidence": d.get("evidence", ""),
            }
        )

    return {
        "denominator": n,
        "correct_count": correct,
        "accuracy": round(correct / max(n, 1), 4),
        "by_fault_type": by_fault,
        "details": details,
    }
