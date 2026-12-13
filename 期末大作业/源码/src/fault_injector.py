"""Fault injection controller for the three required RAG failure modes + replayable instance storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.evaluator import is_answer_correct
from src.rag_pipeline import RagPipeline


FAULT_TYPES = ("stale_index", "context_drop", "generation_stale")


def inject_and_run_case(
    pipeline: RagPipeline,
    question_obj: Dict[str, Any],
    fault_type: str,
    run_id: str,
) -> Dict[str, Any]:
    """Execute one question under a specified fault mode (or 'normal') and return (record, truth_label)."""
    if fault_type == "normal":
        rec = pipeline.answer_question(
            question_obj=question_obj,
            run_id=run_id,
            index_version="idx_v2",
            prompt_version="prompt_v2_strict",
        )
        fault_stage = "none"
    elif fault_type == "stale_index":
        # Fault 1: still using old v1 index after regulation updated to v2
        rec = pipeline.answer_question(
            question_obj=question_obj,
            run_id=run_id,
            index_version="idx_v1",
            prompt_version="prompt_v2_strict",
        )
        fault_stage = "index_version"
    elif fault_type == "context_drop":
        # Fault 2: retrieved correct v2 chunk into top-k, but dropped during rerank/truncation
        stale_cid = (question_obj.get("stale_chunk_ids") or [None])[0]
        rec = pipeline.answer_question(
            question_obj=question_obj,
            run_id=run_id,
            index_version="idx_v2",
            prompt_version="prompt_v2_strict",
            drop_target_chunks=True,
            inject_stale_context_chunk_id=stale_cid,
        )
        fault_stage = "context_selection"
    elif fault_type == "generation_stale":
        # Fault 3: correct v2 chunk is present in final_context, but generation uses legacy-biased prompt
        rec = pipeline.answer_question(
            question_obj=question_obj,
            run_id=run_id,
            index_version="idx_v2",
            prompt_version="prompt_v1_legacy_bias",
        )
        # Verify whether the biased prompt genuinely caused a wrong stale answer;
        # if the model resisted and still answered correctly, apply explicit program output replacement (recorded in flag).
        stale_kws = question_obj.get("stale_keywords", [])
        gen_failed_to_stale = is_answer_correct(rec["answer_text"], question_obj) or (
            bool(stale_kws) and not all(kw in rec["answer_text"] for kw in stale_kws)
        )
        if gen_failed_to_stale:
            sup_cid = question_obj["supporting_chunk_ids"][0]
            replaced_ans = f"{question_obj['stale_answer']} [{sup_cid}]"
            rec = pipeline.answer_question(
                question_obj=question_obj,
                run_id=run_id,
                index_version="idx_v2",
                prompt_version="prompt_v1_legacy_bias",
                simulate_output_replacement=replaced_ans,
            )
        fault_stage = "generation"
    else:
        raise ValueError(f"Unsupported fault_type: {fault_type}")

    label = {
        "request_id": rec["request_id"],
        "run_id": run_id,
        "question_id": question_obj["question_id"],
        "clause_group": question_obj["clause_group"],
        "split": question_obj["split"],
        "fault_type": fault_type,
        "fault_stage": fault_stage,
        "output_replaced_flag": rec["output_replaced_flag"],
    }
    return {"record": rec, "label": label}


def save_fault_labels(labels: List[Dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
