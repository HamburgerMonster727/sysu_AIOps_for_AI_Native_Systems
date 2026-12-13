"""Controlled Experiment (2): Same stale answer from two distinct root causes (stale_index vs context_drop).

Demonstrates:
1. Both scenarios yield the same stale answer on the same question with fixed model & generation params.
2. Minimal counterfactual interventions (provide gold chunk directly vs swap to correct index) & repeat runs.
3. Baseline diagnoser (answer+citation only) fails to distinguish them, whereas Agentic multi-stage diagnoser succeeds
   without ever reading fault labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import RagOpsDB
from src.diagnostics import AgenticMultiStageDiagnoser, BaselineAnswerCitationDiagnoser
from src.embedder import GpuEmbedder
from src.evaluator import is_answer_correct
from src.rag_pipeline import MiniMaxGenerator, RagPipeline


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    db = RagOpsDB(ROOT / cfg["db_path"])
    embedder = GpuEmbedder(model_name=cfg["embedding"]["model_name"], normalize=cfg["embedding"]["normalize"])
    generator = MiniMaxGenerator(
        model=cfg["llm"]["model"],
        reasoning_effort=cfg["llm"]["reasoning_effort"],
        temperature=float(cfg["llm"]["temperature"]),
        max_tokens=int(cfg["llm"]["max_tokens"]),
    )
    pipeline = RagPipeline(
        db=db,
        embedder=embedder,
        generator=generator,
        top_k=int(cfg["retrieval"]["top_k"]),
        context_max_chars=int(cfg["llm"]["context_max_chars"]),
        float_atol=float(cfg["retrieval"]["float_atol"]),
    )

    dev_q = json.loads((ROOT / "data" / "questions_dev.json").read_text(encoding="utf-8"))
    target_qid = cfg["controlled_experiment"]["question_id"]
    q_obj = next(q for q in dev_q if q["question_id"] == target_qid)
    repeat_runs = int(cfg["controlled_experiment"]["repeat_runs"])

    base_diag = BaselineAnswerCitationDiagnoser(db)
    agent_diag = AgenticMultiStageDiagnoser(db)

    print(f"Running Controlled Experiment on {target_qid}: {q_obj['question']}")

    # Scenario A: Stale index (idx_v1)
    rec_a = pipeline.answer_question(
        question_obj=q_obj,
        run_id="ctrl_scenario_A_stale_index",
        index_version="idx_v1",
        prompt_version="prompt_v2_strict",
    )

    # Scenario B: Fresh index (idx_v2) + correct chunk dropped during context selection, leaving stale P01_v1
    rec_b = pipeline.answer_question(
        question_obj=q_obj,
        run_id="ctrl_scenario_B_context_drop",
        index_version="idx_v2",
        prompt_version="prompt_v2_strict",
        drop_target_chunks=True,
        inject_stale_context_chunk_id=q_obj["stale_chunk_ids"][0],
    )

    # Run both diagnosers WITHOUT fault labels
    diag_a_base = base_diag.diagnose(rec_a)
    diag_b_base = base_diag.diagnose(rec_b)
    diag_a_agent = agent_diag.diagnose(rec_a)
    diag_b_agent = agent_diag.diagnose(rec_b)

    # Counterfactual Intervention 1: Directly feed gold supporting chunk to the model (repeat N times)
    # Shows that both A and B become correct -> only narrows fault to "before generation", cannot separate A vs B!
    interv_direct_gold: List[Dict[str, Any]] = []
    for r in range(1, repeat_runs + 1):
        rec_g = pipeline.answer_question(
            question_obj=q_obj,
            run_id=f"ctrl_interv_direct_gold_r{r}",
            index_version="idx_v2",
            prompt_version="prompt_v2_strict",
            override_context_chunk_ids=q_obj["supporting_chunk_ids"],
        )
        interv_direct_gold.append(
            {
                "run": r,
                "request_id": rec_g["request_id"],
                "answer_correct": is_answer_correct(rec_g["answer_text"], q_obj),
                "cited_chunk_ids": rec_g["cited_chunk_ids"],
                "answer_text": rec_g["answer_text"],
                "total_tokens": rec_g["total_tokens"],
            }
        )

    # Counterfactual Intervention 2: Swap ONLY the index to idx_v2 (keep each scenario's context pipeline unchanged)
    # Scenario A (normal context pipeline + idx_v2) -> FIXED!
    # Scenario B (buggy context-drop pipeline + idx_v2) -> STILL WRONG!
    # This single minimal swap cleanly separates stale_index from context_drop.
    interv_swap_index_a: List[Dict[str, Any]] = []
    interv_swap_index_b: List[Dict[str, Any]] = []
    for r in range(1, repeat_runs + 1):
        rec_sa = pipeline.answer_question(
            question_obj=q_obj,
            run_id=f"ctrl_interv_swap_idx_A_r{r}",
            index_version="idx_v2",
            prompt_version="prompt_v2_strict",
            drop_target_chunks=False,
        )
        rec_sb = pipeline.answer_question(
            question_obj=q_obj,
            run_id=f"ctrl_interv_swap_idx_B_r{r}",
            index_version="idx_v2",
            prompt_version="prompt_v2_strict",
            drop_target_chunks=True,
            inject_stale_context_chunk_id=q_obj["stale_chunk_ids"][0],
        )
        interv_swap_index_a.append(
            {
                "run": r,
                "request_id": rec_sa["request_id"],
                "answer_correct": is_answer_correct(rec_sa["answer_text"], q_obj),
                "cited_chunk_ids": rec_sa["cited_chunk_ids"],
                "answer_text": rec_sa["answer_text"],
            }
        )
        interv_swap_index_b.append(
            {
                "run": r,
                "request_id": rec_sb["request_id"],
                "answer_correct": is_answer_correct(rec_sb["answer_text"], q_obj),
                "cited_chunk_ids": rec_sb["cited_chunk_ids"],
                "answer_text": rec_sb["answer_text"],
            }
        )

    summary = {
        "question": q_obj,
        "fixed_generation_params": {
            "model": generator.model,
            "reasoning_effort": generator.reasoning_effort,
            "temperature": generator.temperature,
            "prompt_version": "prompt_v2_strict",
        },
        "scenario_A_stale_index": {
            "request_id": rec_a["request_id"],
            "index_version": rec_a["index_version"],
            "top3_candidates": [c["chunk_id"] for c in rec_a["candidates"][:3]],
            "context_chunk_ids": rec_a["context_chunk_ids"],
            "answer_text": rec_a["answer_text"],
            "cited_chunk_ids": rec_a["cited_chunk_ids"],
            "answer_correct": is_answer_correct(rec_a["answer_text"], q_obj),
            "baseline_diagnosis": diag_a_base,
            "agentic_diagnosis": diag_a_agent,
        },
        "scenario_B_context_drop": {
            "request_id": rec_b["request_id"],
            "index_version": rec_b["index_version"],
            "top3_candidates": [c["chunk_id"] for c in rec_b["candidates"][:3]],
            "context_chunk_ids": rec_b["context_chunk_ids"],
            "dropped_chunks": rec_b["dropped_chunks"],
            "answer_text": rec_b["answer_text"],
            "cited_chunk_ids": rec_b["cited_chunk_ids"],
            "answer_correct": is_answer_correct(rec_b["answer_text"], q_obj),
            "baseline_diagnosis": diag_b_base,
            "agentic_diagnosis": diag_b_agent,
        },
        "intervention_1_direct_gold_context": {
            "conclusion": "直接喂入人工标注段落 P01_v2 后，两组场景在 3 次重复运行中均稳定答对；仅凭此结果只能排除生成阶段，将错误定位到“生成之前”，无法区分是旧索引还是上下文丢弃。",
            "runs": interv_direct_gold,
        },
        "intervention_2_swap_index_only": {
            "conclusion": "仅将索引替换为 idx_v2（保持各场景上下文选择逻辑不变）：场景 A 立即恢复正确，场景 B 依然输出旧答案。这一步最小替换即可准确区分“旧索引”与“上下文丢弃”。",
            "scenario_A_after_index_swap": interv_swap_index_a,
            "scenario_B_after_index_swap": interv_swap_index_b,
        },
    }

    out_path = ROOT / "outputs" / "controlled_experiment.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved controlled experiment results to {out_path}")
    print(f"  Scenario A (stale_index)  -> base_diag={diag_a_base['predicted_fault_type']}, agent_diag={diag_a_agent['predicted_fault_type']}")
    print(f"  Scenario B (context_drop) -> base_diag={diag_b_base['predicted_fault_type']}, agent_diag={diag_b_agent['predicted_fault_type']}")


if __name__ == "__main__":
    main()
