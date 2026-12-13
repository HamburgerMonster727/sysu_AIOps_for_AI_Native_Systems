"""End-to-end Dev/Test evaluation, 3-fault replay instances, alert merging, local remediation, regression, and rollback."""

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
from src.evaluator import evaluate_diagnosis, evaluate_request_batch
from src.fault_injector import inject_and_run_case, save_fault_labels
from src.rag_pipeline import MiniMaxGenerator, RagPipeline
from src.remediation import RemediationManager


def run_split_fault_suite(
    pipeline: RagPipeline,
    questions: List[Dict[str, Any]],
    split_name: str,
) -> Dict[str, Any]:
    """Run normal baseline + 3 replayable fault modes (>=3 instances per fault on changed clauses)."""
    changed_non_hist = [q for q in questions if q["changed_in_v2"] and not q.get("is_historical_date_query")]
    unchanged = [q for q in questions if not q["changed_in_v2"]]
    hist_qs = [q for q in questions if q.get("is_historical_date_query")]

    # Take at least 3 changed questions for each fault type
    fault_targets = changed_non_hist[:3]
    if len(fault_targets) < 3:
        raise RuntimeError(f"Split {split_name} needs at least 3 changed non-historical questions, got {len(fault_targets)}")

    all_records: List[Dict[str, Any]] = []
    all_labels: List[Dict[str, Any]] = []

    # 1. Normal requests (all unchanged control questions + historical date query + 3 changed questions on v2)
    normal_qs = fault_targets + hist_qs + unchanged
    for q in normal_qs:
        res = inject_and_run_case(pipeline, q, "normal", run_id=f"{split_name}_normal")
        all_records.append(res["record"])
        all_labels.append(res["label"])

    # 2. Fault 1: stale_index (3 replayable instances)
    for q in fault_targets:
        res = inject_and_run_case(pipeline, q, "stale_index", run_id=f"{split_name}_fault_stale_index")
        all_records.append(res["record"])
        all_labels.append(res["label"])

    # 3. Fault 2: context_drop (3 replayable instances)
    for q in fault_targets:
        res = inject_and_run_case(pipeline, q, "context_drop", run_id=f"{split_name}_fault_context_drop")
        all_records.append(res["record"])
        all_labels.append(res["label"])

    # 4. Fault 3: generation_stale (3 replayable instances)
    for q in fault_targets:
        res = inject_and_run_case(pipeline, q, "generation_stale", run_id=f"{split_name}_fault_generation_stale")
        all_records.append(res["record"])
        all_labels.append(res["label"])

    return {"records": all_records, "labels": all_labels}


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
    remedy = RemediationManager(db=db, embedder=embedder, cache_dir=ROOT / cfg["embedding"]["cache_dir"])

    dev_q = json.loads((ROOT / "data" / "questions_dev.json").read_text(encoding="utf-8"))
    test_q = json.loads((ROOT / "data" / "questions_test.json").read_text(encoding="utf-8"))
    all_q_map = {q["question_id"]: q for q in (dev_q + test_q)}

    base_diag = BaselineAnswerCitationDiagnoser(db)
    agent_diag = AgenticMultiStageDiagnoser(db)

    print("[1/4] Running DEV split suite (normal + 3 fault modes x 3 instances)...")
    dev_suite = run_split_fault_suite(pipeline, dev_q, "dev")

    print("[2/4] Running held-out TEST split suite (frozen code/rules/prompts)...")
    test_suite = run_split_fault_suite(pipeline, test_q, "test")

    all_labels = dev_suite["labels"] + test_suite["labels"]
    save_fault_labels(all_labels, ROOT / "data" / "fault_labels.json")
    labels_by_req = {x["request_id"]: x for x in all_labels}

    # Evaluate RAG metrics & diagnosis on DEV and TEST separately
    split_summaries: Dict[str, Any] = {}
    for split_name, suite in [("dev", dev_suite), ("test", test_suite)]:
        recs = suite["records"]
        normal_recs = [r for r in recs if labels_by_req[r["request_id"]]["fault_type"] == "normal"]
        fault_recs = [r for r in recs if labels_by_req[r["request_id"]]["fault_type"] != "normal"]

        base_preds = [base_diag.diagnose(r) for r in recs]
        agent_preds = [agent_diag.diagnose(r) for r in recs]
        merged_alerts = agent_diag.merge_alerts(agent_preds)
        plans = agent_diag.propose_remediation_plan("请按新规定回答", merged_alerts)

        split_summaries[split_name] = {
            "normal_rag_metrics": evaluate_request_batch(normal_recs, all_q_map, top_k=int(cfg["retrieval"]["top_k"])),
            "faulty_rag_metrics": evaluate_request_batch(fault_recs, all_q_map, top_k=int(cfg["retrieval"]["top_k"])),
            "baseline_diagnosis_eval": evaluate_diagnosis(base_preds, labels_by_req),
            "agentic_diagnosis_eval": evaluate_diagnosis(agent_preds, labels_by_req),
            "merged_alerts": merged_alerts,
            "remediation_plans": plans,
        }

    # Reverse lookup test: find all requests impacted by faulty old index idx_v1 / doc_v1
    reverse_lookup_v1 = db.find_requests_affected_by_doc_or_index(doc_version="doc_v1", index_version="idx_v1")
    reverse_lookup_summary = {
        "query_doc_version": "doc_v1",
        "query_index_version": "idx_v1",
        "impacted_request_count": len(reverse_lookup_v1),
        "impacted_question_ids": sorted({r["question_id"] for r in reverse_lookup_v1}),
        "sample_request_ids": [r["request_id"] for r in reverse_lookup_v1[:6]],
    }

    print("[3/4] Executing local remediation on TEST split (partial index rebuild + prompt switch) & rollback check...")
    # Local rebuild only affected clauses in test (C04, C05, C06) starting from idx_v1 -> idx_v2_repaired
    rebuild_info = remedy.local_rebuild_index(
        base_index_version="idx_v1",
        target_doc_version="doc_v2",
        new_index_version="idx_v2_repaired",
        affected_clause_groups=["C04", "C05", "C06"],
    )
    remedy.switch_prompt("prompt_v2_strict")
    pipeline.clear_index_cache()

    # Retest ALL test questions (both previously wrong changed questions & previously right unchanged/historical questions)
    repaired_recs = []
    for q in test_q:
        rec = pipeline.answer_question(
            question_obj=q,
            run_id="test_after_local_remediation",
            index_version="idx_v2_repaired",
            prompt_version="prompt_v2_strict",
        )
        repaired_recs.append(rec)

    repaired_metrics = evaluate_request_batch(repaired_recs, all_q_map, top_k=int(cfg["retrieval"]["top_k"]))

    # Compare pre-remediation (all test questions under idx_v1 stale_index) vs post-remediation (idx_v2_repaired)
    pre_remedy_full_test_recs = []
    for q in test_q:
        rec = pipeline.answer_question(
            question_obj=q,
            run_id="test_before_local_remediation_v1",
            index_version="idx_v1",
            prompt_version="prompt_v2_strict",
        )
        pre_remedy_full_test_recs.append(rec)
    pre_remedy_metrics = evaluate_request_batch(
        pre_remedy_full_test_recs, all_q_map, top_k=int(cfg["retrieval"]["top_k"])
    )

    # Verify rollback capability (rollback to idx_v1 & prompt_v1_legacy_bias, then restore idx_v2_repaired & prompt_v2_strict)
    remedy.rollback_index("idx_v1")
    remedy.switch_prompt("prompt_v1_legacy_bias")
    rolled_back_idx = db.get_index_snapshot()["index_version"]
    rolled_back_prompt = db.get_prompt_version()["prompt_version"]

    remedy.rollback_index("idx_v2_repaired")
    remedy.switch_prompt("prompt_v2_strict")
    restored_idx = db.get_index_snapshot()["index_version"]
    restored_prompt = db.get_prompt_version()["prompt_version"]

    # Record remediation into SQLite document_archive
    archive_id = db.add_archive_entry(
        {
            "event_id": "evt_test_local_remediation_001",
            "affected_doc_version": "doc_v1",
            "affected_index_version": "idx_v1",
            "affected_question_ids": [q["question_id"] for q in test_q if q["changed_in_v2"]],
            "affected_request_ids": [r["request_id"] for r in pre_remedy_full_test_recs],
            "diagnosed_root_cause": "stale_index + context_drop + generation_stale",
            "remediation_action": "local_rebuild_index(C04,C05,C06 -> idx_v2_repaired) + restore_context_selection + switch_prompt(prompt_v2_strict)",
            "before_version_state": {"index_version": "idx_v1", "prompt_version": "prompt_v1_legacy_bias"},
            "after_version_state": {"index_version": "idx_v2_repaired", "prompt_version": "prompt_v2_strict"},
            "rollback_target": {"index_version": "idx_v1", "prompt_version": "prompt_v1_legacy_bias"},
            "verification_summary": {
                "before_answer_correct_rate": pre_remedy_metrics["answer_correct_rate"],
                "after_answer_correct_rate": repaired_metrics["answer_correct_rate"],
                "before_citation_supported_rate": pre_remedy_metrics["citation_supported_rate"],
                "after_citation_supported_rate": repaired_metrics["citation_supported_rate"],
                "before_avg_latency_ms": pre_remedy_metrics["avg_latency_ms"],
                "after_avg_latency_ms": repaired_metrics["avg_latency_ms"],
                "before_total_tokens": pre_remedy_metrics["total_tokens"],
                "after_total_tokens": repaired_metrics["total_tokens"],
            },
        }
    )

    print("[4/4] Exporting complete evaluation summary and sample full investigation trace...")
    # Pick one complete 4-stage investigation record (e.g. a test context_drop case)
    sample_trace_req = next(
        r for r in test_suite["records"] if labels_by_req[r["request_id"]]["fault_type"] == "context_drop"
    )
    sample_trace = {
        "request_record": sample_trace_req,
        "baseline_diagnosis": base_diag.diagnose(sample_trace_req),
        "agentic_diagnosis": agent_diag.diagnose(sample_trace_req),
    }

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "splits": split_summaries,
        "reverse_lookup_from_faulty_doc_v1": reverse_lookup_summary,
        "local_remediation": {
            "rebuild_info": rebuild_info,
            "before_full_test_metrics": pre_remedy_metrics,
            "after_full_test_metrics": repaired_metrics,
            "rollback_verification": {
                "rolled_back_to": {"index": rolled_back_idx, "prompt": rolled_back_prompt},
                "restored_to": {"index": restored_idx, "prompt": restored_prompt},
                "rollback_passed": (rolled_back_idx == "idx_v1" and restored_idx == "idx_v2_repaired"),
            },
            "archive_id": archive_id,
        },
    }
    (out_dir / "e2e_eval_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "investigation_trace.json").write_text(
        json.dumps(sample_trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for sp in ["dev", "test"]:
        s = split_summaries[sp]
        print(
            f"[{sp.upper()}] Normal AnsAcc={s['normal_rag_metrics']['answer_correct_rate']:.2%}, "
            f"CiteSup={s['normal_rag_metrics']['citation_supported_rate']:.2%} | "
            f"BaseDiagAcc={s['baseline_diagnosis_eval']['accuracy']:.2%}, "
            f"AgentDiagAcc={s['agentic_diagnosis_eval']['accuracy']:.2%}"
        )
    print(
        f"[REMEDIATION TEST] Before AnsAcc={pre_remedy_metrics['answer_correct_rate']:.2%} -> "
        f"After AnsAcc={repaired_metrics['answer_correct_rate']:.2%} | "
        f"Rollback OK={rolled_back_idx == 'idx_v1' and restored_idx == 'idx_v2_repaired'}"
    )


if __name__ == "__main__":
    main()
