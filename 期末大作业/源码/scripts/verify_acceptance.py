"""Acceptance verification script checking all mandatory assignment deliverables and metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import RagOpsDB


def main() -> None:
    checks = []

    # 1. Check dataset & dev/test clause-group disjointness
    dev_q = json.loads((ROOT / "data" / "questions_dev.json").read_text(encoding="utf-8"))
    test_q = json.loads((ROOT / "data" / "questions_test.json").read_text(encoding="utf-8"))
    dev_groups = {q["clause_group"] for q in dev_q}
    test_groups = {q["clause_group"] for q in test_q}
    checks.append(("total_questions >= 20", len(dev_q) + len(test_q) >= 20, f"{len(dev_q) + len(test_q)}"))
    checks.append(("dev/test clause_groups disjoint", len(dev_groups & test_groups) == 0, f"overlap={dev_groups & test_groups}"))

    # 2. Check GPU benchmark outputs
    gpu_path = ROOT / "outputs" / "gpu_benchmark_results.json"
    assert gpu_path.exists(), f"Missing {gpu_path}"
    gpu_res = json.loads(gpu_path.read_text(encoding="utf-8"))
    v2_chk = gpu_res["small_corpus_verification"]["indexes"]["idx_v2"]
    checks.append(("small_corpus GPU chunked == CPU exact", v2_chk["gpu_chunked_vs_cpu_exact"]["within_float_atol"], str(v2_chk["gpu_chunked_vs_cpu_exact"])))
    checks.append(("date_filter_violations == 0", v2_chk["date_filter_violations"] == 0, str(v2_chk["date_filter_violations"])))
    chunked_rows = [r for r in gpu_res["large_scale_benchmark"] if r["method"] == "gpu_chunked_topk"]
    checks.append(("100k GPU chunked configs >= 4", len(chunked_rows) >= 4, f"{len(chunked_rows)} configs"))
    checks.append(("100k GPU chunked top-k exact match", all(r["topk_exact_match"] for r in chunked_rows), "all exact"))

    # 3. Check controlled experiment
    ctrl_path = ROOT / "outputs" / "controlled_experiment.json"
    assert ctrl_path.exists(), f"Missing {ctrl_path}"
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
    a_agent = ctrl["scenario_A_stale_index"]["agentic_diagnosis"]["predicted_fault_type"]
    b_agent = ctrl["scenario_B_context_drop"]["agentic_diagnosis"]["predicted_fault_type"]
    checks.append(("controlled exp separates stale_index vs context_drop", a_agent == "stale_index" and b_agent == "context_drop", f"A={a_agent}, B={b_agent}"))

    # 4. Check E2E eval, remediation, rollback, and SQLite archive
    e2e_path = ROOT / "outputs" / "e2e_eval_summary.json"
    assert e2e_path.exists(), f"Missing {e2e_path}"
    e2e = json.loads(e2e_path.read_text(encoding="utf-8"))
    test_base_acc = e2e["splits"]["test"]["baseline_diagnosis_eval"]["accuracy"]
    test_agent_acc = e2e["splits"]["test"]["agentic_diagnosis_eval"]["accuracy"]
    checks.append(("agentic diagnosis outperforms baseline on test", test_agent_acc > test_base_acc, f"agent={test_agent_acc:.2%} vs base={test_base_acc:.2%}"))
    checks.append(("rollback verification passed", e2e["local_remediation"]["rollback_verification"]["rollback_passed"], "ok"))
    checks.append(("reverse lookup from doc_v1 > 0", e2e["reverse_lookup_from_faulty_doc_v1"]["impacted_request_count"] > 0, str(e2e["reverse_lookup_from_faulty_doc_v1"]["impacted_request_count"])))

    db = RagOpsDB(ROOT / "outputs" / "rag_ops.sqlite")
    archives = db.list_archive_entries()
    checks.append(("document_archive persisted in SQLite", len(archives) >= 1, f"{len(archives)} entries"))

    all_ok = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not passed:
            all_ok = False

    if not all_ok:
        sys.exit(1)
    print("\nALL ACCEPTANCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
