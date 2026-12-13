"""GPU Mandatory Experiment (1): CPU exact verification, date validity check, and memory-bounded chunked GPU benchmark."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db import RagOpsDB
from src.embedder import GpuEmbedder, load_index_files
from src.gpu_retriever import (
    build_date_tensors,
    cpu_exact_search,
    date_str_to_int,
    gpu_chunked_search,
    gpu_full_matrix_search,
    verify_topk_consistency,
)


def run_small_corpus_verification(cfg: Dict[str, Any], db: RagOpsDB, embedder: GpuEmbedder) -> Dict[str, Any]:
    """Verify GPU full & chunked retrieval against CPU exact search + date filtering on all 24 labeled questions."""
    dev_q = json.loads((ROOT / "data" / "questions_dev.json").read_text(encoding="utf-8"))
    test_q = json.loads((ROOT / "data" / "questions_test.json").read_text(encoding="utf-8"))
    all_q = dev_q + test_q

    q_texts = [q["question"] for q in all_q]
    q_dates = torch.tensor([date_str_to_int(q["query_date"]) for q in all_q], dtype=torch.int32)
    q_vecs = embedder.encode(q_texts)

    top_k = cfg["retrieval"]["top_k"]
    atol = float(cfg["retrieval"]["float_atol"])

    results: Dict[str, Any] = {"num_questions": len(all_q), "top_k": top_k, "float_atol": atol, "indexes": {}}

    for idx_ver in ["idx_v2", "idx_v1"]:
        snap = db.get_index_snapshot(idx_ver)
        doc_vecs, doc_meta = load_index_files(snap["vector_path"], snap["meta_path"])
        ef, et = build_date_tensors(doc_meta)

        cpu_s, cpu_i = cpu_exact_search(
            q_vecs, doc_vecs, top_k=top_k, query_dates=q_dates, doc_eff_from=ef, doc_eff_to=et, float_atol=atol
        )
        full_s, full_i, _ = gpu_full_matrix_search(
            q_vecs, doc_vecs, top_k=top_k, query_dates=q_dates, doc_eff_from=ef, doc_eff_to=et, float_atol=atol
        )
        chk_s, chk_i, _ = gpu_chunked_search(
            q_vecs,
            doc_vecs,
            top_k=top_k,
            chunk_size=8,
            query_dates=q_dates,
            doc_eff_from=ef,
            doc_eff_to=et,
            float_atol=atol,
        )

        # Verify date validity for every returned chunk
        date_violations = 0
        recall_hits = 0
        for qi, q_obj in enumerate(all_q):
            qd = q_obj["query_date"]
            gold = set(q_obj["supporting_chunk_ids"])
            retrieved_ids = []
            for di, sc in zip(chk_i[qi].tolist(), chk_s[qi].tolist()):
                if sc == float("-inf"):
                    continue
                m = doc_meta[di]
                retrieved_ids.append(m["chunk_id"])
                if not (m["effective_from"] <= qd <= m["effective_to"]):
                    date_violations += 1
            if gold & set(retrieved_ids):
                recall_hits += 1

        results["indexes"][idx_ver] = {
            "num_chunks": len(doc_meta),
            "gpu_full_vs_cpu_exact": verify_topk_consistency(cpu_s, cpu_i, full_s, full_i, float_atol=atol),
            "gpu_chunked_vs_cpu_exact": verify_topk_consistency(cpu_s, cpu_i, chk_s, chk_i, float_atol=atol),
            "date_filter_violations": date_violations,
            "recall_at_k_hits": recall_hits,
            "recall_at_k_rate": round(recall_hits / len(all_q), 4),
        }

    return results


def run_large_scale_benchmark(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Benchmark 100k FP32 vectors across 2 query batches x 2 chunk sizes vs GPU full-matrix baseline."""
    bcfg = cfg["gpu_benchmark"]
    n_docs = int(bcfg["num_synthetic_docs"])
    dim = int(bcfg["embed_dim"])
    top_k = int(bcfg["top_k"])
    query_batches = [int(x) for x in bcfg["query_batches"]]
    chunk_sizes = [int(x) for x in bcfg["chunk_sizes"]]
    budget_mb = float(bcfg["memory_budget_mb"])
    warmup = int(bcfg["warmup_runs"])
    timed = int(bcfg["timed_runs"])
    atol = float(cfg["retrieval"]["float_atol"])

    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))
    doc_vecs = torch.randn((n_docs, dim), generator=gen, dtype=torch.float32)
    doc_vecs = torch.nn.functional.normalize(doc_vecs, p=2, dim=1).contiguous()

    # Synthetic date metadata: 80% valid in 2026-05-01, 20% expired at 2026-02-28
    eff_from = torch.full((n_docs,), 20240901, dtype=torch.int32)
    eff_to = torch.full((n_docs,), 20991231, dtype=torch.int32)
    eff_to[::5] = 20260228

    rows: List[Dict[str, Any]] = []

    for q_batch in query_batches:
        q_vecs = torch.randn((q_batch, dim), generator=gen, dtype=torch.float32)
        q_vecs = torch.nn.functional.normalize(q_vecs, p=2, dim=1).contiguous()
        q_dates = torch.full((q_batch,), 20260501, dtype=torch.int32)

        # 1. Baseline: GPU full-matrix
        for _ in range(warmup):
            gpu_full_matrix_search(q_vecs, doc_vecs, top_k=top_k, query_dates=q_dates, doc_eff_from=eff_from, doc_eff_to=eff_to, float_atol=atol)

        e2e_list, h2d_list, comp_list, mrg_list, vram_list = [], [], [], [], []
        ref_scores, ref_indices = None, None
        last_timing = None
        for _ in range(timed):
            ref_scores, ref_indices, t = gpu_full_matrix_search(
                q_vecs, doc_vecs, top_k=top_k, query_dates=q_dates, doc_eff_from=eff_from, doc_eff_to=eff_to, float_atol=atol
            )
            e2e_list.append(t.e2e_ms)
            h2d_list.append(t.h2d_ms)
            comp_list.append(t.compute_ms)
            mrg_list.append(t.merge_ms)
            vram_list.append(t.peak_vram_bytes)
            last_timing = t

        assert ref_scores is not None and ref_indices is not None and last_timing is not None
        p95_e2e = float(np.percentile(e2e_list, 95))
        rows.append(
            {
                "method": "gpu_full_matrix",
                "num_docs": n_docs,
                "embed_dim": dim,
                "query_batch": q_batch,
                "chunk_size": n_docs,
                "memory_budget_mb": "unbounded",
                "est_score_matrix_mb_dec": round(last_timing.estimated_score_matrix_bytes / 1e6, 2),
                "vector_storage_mb_dec": round(last_timing.vector_storage_bytes / 1e6, 2),
                "peak_vram_mb_dec": round(max(vram_list) / 1e6, 2),
                "avg_h2d_ms": round(float(np.mean(h2d_list)), 3),
                "avg_compute_ms": round(float(np.mean(comp_list)), 3),
                "avg_merge_ms": round(float(np.mean(mrg_list)), 3),
                "avg_e2e_ms": round(float(np.mean(e2e_list)), 3),
                "p95_e2e_ms": round(p95_e2e, 3),
                "qps": round(q_batch / (float(np.mean(e2e_list)) / 1000.0), 1),
                "topk_exact_match": True,
                "topk_set_overlap": 1.0,
                "max_abs_score_diff": 0.0,
            }
        )

        # 2. Improved: GPU chunked streaming top-k within memory budget
        for b_size in chunk_sizes:
            for _ in range(warmup):
                gpu_chunked_search(
                    q_vecs,
                    doc_vecs,
                    top_k=top_k,
                    chunk_size=b_size,
                    memory_budget_mb=budget_mb,
                    query_dates=q_dates,
                    doc_eff_from=eff_from,
                    doc_eff_to=eff_to,
                    float_atol=atol,
                )

            e2e_list, h2d_list, comp_list, mrg_list, vram_list = [], [], [], [], []
            chk_scores, chk_indices, last_t = None, None, None
            for _ in range(timed):
                chk_scores, chk_indices, t = gpu_chunked_search(
                    q_vecs,
                    doc_vecs,
                    top_k=top_k,
                    chunk_size=b_size,
                    memory_budget_mb=budget_mb,
                    query_dates=q_dates,
                    doc_eff_from=eff_from,
                    doc_eff_to=eff_to,
                    float_atol=atol,
                )
                e2e_list.append(t.e2e_ms)
                h2d_list.append(t.h2d_ms)
                comp_list.append(t.compute_ms)
                mrg_list.append(t.merge_ms)
                vram_list.append(t.peak_vram_bytes)
                last_t = t

            assert chk_scores is not None and chk_indices is not None and last_t is not None
            cons = verify_topk_consistency(ref_scores, ref_indices, chk_scores, chk_indices, float_atol=atol)
            p95_e2e = float(np.percentile(e2e_list, 95))
            rows.append(
                {
                    "method": "gpu_chunked_topk",
                    "num_docs": n_docs,
                    "embed_dim": dim,
                    "query_batch": q_batch,
                    "chunk_size": b_size,
                    "memory_budget_mb": budget_mb,
                    "est_score_matrix_mb_dec": round(last_t.estimated_score_matrix_bytes / 1e6, 2),
                    "vector_storage_mb_dec": round(last_t.vector_storage_bytes / 1e6, 2),
                    "peak_vram_mb_dec": round(max(vram_list) / 1e6, 2),
                    "avg_h2d_ms": round(float(np.mean(h2d_list)), 3),
                    "avg_compute_ms": round(float(np.mean(comp_list)), 3),
                    "avg_merge_ms": round(float(np.mean(mrg_list)), 3),
                    "avg_e2e_ms": round(float(np.mean(e2e_list)), 3),
                    "p95_e2e_ms": round(p95_e2e, 3),
                    "qps": round(q_batch / (float(np.mean(e2e_list)) / 1000.0), 1),
                    "topk_exact_match": cons["exact_id_order_match"],
                    "topk_set_overlap": cons["set_overlap_rate"],
                    "max_abs_score_diff": round(cons["max_abs_score_diff"], 8),
                }
            )

    return rows


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    db = RagOpsDB(ROOT / cfg["db_path"])
    embedder = GpuEmbedder(model_name=cfg["embedding"]["model_name"], normalize=cfg["embedding"]["normalize"])

    print("[1/2] Running small-corpus CPU exact verification & date filtering check...")
    small_res = run_small_corpus_verification(cfg, db, embedder)
    print(json.dumps(small_res, ensure_ascii=False, indent=2))

    # Free embedder GPU memory completely before measuring retrieval-only peak VRAM
    import gc
    del embedder
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    residual_mb = torch.cuda.memory_allocated() / 1e6
    print(f"Residual VRAM after freeing embedder: {residual_mb:.2f} MB")

    print("\n[2/2] Running 100k-vector memory-bounded GPU retrieval benchmark...")
    bench_rows = run_large_scale_benchmark(cfg)

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    full_out = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "small_corpus_verification": small_res,
        "large_scale_benchmark": bench_rows,
    }
    (out_dir / "gpu_benchmark_results.json").write_text(
        json.dumps(full_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_path = out_dir / "gpu_benchmark_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        writer.writeheader()
        writer.writerows(bench_rows)

    print(f"\nSaved GPU benchmark results to {out_dir / 'gpu_benchmark_results.json'} and {csv_path}")
    for r in bench_rows:
        print(
            f"{r['method']:17s} | Q={r['query_batch']:3d} | B={r['chunk_size']:6d} | "
            f"PeakVRAM={r['peak_vram_mb_dec']:6.2f}MB | P95={r['p95_e2e_ms']:6.2f}ms | "
            f"QPS={r['qps']:7.1f} | Match={r['topk_exact_match']} (diff={r['max_abs_score_diff']})"
        )


if __name__ == "__main__":
    main()
