"""Memory-bounded GPU vector retrieval: CPU exact reference, GPU full-matrix baseline, and GPU chunked top-k."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch


def date_str_to_int(date_str: str) -> int:
    """Convert YYYY-MM-DD string to integer YYYYMMDD for fast vectorized date filtering."""
    return int(date_str.replace("-", ""))


def build_date_tensors(
    meta: List[Dict[str, Any]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return int32 CPU tensors (effective_from, effective_to) aligned with chunk order."""
    eff_from = torch.tensor([date_str_to_int(m["effective_from"]) for m in meta], dtype=torch.int32)
    eff_to = torch.tensor([date_str_to_int(m["effective_to"]) for m in meta], dtype=torch.int32)
    return eff_from, eff_to


@dataclass
class RetrievalTiming:
    method: str
    num_queries: int
    num_docs: int
    embed_dim: int
    top_k: int
    chunk_size: int
    h2d_ms: float
    compute_ms: float
    merge_ms: float
    e2e_ms: float
    peak_vram_bytes: int
    estimated_score_matrix_bytes: int
    vector_storage_bytes: int
    qps: float


def _apply_tie_break_sort(
    scores: torch.Tensor,
    indices: torch.Tensor,
    top_k: int,
    float_atol: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic tie-breaking: higher score first; within float_atol, smaller doc_idx (chunk_id asc) first."""
    q_count = scores.shape[0]
    out_scores = torch.empty((q_count, top_k), dtype=torch.float32)
    out_indices = torch.empty((q_count, top_k), dtype=torch.long)

    s_cpu = scores.detach().cpu()
    i_cpu = indices.detach().cpu()
    for q in range(q_count):
        pairs = list(zip(s_cpu[q].tolist(), i_cpu[q].tolist()))
        # Quantize scores to 1/float_atol grid only for tie-breaking comparison when scores are effectively equal
        pairs.sort(key=lambda x: (-round(x[0] / float_atol) if x[0] > -1e30 else 1e30, x[1]))
        top_pairs = pairs[:top_k]
        out_scores[q] = torch.tensor([p[0] for p in top_pairs], dtype=torch.float32)
        out_indices[q] = torch.tensor([p[1] for p in top_pairs], dtype=torch.long)
    return out_scores, out_indices


@torch.no_grad()
def cpu_exact_search(
    query_vecs: torch.Tensor,
    doc_vecs: torch.Tensor,
    top_k: int,
    query_dates: Optional[torch.Tensor] = None,
    doc_eff_from: Optional[torch.Tensor] = None,
    doc_eff_to: Optional[torch.Tensor] = None,
    float_atol: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU dot-product search with optional date validity filtering and deterministic tie-break."""
    q = query_vecs.to(dtype=torch.float32, device="cpu")
    d = doc_vecs.to(dtype=torch.float32, device="cpu")
    scores = torch.matmul(q, d.T)  # [Q, N]

    if query_dates is not None and doc_eff_from is not None and doc_eff_to is not None:
        qd = query_dates.to(dtype=torch.int32, device="cpu").unsqueeze(1)  # [Q, 1]
        valid = (qd >= doc_eff_from.unsqueeze(0)) & (qd <= doc_eff_to.unsqueeze(0))
        scores = scores.masked_fill(~valid, float("-inf"))

    n_docs = d.shape[0]
    k = min(top_k, n_docs)
    # Take slightly more candidates if needed for tie-break stability near boundary
    k_cand = min(n_docs, max(k * 2, k + 4))
    cand_scores, cand_indices = torch.topk(scores, k=k_cand, dim=1, largest=True, sorted=True)
    return _apply_tie_break_sort(cand_scores, cand_indices, top_k=k, float_atol=float_atol)


@torch.no_grad()
def gpu_full_matrix_search(
    query_vecs: torch.Tensor,
    doc_vecs: torch.Tensor,
    top_k: int,
    query_dates: Optional[torch.Tensor] = None,
    doc_eff_from: Optional[torch.Tensor] = None,
    doc_eff_to: Optional[torch.Tensor] = None,
    float_atol: float = 1e-5,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, RetrievalTiming]:
    """Baseline: compute full [Q, N] similarity matrix on GPU and take top-k."""
    assert torch.cuda.is_available(), "CUDA GPU is required for gpu_full_matrix_search"
    q_count, dim = query_vecs.shape
    n_docs = doc_vecs.shape[0]
    k = min(top_k, n_docs)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_e2e_start = time.perf_counter()

    # H2D transfer
    t0 = time.perf_counter()
    q_gpu = query_vecs.to(device=device, dtype=torch.float32, non_blocking=False)
    d_gpu = doc_vecs.to(device=device, dtype=torch.float32, non_blocking=False)
    qd_gpu = query_dates.to(device=device, dtype=torch.int32) if query_dates is not None else None
    ef_gpu = doc_eff_from.to(device=device, dtype=torch.int32) if doc_eff_from is not None else None
    et_gpu = doc_eff_to.to(device=device, dtype=torch.int32) if doc_eff_to is not None else None
    torch.cuda.synchronize(device)
    h2d_ms = (time.perf_counter() - t0) * 1000.0

    # Compute full similarity matrix + top-k
    t1 = time.perf_counter()
    scores = torch.matmul(q_gpu, d_gpu.T)  # [Q, N]
    if qd_gpu is not None and ef_gpu is not None and et_gpu is not None:
        valid = (qd_gpu.unsqueeze(1) >= ef_gpu.unsqueeze(0)) & (qd_gpu.unsqueeze(1) <= et_gpu.unsqueeze(0))
        scores = scores.masked_fill(~valid, float("-inf"))
    top_scores_gpu, top_indices_gpu = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)
    torch.cuda.synchronize(device)
    compute_ms = (time.perf_counter() - t1) * 1000.0

    peak_vram = int(torch.cuda.max_memory_allocated(device))
    top_scores_cpu = top_scores_gpu.cpu()
    top_indices_cpu = top_indices_gpu.cpu()
    del q_gpu, d_gpu, scores, top_scores_gpu, top_indices_gpu
    if qd_gpu is not None:
        del qd_gpu, ef_gpu, et_gpu
    torch.cuda.synchronize(device)
    e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0

    final_scores, final_indices = _apply_tie_break_sort(
        top_scores_cpu, top_indices_cpu, top_k=k, float_atol=float_atol
    )

    timing = RetrievalTiming(
        method="gpu_full_matrix",
        num_queries=q_count,
        num_docs=n_docs,
        embed_dim=dim,
        top_k=k,
        chunk_size=n_docs,
        h2d_ms=h2d_ms,
        compute_ms=compute_ms,
        merge_ms=0.0,
        e2e_ms=e2e_ms,
        peak_vram_bytes=peak_vram,
        estimated_score_matrix_bytes=q_count * n_docs * 4,
        vector_storage_bytes=n_docs * dim * 4,
        qps=q_count / (e2e_ms / 1000.0) if e2e_ms > 0 else 0.0,
    )
    return final_scores, final_indices, timing


@torch.no_grad()
def gpu_chunked_search(
    query_vecs: torch.Tensor,
    doc_vecs: torch.Tensor,
    top_k: int,
    chunk_size: int,
    memory_budget_mb: Optional[float] = None,
    query_dates: Optional[torch.Tensor] = None,
    doc_eff_from: Optional[torch.Tensor] = None,
    doc_eff_to: Optional[torch.Tensor] = None,
    float_atol: float = 1e-5,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, RetrievalTiming]:
    """Improved: stream document blocks from host RAM to GPU, compute local top-k, and merge globally."""
    assert torch.cuda.is_available(), "CUDA GPU is required for gpu_chunked_search"
    q_count, dim = query_vecs.shape
    n_docs = doc_vecs.shape[0]
    k = min(top_k, n_docs)
    if chunk_size < k:
        raise ValueError(f"chunk_size ({chunk_size}) must be >= top_k ({k})")

    # Check theoretical per-chunk working VRAM against budget if specified
    est_chunk_working_bytes = (
        q_count * dim * 4  # queries on GPU
        + chunk_size * dim * 4  # one doc chunk on GPU
        + q_count * chunk_size * 4  # local score matrix [Q, B]
        + q_count * chunk_size * 1  # optional boolean date mask
    )
    if memory_budget_mb is not None:
        budget_bytes = memory_budget_mb * 1_000_000  # decimal MB per assignment note
        if est_chunk_working_bytes > budget_bytes:
            raise MemoryError(
                f"Estimated chunk working memory ({est_chunk_working_bytes / 1e6:.2f} MB) "
                f"exceeds budget ({memory_budget_mb:.2f} MB). Reduce chunk_size or query_batch."
            )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t_e2e_start = time.perf_counter()

    h2d_ms = 0.0
    compute_ms = 0.0
    merge_ms = 0.0

    # Transfer query batch once
    t_q = time.perf_counter()
    q_gpu = query_vecs.to(device=device, dtype=torch.float32)
    qd_gpu = query_dates.to(device=device, dtype=torch.int32) if query_dates is not None else None
    torch.cuda.synchronize(device)
    h2d_ms += (time.perf_counter() - t_q) * 1000.0

    global_scores: Optional[torch.Tensor] = None
    global_indices: Optional[torch.Tensor] = None

    for start in range(0, n_docs, chunk_size):
        end = min(start + chunk_size, n_docs)
        actual_len = end - start
        local_k = min(k, actual_len)

        # 1. H2D transfer for current document block
        t_h2d = time.perf_counter()
        d_chunk_gpu = doc_vecs[start:end].to(device=device, dtype=torch.float32)
        ef_chunk_gpu = (
            doc_eff_from[start:end].to(device=device, dtype=torch.int32)
            if doc_eff_from is not None
            else None
        )
        et_chunk_gpu = (
            doc_eff_to[start:end].to(device=device, dtype=torch.int32)
            if doc_eff_to is not None
            else None
        )
        torch.cuda.synchronize(device)
        h2d_ms += (time.perf_counter() - t_h2d) * 1000.0

        # 2. Compute local similarity + local top-k
        t_comp = time.perf_counter()
        local_scores = torch.matmul(q_gpu, d_chunk_gpu.T)  # [Q, actual_len]
        if qd_gpu is not None and ef_chunk_gpu is not None and et_chunk_gpu is not None:
            valid = (qd_gpu.unsqueeze(1) >= ef_chunk_gpu.unsqueeze(0)) & (
                qd_gpu.unsqueeze(1) <= et_chunk_gpu.unsqueeze(0)
            )
            local_scores = local_scores.masked_fill(~valid, float("-inf"))
        loc_top_scores, loc_top_idx = torch.topk(local_scores, k=local_k, dim=1, largest=True, sorted=True)
        loc_global_idx = loc_top_idx + start
        torch.cuda.synchronize(device)
        compute_ms += (time.perf_counter() - t_comp) * 1000.0

        # 3. Merge with running global top-k
        t_mrg = time.perf_counter()
        if global_scores is None:
            global_scores = loc_top_scores
            global_indices = loc_global_idx
        else:
            cat_scores = torch.cat([global_scores, loc_top_scores], dim=1)
            cat_indices = torch.cat([global_indices, loc_global_idx], dim=1)
            merged_k = min(k, cat_scores.shape[1])
            top_s, pos = torch.topk(cat_scores, k=merged_k, dim=1, largest=True, sorted=True)
            top_i = torch.gather(cat_indices, dim=1, index=pos)
            global_scores = top_s
            global_indices = top_i
        torch.cuda.synchronize(device)
        merge_ms += (time.perf_counter() - t_mrg) * 1000.0

        del d_chunk_gpu, local_scores, loc_top_scores, loc_top_idx, loc_global_idx
        if ef_chunk_gpu is not None:
            del ef_chunk_gpu, et_chunk_gpu

    assert global_scores is not None and global_indices is not None
    peak_vram = int(torch.cuda.max_memory_allocated(device))
    scores_cpu = global_scores.cpu()
    indices_cpu = global_indices.cpu()
    del q_gpu, global_scores, global_indices
    if qd_gpu is not None:
        del qd_gpu
    torch.cuda.synchronize(device)
    e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0

    final_scores, final_indices = _apply_tie_break_sort(
        scores_cpu, indices_cpu, top_k=k, float_atol=float_atol
    )

    timing = RetrievalTiming(
        method="gpu_chunked_topk",
        num_queries=q_count,
        num_docs=n_docs,
        embed_dim=dim,
        top_k=k,
        chunk_size=chunk_size,
        h2d_ms=h2d_ms,
        compute_ms=compute_ms,
        merge_ms=merge_ms,
        e2e_ms=e2e_ms,
        peak_vram_bytes=peak_vram,
        estimated_score_matrix_bytes=q_count * chunk_size * 4,
        vector_storage_bytes=n_docs * dim * 4,
        qps=q_count / (e2e_ms / 1000.0) if e2e_ms > 0 else 0.0,
    )
    return final_scores, final_indices, timing


def verify_topk_consistency(
    ref_scores: torch.Tensor,
    ref_indices: torch.Tensor,
    cand_scores: torch.Tensor,
    cand_indices: torch.Tensor,
    float_atol: float = 1e-5,
) -> Dict[str, Any]:
    """Compare candidate top-k against reference (CPU exact or GPU full-matrix)."""
    exact_id_match = bool(torch.equal(ref_indices, cand_indices))
    # Handle -inf entries gracefully when computing max abs diff
    finite_mask = torch.isfinite(ref_scores) & torch.isfinite(cand_scores)
    if finite_mask.any():
        max_abs_diff = float((ref_scores[finite_mask] - cand_scores[finite_mask]).abs().max().item())
    else:
        max_abs_diff = 0.0
    inf_match = bool(torch.equal(torch.isinf(ref_scores), torch.isinf(cand_scores)))

    # Set overlap rate across queries
    q_count = ref_indices.shape[0]
    k = ref_indices.shape[1]
    overlaps = []
    for q in range(q_count):
        s_ref = set(ref_indices[q].tolist())
        s_cand = set(cand_indices[q].tolist())
        overlaps.append(len(s_ref & s_cand) / k)

    return {
        "exact_id_order_match": exact_id_match,
        "set_overlap_rate": sum(overlaps) / len(overlaps) if overlaps else 1.0,
        "max_abs_score_diff": max_abs_diff,
        "within_float_atol": (max_abs_diff <= float_atol) and inf_match,
        "float_atol": float_atol,
    }
