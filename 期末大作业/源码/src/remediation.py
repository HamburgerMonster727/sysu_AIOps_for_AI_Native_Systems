"""Local remediation (partial index rebuild, context fix, prompt rollback) with full rollback & archival."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.db import RagOpsDB
from src.embedder import GpuEmbedder, load_index_files


class RemediationManager:
    def __init__(self, db: RagOpsDB, embedder: GpuEmbedder, cache_dir: str | Path) -> None:
        self.db = db
        self.embedder = embedder
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def local_rebuild_index(
        self,
        base_index_version: str,
        target_doc_version: str,
        new_index_version: str,
        affected_clause_groups: List[str],
    ) -> Dict[str, Any]:
        """Partially re-encode only chunks belonging to affected_clause_groups, reusing untouched vectors."""
        base_snap = self.db.get_index_snapshot(base_index_version)
        base_vecs, base_meta = load_index_files(base_snap["vector_path"], base_snap["meta_path"])
        base_vec_map = {m["chunk_id"]: base_vecs[i] for i, m in enumerate(base_meta)}

        target_docs = sorted(self.db.get_documents(target_doc_version), key=lambda x: x["chunk_id"])
        affected_set = set(affected_clause_groups)

        to_encode_indices: List[int] = []
        to_encode_texts: List[str] = []
        reused_count = 0

        final_vecs: List[torch.Tensor | None] = [None] * len(target_docs)
        for i, doc in enumerate(target_docs):
            cid = doc["chunk_id"]
            if doc["clause_group"] not in affected_set and cid in base_vec_map:
                final_vecs[i] = base_vec_map[cid]
                reused_count += 1
            else:
                to_encode_indices.append(i)
                to_encode_texts.append(f"{doc['title']}：{doc['text']}")

        if to_encode_texts:
            new_embs = self.embedder.encode(to_encode_texts)
            for idx_pos, emb in zip(to_encode_indices, new_embs):
                final_vecs[idx_pos] = emb

        stacked = torch.stack([v for v in final_vecs if v is not None], dim=0).to(torch.float32).contiguous()
        vec_path = self.cache_dir / f"{new_index_version}.pt"
        meta_path = self.cache_dir / f"{new_index_version}_meta.json"
        torch.save(stacked, vec_path)
        meta_path.write_text(json.dumps(target_docs, ensure_ascii=False, indent=2), encoding="utf-8")

        self.db.register_index_snapshot(
            index_version=new_index_version,
            doc_version=target_doc_version,
            embedding_model=self.embedder.model_name,
            num_chunks=len(target_docs),
            vector_path=str(vec_path),
            meta_path=str(meta_path),
            is_active=True,
            parent_version=base_index_version,
            notes=f"局部重建条款 {sorted(affected_set)}（复用 {reused_count} 条，重编码 {len(to_encode_texts)} 条）",
        )
        return {
            "new_index_version": new_index_version,
            "parent_version": base_index_version,
            "reused_chunks": reused_count,
            "reencoded_chunks": len(to_encode_texts),
            "total_chunks": len(target_docs),
        }

    def rollback_index(self, target_index_version: str) -> Dict[str, Any]:
        self.db.set_active_index(target_index_version)
        return {"active_index_version": target_index_version}

    def switch_prompt(self, target_prompt_version: str) -> Dict[str, Any]:
        self.db.set_active_prompt(target_prompt_version)
        return {"active_prompt_version": target_prompt_version}
