"""Initialize SQLite DB, build self-authored v1/v2 corpus, and encode GPU index snapshots idx_v1 & idx_v2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_dataset import main as build_dataset_main
from src.db import RagOpsDB
from src.embedder import GpuEmbedder


def main() -> None:
    build_dataset_main()
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    db = RagOpsDB(ROOT / cfg["db_path"])

    v1_data = json.loads((ROOT / "data" / "corpus_v1.json").read_text(encoding="utf-8"))
    v2_data = json.loads((ROOT / "data" / "corpus_v2.json").read_text(encoding="utf-8"))
    db.upsert_documents("doc_v1", v1_data["chunks"])
    db.upsert_documents("doc_v2", v2_data["chunks"])

    embedder = GpuEmbedder(
        model_name=cfg["embedding"]["model_name"],
        normalize=cfg["embedding"]["normalize"],
    )
    cache_dir = ROOT / cfg["embedding"]["cache_dir"]

    for idx_ver, doc_ver, chunks, active, note in [
        ("idx_v1", "doc_v1", v1_data["chunks"], False, "2024旧版条款初始索引快照"),
        ("idx_v2", "doc_v2", v2_data["chunks"], True, "2026修订版现行完整索引快照"),
    ]:
        vec_p = cache_dir / f"{idx_ver}.pt"
        meta_p = cache_dir / f"{idx_ver}_meta.json"
        vecs, sorted_meta = embedder.build_and_save_index(chunks, vec_p, meta_p)
        db.register_index_snapshot(
            index_version=idx_ver,
            doc_version=doc_ver,
            embedding_model=embedder.model_name,
            num_chunks=len(sorted_meta),
            vector_path=str(vec_p),
            meta_path=str(meta_p),
            is_active=active,
            parent_version="idx_v1" if idx_ver == "idx_v2" else None,
            notes=note,
        )
        print(f"Built {idx_ver} ({doc_ver}): shape={tuple(vecs.shape)}, device={embedder.device}")

    print("System initialization complete.")


if __name__ == "__main__":
    main()
