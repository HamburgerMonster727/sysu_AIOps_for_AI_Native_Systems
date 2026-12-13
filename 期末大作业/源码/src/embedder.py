"""GPU text encoder wrapper with deterministic caching for corpus and query embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from sentence_transformers import SentenceTransformer


class GpuEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str | None = None,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.normalize = normalize
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64) -> torch.Tensor:
        """Encode texts on GPU and return float32 CPU tensor of shape [N, D]."""
        emb = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            device=self.device,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return emb.detach().to(dtype=torch.float32, device="cpu").contiguous()

    def build_and_save_index(
        self,
        chunks: List[Dict[str, Any]],
        vector_path: str | Path,
        meta_path: str | Path,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Sort chunks by chunk_id ascending (deterministic tie-break), encode on GPU, and save."""
        sorted_chunks = sorted(chunks, key=lambda x: x["chunk_id"])
        texts = [f"{c['title']}：{c['text']}" for c in sorted_chunks]
        vectors = self.encode(texts)

        vec_p = Path(vector_path)
        meta_p = Path(meta_path)
        vec_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.parent.mkdir(parents=True, exist_ok=True)

        torch.save(vectors, vec_p)
        meta_p.write_text(json.dumps(sorted_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        return vectors, sorted_chunks


def load_index_files(
    vector_path: str | Path,
    meta_path: str | Path,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    vectors = torch.load(vector_path, map_location="cpu", weights_only=True).to(torch.float32).contiguous()
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    return vectors, meta
