"""Passage embeddings with BAAI/bge-small-en-v1.5 (CPU by default)."""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .windowing import Window

class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5",
                 device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)

    def embed_windows(self, windows: list[Window]) -> np.ndarray:
        texts = [w.text for w in windows]
        # bge-small: no prefix needed for passages; normalize for cosine.
        emb = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)