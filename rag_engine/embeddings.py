"""Dense embedding model wrapper.

Uses sentence-transformers' all-MiniLM-L6-v2: a small (~80MB), CPU-friendly
model that is fast enough for interactive use without a GPU, at some cost in
embedding quality versus larger models -- an appropriate tradeoff for a
demo-scale corpus and matches the "CPU-friendly, resource-modest by default"
guidance for unverified hardware.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return an (n_texts, dim) array of L2-normalized embeddings."""
    model = _load_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embeddings)


def embed_query(query: str) -> np.ndarray:
    return embed_texts([query])[0]
