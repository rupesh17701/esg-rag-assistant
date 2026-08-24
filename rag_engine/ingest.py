"""Load and chunk source documents.

Chunking strategy: fixed-size word windows with overlap. This is a
deliberately simple, fully deterministic strategy -- chosen over
sentence-boundary or semantic chunking so that chunk boundaries are
reproducible and easy to reason about when debugging retrieval quality,
which matters more for a small (~12 document) corpus than squeezing out
marginal gains from a fancier splitter. `docs/METHODOLOGY.md` discusses the
tradeoff and when a semantic/recursive splitter would be worth the added
complexity at larger corpus scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CHUNK_WORDS = 90
DEFAULT_OVERLAP_WORDS = 20


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int


def load_documents(documents_dir: Path | str) -> dict[str, str]:
    """Read every .txt file in documents_dir into {doc_id: full_text}."""
    documents_dir = Path(documents_dir)
    docs = {}
    for path in sorted(documents_dir.glob("*.txt")):
        docs[path.name] = path.read_text().strip()
    if not docs:
        raise FileNotFoundError(f"No .txt documents found in {documents_dir}")
    return docs


def chunk_text(
    doc_id: str,
    text: str,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split text into overlapping fixed-size word windows."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    words = text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    index = 0
    stride = chunk_words - overlap_words
    while start < len(words):
        window = words[start : start + chunk_words]
        chunk_text_value = " ".join(window)
        chunks.append(Chunk(chunk_id=f"{doc_id}::chunk{index}", doc_id=doc_id, text=chunk_text_value, chunk_index=index))
        if start + chunk_words >= len(words):
            break
        start += stride
        index += 1
    return chunks


def build_corpus(documents_dir: Path | str, chunk_words: int = DEFAULT_CHUNK_WORDS, overlap_words: int = DEFAULT_OVERLAP_WORDS) -> list[Chunk]:
    """Load every document in documents_dir and return the flattened list of chunks."""
    docs = load_documents(documents_dir)
    corpus: list[Chunk] = []
    for doc_id, text in docs.items():
        corpus.extend(chunk_text(doc_id, text, chunk_words, overlap_words))
    return corpus
