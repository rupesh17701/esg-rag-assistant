"""Build (or rebuild) the persistent Chroma index from data/documents.

Run: python scripts/build_index.py
"""

from __future__ import annotations

from pathlib import Path

from rag_engine.ingest import build_corpus
from rag_engine.vectorstore import VectorStore

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = ROOT / "data" / "documents"
PERSIST_DIR = ROOT / "data" / "chroma_index"


def main() -> None:
    chunks = build_corpus(DOCUMENTS_DIR)
    print(f"Loaded {len(chunks)} chunks from {DOCUMENTS_DIR}")
    store = VectorStore(PERSIST_DIR)
    store.index_chunks(chunks)
    print(f"Indexed {store.count()} chunks into {PERSIST_DIR}")


if __name__ == "__main__":
    main()
