"""Chroma-backed dense vector store for the chunk corpus."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from rag_engine.embeddings import embed_query, embed_texts
from rag_engine.ingest import Chunk

COLLECTION_NAME = "esg_reports"


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    score: float


class VectorStore:
    """Thin wrapper around a persistent Chroma collection, using our own
    sentence-transformers embeddings rather than Chroma's default embedder,
    so the embedding model is explicit and shared with any sparse/hybrid
    retrieval code that needs the same chunk corpus."""

    def __init__(self, persist_dir: Path | str):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )

    def index_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("no chunks to index")
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts)
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=[{"doc_id": c.doc_id, "chunk_index": c.chunk_index} for c in chunks],
        )

    def count(self) -> int:
        return self.collection.count()

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_embedding = embed_query(query_text)
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        retrieved = []
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            # Chroma returns cosine *distance*; convert to a similarity score in [0, 1]-ish for readability.
            similarity = 1.0 - distance
            retrieved.append(RetrievedChunk(chunk_id=chunk_id, doc_id=metadata["doc_id"], text=text, score=similarity))
        return retrieved
