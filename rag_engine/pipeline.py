"""End-to-end RAG pipeline: ingest -> retrieve -> generate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_engine.generator import AnswerResult, AnthropicGenerator, extractive_answer
from rag_engine.ingest import build_corpus
from rag_engine.retriever import BM25Retriever, HybridRetriever
from rag_engine.vectorstore import RetrievedChunk, VectorStore

RETRIEVER_MODES = ("dense", "sparse", "hybrid")


@dataclass
class RAGPipeline:
    documents_dir: Path
    persist_dir: Path
    retriever_mode: str = "hybrid"

    def __post_init__(self):
        if self.retriever_mode not in RETRIEVER_MODES:
            raise ValueError(f"retriever_mode must be one of {RETRIEVER_MODES}")
        self.chunks = build_corpus(self.documents_dir)
        self.vector_store = VectorStore(self.persist_dir)
        if self.vector_store.count() != len(self.chunks):
            self.vector_store.index_chunks(self.chunks)
        self.bm25 = BM25Retriever(self.chunks)
        self.hybrid = HybridRetriever(dense=self.vector_store, sparse=self.bm25)
        self.generator = AnthropicGenerator()

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self.retriever_mode == "dense":
            return self.vector_store.query(query, top_k=top_k)
        if self.retriever_mode == "sparse":
            return self.bm25.query(query, top_k=top_k)
        return self.hybrid.query(query, top_k=top_k)

    def ask(self, query: str, top_k: int = 5) -> tuple[AnswerResult, list[RetrievedChunk]]:
        retrieved = self.retrieve(query, top_k=top_k)
        if self.generator.is_configured():
            answer = self.generator.generate(query, retrieved)
        else:
            answer = extractive_answer(query, retrieved)
        return answer, retrieved
