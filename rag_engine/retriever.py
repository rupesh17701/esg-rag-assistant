"""Sparse (BM25) retrieval and dense+sparse hybrid fusion.

Dense embeddings are strong on paraphrase/semantic queries but weak on
exact numbers, codes, and rare proper nouns -- precisely the kind of tokens
that dominate a sustainability report ("184 million gallons", "TRIR",
"FY2030"). BM25 is the reverse: strong on exact lexical overlap, weak on
paraphrase. Hybrid retrieval, fusing both rankings, is standard practice in
production RAG systems for exactly this reason -- see
`docs/METHODOLOGY.md` for the measured comparison on this project's eval
set.
"""

from __future__ import annotations

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from rag_engine.ingest import Chunk
from rag_engine.tokenize import tokenize
from rag_engine.vectorstore import RetrievedChunk, VectorStore


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks = chunks
        self._tokenized_corpus = [tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        scores = self._bm25.get_scores(tokenize(query_text))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            RetrievedChunk(chunk_id=self.chunks[i].chunk_id, doc_id=self.chunks[i].doc_id, text=self.chunks[i].text, score=float(scores[i]))
            for i in ranked_indices
        ]


@dataclass
class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) of a dense vector store and a BM25 index.

    RRF score for a chunk = sum over each retriever's ranked list, of
    1 / (k_rrf + rank). It needs no score normalization across retrievers
    (dense cosine similarity and BM25 scores are not on the same scale),
    which is why RRF -- not a weighted score average -- is the standard
    fusion method for combining heterogeneous rankers.
    """

    dense: VectorStore
    sparse: BM25Retriever
    k_rrf: int = 60

    def query(self, query_text: str, top_k: int = 5, fetch_k: int = 20) -> list[RetrievedChunk]:
        dense_results = self.dense.query(query_text, top_k=fetch_k)
        sparse_results = self.sparse.query(query_text, top_k=fetch_k)

        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, RetrievedChunk] = {}
        for ranked_list in (dense_results, sparse_results):
            for rank, chunk in enumerate(ranked_list, start=1):
                fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.k_rrf + rank)
                chunk_lookup[chunk.chunk_id] = chunk

        ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
        return [
            RetrievedChunk(chunk_id=cid, doc_id=chunk_lookup[cid].doc_id, text=chunk_lookup[cid].text, score=fused_scores[cid])
            for cid in ranked_ids
        ]
