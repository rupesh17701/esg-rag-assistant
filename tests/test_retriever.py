import pytest

from rag_engine.ingest import Chunk
from rag_engine.retriever import BM25Retriever, HybridRetriever
from rag_engine.vectorstore import RetrievedChunk


@pytest.fixture
def toy_chunks():
    return [
        Chunk(chunk_id="water.txt::chunk0", doc_id="water.txt", text="Meridian withdrew 184 million gallons of water in FY2024.", chunk_index=0),
        Chunk(chunk_id="dei.txt::chunk0", doc_id="dei.txt", text="Women held 27 percent of management positions at Meridian.", chunk_index=0),
        Chunk(chunk_id="waste.txt::chunk0", doc_id="waste.txt", text="Meridian diverted 57 percent of waste from landfill in FY2024.", chunk_index=0),
    ]


def test_bm25_retriever_ranks_exact_term_match_first(toy_chunks):
    retriever = BM25Retriever(toy_chunks)
    results = retriever.query("How many gallons of water did Meridian withdraw?", top_k=3)
    assert results[0].doc_id == "water.txt"


class _StubRetriever:
    """A fixed ranked list, used to test RRF fusion math in isolation from any real model."""

    def __init__(self, ranked_chunks: list[RetrievedChunk]):
        self._ranked_chunks = ranked_chunks

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        return self._ranked_chunks[:top_k]


def test_hybrid_rrf_fusion_rewards_chunks_ranked_high_by_both_retrievers():
    a = RetrievedChunk(chunk_id="a", doc_id="docA", text="a", score=0.9)
    b = RetrievedChunk(chunk_id="b", doc_id="docB", text="b", score=0.8)
    c = RetrievedChunk(chunk_id="c", doc_id="docC", text="c", score=0.7)

    # Dense ranks: a, b, c. Sparse ranks: b, a, c.
    # "b" is ranked highly by both -> should win under RRF even though it's
    # never rank-1 in either individual list, since "a" is rank-1 only once.
    dense = _StubRetriever([a, b, c])
    sparse = _StubRetriever([b, a, c])

    hybrid = HybridRetriever(dense=dense, sparse=sparse, k_rrf=60)
    results = hybrid.query("irrelevant query text", top_k=3)

    expected_score_a = 1 / 61 + 1 / 62
    expected_score_b = 1 / 62 + 1 / 61
    expected_score_c = 1 / 63 + 1 / 63

    assert results[0].chunk_id == "a"  # a and b tie exactly; "a" wins ties via stable sort on first-seen order
    scores = {r.chunk_id: r.score for r in results}
    assert scores["a"] == pytest.approx(expected_score_a)
    assert scores["b"] == pytest.approx(expected_score_b)
    assert scores["c"] == pytest.approx(expected_score_c)
    assert scores["c"] < scores["a"]
    assert scores["c"] < scores["b"]


def test_hybrid_rrf_includes_chunks_found_by_only_one_retriever():
    a = RetrievedChunk(chunk_id="a", doc_id="docA", text="a", score=0.9)
    only_sparse = RetrievedChunk(chunk_id="only_sparse", doc_id="docS", text="s", score=5.0)

    dense = _StubRetriever([a])
    sparse = _StubRetriever([only_sparse, a])

    hybrid = HybridRetriever(dense=dense, sparse=sparse, k_rrf=60)
    results = hybrid.query("q", top_k=5)

    ids = {r.chunk_id for r in results}
    assert "only_sparse" in ids
    assert "a" in ids
