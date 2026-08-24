import pytest

from rag_engine.evaluate import citation_validity, keyword_coverage, retrieval_metrics_for_query, summarize_retrieval
import pandas as pd


def test_retrieval_metrics_perfect_top1():
    metrics = retrieval_metrics_for_query(["docA", "docB", "docC"], relevant_doc_ids={"docA"})
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["hit"] == 1.0
    assert metrics["reciprocal_rank"] == pytest.approx(1.0)


def test_retrieval_metrics_relevant_ranked_second():
    metrics = retrieval_metrics_for_query(["docX", "docA", "docC"], relevant_doc_ids={"docA"})
    assert metrics["reciprocal_rank"] == pytest.approx(0.5)
    assert metrics["hit"] == 1.0


def test_retrieval_metrics_no_relevant_found():
    metrics = retrieval_metrics_for_query(["docX", "docY"], relevant_doc_ids={"docA"})
    assert metrics["recall"] == 0.0
    assert metrics["hit"] == 0.0
    assert metrics["reciprocal_rank"] == 0.0


def test_retrieval_metrics_multiple_relevant_docs_partial_recall():
    metrics = retrieval_metrics_for_query(["docA", "docX", "docY"], relevant_doc_ids={"docA", "docB"})
    assert metrics["recall"] == pytest.approx(0.5)  # found docA, missed docB
    assert metrics["precision"] == pytest.approx(1 / 3)


def test_summarize_retrieval_averages_across_questions():
    results = pd.DataFrame(
        [
            {"recall": 1.0, "precision": 0.5, "hit": 1.0, "reciprocal_rank": 1.0},
            {"recall": 0.0, "precision": 0.0, "hit": 0.0, "reciprocal_rank": 0.0},
        ]
    )
    summary = summarize_retrieval(results)
    assert summary["recall@k"] == pytest.approx(0.5)
    assert summary["hit_rate@k"] == pytest.approx(0.5)


def test_citation_validity_all_valid():
    answer = "The TRIR was 1.8 [safety.txt::chunk0]."
    assert citation_validity(answer, retrieved_chunk_ids=["safety.txt::chunk0", "other.txt::chunk1"]) == 1.0


def test_citation_validity_detects_hallucinated_citation():
    answer = "The TRIR was 1.8 [nonexistent.txt::chunk0]."
    assert citation_validity(answer, retrieved_chunk_ids=["safety.txt::chunk0"]) == 0.0


def test_citation_validity_no_citations_is_vacuously_valid():
    assert citation_validity("An answer with no citation tags.", retrieved_chunk_ids=["a::chunk0"]) == 1.0


def test_keyword_coverage_partial_match():
    coverage = keyword_coverage("Meridian withdrew 184 million gallons of water.", expected_keywords=["184 million", "FY2030"])
    assert coverage == pytest.approx(0.5)


def test_keyword_coverage_case_insensitive():
    coverage = keyword_coverage("meridian's trir was 1.8", expected_keywords=["TRIR"])
    assert coverage == pytest.approx(1.0)
