"""Retrieval and generation evaluation harness.

This is the part of a RAG system that is actually hard to get right in
production, and the part most portfolio RAG demos skip entirely: does the
retriever surface the right document, and does the generated answer stay
grounded in what was retrieved? Both are measured here against a small
hand-labeled question set (`data/eval/qa_eval_set.jsonl`) rather than
asserted anecdotally.

Retrieval metrics (standard IR metrics, not RAG-specific):
  - Recall@k: of the documents relevant to the question, what fraction were
    retrieved in the top k?
  - Precision@k: of the top k retrieved chunks, what fraction belong to a
    relevant document?
  - Hit@k: did *any* relevant document appear in the top k? (binary)
  - MRR (mean reciprocal rank): 1 / rank of the first relevant result,
    averaged across questions -- rewards ranking relevant results early,
    not just including them somewhere in the top k.

Generation metrics (heuristic proxies, not an LLM-judge faithfulness
score -- see docs/METHODOLOGY.md for why):
  - Citation validity: every citation tag in the generated answer must
    correspond to an actually retrieved chunk. This is checked exactly
    (not a heuristic) and catches hallucinated citations.
  - Keyword coverage: fraction of the eval set's hand-picked
    `expected_answer_keywords` that appear (case-insensitive) in the
    generated answer -- a coarse proxy for "did the answer contain the
    right fact," not a substitute for human or LLM-judge grading.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


def load_eval_set(path: Path | str) -> list[dict]:
    path = Path(path)
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_metrics_for_query(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> dict:
    k = len(retrieved_doc_ids)
    retrieved_relevant = [d for d in retrieved_doc_ids if d in relevant_doc_ids]
    recall = len(set(retrieved_relevant)) / len(relevant_doc_ids) if relevant_doc_ids else 0.0
    precision = len(retrieved_relevant) / k if k else 0.0
    hit = 1.0 if retrieved_relevant else 0.0

    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {"recall": recall, "precision": precision, "hit": hit, "reciprocal_rank": reciprocal_rank}


def evaluate_retriever(retriever, eval_set: list[dict], k: int = 5) -> pd.DataFrame:
    """retriever must expose .query(question, top_k) -> list[RetrievedChunk]."""
    rows = []
    for item in eval_set:
        retrieved = retriever.query(item["question"], top_k=k)
        retrieved_doc_ids = [r.doc_id for r in retrieved]
        metrics = retrieval_metrics_for_query(retrieved_doc_ids, set(item["relevant_doc_ids"]))
        rows.append({"id": item["id"], "question": item["question"], **metrics})
    return pd.DataFrame(rows)


def summarize_retrieval(results: pd.DataFrame) -> dict:
    return {
        "recall@k": results["recall"].mean(),
        "precision@k": results["precision"].mean(),
        "hit_rate@k": results["hit"].mean(),
        "mrr": results["reciprocal_rank"].mean(),
    }


_CITATION_RE = re.compile(r"\[([^\[\]]+::chunk\d+)\]")


def citation_validity(answer_text: str, retrieved_chunk_ids: list[str]) -> float:
    """Fraction of citation tags in answer_text that match an actually retrieved chunk id.

    Returns 1.0 (vacuously) if the answer contains no citation tags at all --
    that's a separate failure mode (an ungrounded answer), tracked by
    keyword coverage instead.
    """
    cited = _CITATION_RE.findall(answer_text)
    if not cited:
        return 1.0
    valid = sum(1 for c in cited if c in retrieved_chunk_ids)
    return valid / len(cited)


def keyword_coverage(answer_text: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    answer_lower = answer_text.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return found / len(expected_keywords)


def evaluate_generation(pipeline, eval_set: list[dict], k: int = 5) -> pd.DataFrame:
    """pipeline must expose .ask(question, top_k) -> (AnswerResult, list[RetrievedChunk])."""
    rows = []
    for item in eval_set:
        answer, retrieved = pipeline.ask(item["question"], top_k=k)
        retrieved_chunk_ids = [r.chunk_id for r in retrieved]
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "backend": answer.backend,
                "citation_validity": citation_validity(answer.answer, retrieved_chunk_ids),
                "keyword_coverage": keyword_coverage(answer.answer, item["expected_answer_keywords"]),
            }
        )
    return pd.DataFrame(rows)
