# ESG / Sustainability Report RAG Assistant

A retrieval-augmented question-answering system over corporate
sustainability disclosures, built around the part of RAG that's actually
hard and actually hireable: **hybrid retrieval, citation grounding, and a
measured evaluation harness** — not a thin wrapper around an LLM API.
Industry hiring guides for RAG roles in 2026 are explicit that "the
defensible skill is retrieval evaluation, not infrastructure" ([kore1.com,
Hire RAG Engineers 2026](https://www.kore1.com/hire-rag-engineers-2026/)),
so that's what this project is built to demonstrate.

![CI](https://github.com/rupesh17701/esg-rag-assistant/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Retrieval comparison](docs/screenshots/retrieval_comparison.png)

## What it does

- **Hybrid retrieval**: dense embeddings (`all-MiniLM-L6-v2` via
  sentence-transformers, in a persistent Chroma vector store) fused with
  sparse BM25 lexical search via **Reciprocal Rank Fusion (RRF)** —
  implemented from scratch, not just imported, so the fusion math is
  actually understood rather than a black-box library call.
- **Citation-grounded generation**: every answer cites the `[doc_id::chunkN]`
  it was drawn from. A deterministic extractive backend (always available,
  cannot hallucinate a fact not present in retrieved text) is the default;
  an optional Claude backend is used automatically if `ANTHROPIC_API_KEY`
  is set, falling back to extractive on any failure.
- **A real evaluation harness** (`scripts/run_eval.py`), not just a demo:
  Recall@k, Precision@k, Hit Rate@k, and MRR computed against a 24-question
  hand-labeled set, comparing dense-only, BM25-only, and hybrid retrieval —
  plus citation-validity and answer-keyword-coverage checks on generation.
- **Interactive Streamlit chat UI** with a retriever-mode switch, so you can
  watch dense vs. sparse vs. hybrid disagree on the same question live.

See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the full design
rationale (chunking strategy, why RRF instead of a weighted score average,
what the generation metrics do and don't measure) and
[`docs/eval_report.md`](docs/eval_report.md) for the raw generated results.

## Measured retrieval results (24-question eval set, k=5)

| Retriever | Recall@5 | Precision@5 | Hit Rate@5 | MRR |
|---|---|---|---|---|
| Dense | 1.000 | 0.492 | 1.000 | **0.967** |
| Sparse (BM25) | 1.000 | 0.400 | 1.000 | 0.887 |
| Hybrid (RRF) | 1.000 | 0.450 | 1.000 | 0.938 |

**Honest reading of this result**: dense retrieval alone had the best MRR
here, not hybrid. The eval set deliberately includes eight paraphrased
questions with no shared vocabulary with their source text (to stress-test
semantic retrieval) alongside sixteen direct-fact questions — on this mix,
at this corpus size (12 documents, 33 chunks), paraphrase-heavy queries
favor dense embeddings enough that BM25's exact-match strength doesn't pull
hybrid ahead. Hybrid retrieval's advantage shows up more on corpora with a
higher share of exact-match queries (codes, figures, acronyms) than on a
small, paraphrase-heavy set like this one — see the per-question breakdown
in `docs/eval_report.md` for where each retriever actually wins or loses.
Generation citation validity is a clean 1.000 (no hallucinated citations,
checked exactly, not estimated) and keyword coverage is 0.750 — see
`docs/METHODOLOGY.md` for why that number is a coarse proxy, not a
faithfulness score.

## Architecture

```
data/
  documents/        # 12 synthetic sustainability-report sections, 2 fictitious companies
  eval/qa_eval_set.jsonl   # 24 hand-labeled (question, relevant_doc_ids, expected_keywords)
  chroma_index/      # persisted vector store (generated, gitignored)
rag_engine/
  ingest.py          # document loading + overlapping fixed-size chunking
  embeddings.py       # sentence-transformers wrapper
  vectorstore.py      # Chroma-backed dense retriever
  retriever.py         # BM25 sparse retriever + RRF hybrid fusion
  generator.py          # extractive (default) + optional Claude generation, both citation-tagged
  pipeline.py            # ties ingest -> retrieve -> generate together
  evaluate.py             # retrieval IR metrics + citation validity + keyword coverage
scripts/
  build_index.py    # (re)build the persistent Chroma index
  run_eval.py       # run the full eval harness, write docs/eval_report.md + comparison chart
app.py              # Streamlit chat UI
tests/              # 22 tests: chunking, BM25 ranking, RRF fusion math, extractive grounding, eval metrics
```

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m pytest tests/ -v          # 22 tests, no model download required
python scripts/build_index.py       # builds the Chroma index (downloads all-MiniLM-L6-v2, ~80MB, first run only)
python scripts/run_eval.py          # full retrieval + generation evaluation -> docs/eval_report.md
streamlit run app.py                # chat UI at http://localhost:8501
```

Optional: set `ANTHROPIC_API_KEY` before running to use Claude for
generation instead of the extractive fallback.

## Notes on the data

All twelve source documents in `data/documents/` are **synthetic**,
written for this project — not real company disclosures. Meridian
Manufacturing Co. is the same fictitious company used in the companion
[ESG Carbon Accounting & Scoring
Platform](https://github.com/rupesh17701/esg-carbon-platform) project;
Solstice Renewables Inc. is included purely as a distractor company so
retrieval *precision* (not retrieving the wrong company's numbers) is
actually measurable.
