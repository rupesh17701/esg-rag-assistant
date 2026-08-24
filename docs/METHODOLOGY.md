# Methodology

## Corpus

`data/documents/` holds twelve synthetic sustainability-report sections for
two fictitious companies -- **Meridian Manufacturing Co.** (also the
subject of the companion [ESG Carbon Accounting & Scoring
Platform](https://github.com/rupesh17701/esg-carbon-platform) project) and
**Solstice Renewables Inc.**, a distractor company included specifically so
retrieval precision can be measured: a good retriever must not surface
Solstice content for a Meridian-specific question just because both
documents discuss "emissions" or "workforce."

## Chunking

Fixed-size word windows (90 words, 20-word overlap) rather than
sentence-boundary or semantic chunking. At this corpus scale (12 documents,
~50 chunks) the simpler, fully deterministic strategy makes retrieval
failures easy to debug -- you always know exactly what text a chunk id maps
to -- and the overlap prevents a fact from being silently split across a
chunk boundary. A production system ingesting hundreds of heterogeneous
PDFs would likely need a recursive/semantic splitter that respects
section headers and tables; that added complexity isn't justified at this
scale.

## Retrieval: dense, sparse, and hybrid

Three retrieval strategies are implemented and compared, not just one:

- **Dense** (`rag_engine/vectorstore.py`): `all-MiniLM-L6-v2` sentence
  embeddings (cosine similarity) in a persistent Chroma collection. Strong
  on paraphrase and conceptual queries ("What is Meridian doing about
  renewable energy?"); weak on exact numbers and codes.
- **Sparse** (`rag_engine/retriever.py::BM25Retriever`): Okapi BM25 over a
  simple lowercase tokenizer. Strong on exact lexical/numeric matches ("184
  million gallons", "TRIR"); weak on paraphrase.
- **Hybrid** (`HybridRetriever`): Reciprocal Rank Fusion (RRF) of the two
  rankings -- `score(chunk) = sum over retrievers of 1 / (60 + rank)`. RRF
  is used instead of a weighted score average because dense cosine
  similarity and BM25 scores are not on comparable scales; RRF only needs
  each retriever's *rank order*, not calibrated scores.

`scripts/run_eval.py` measures Recall@5, Precision@5, Hit Rate@5, and MRR
for all three strategies against the hand-labeled question set and writes
the comparison to `docs/eval_report.md` -- see that file (generated, not
hand-edited) for the actual measured numbers on this corpus, and the
project README for the headline comparison.

## Generation and citation grounding

Every generated answer is expected to cite the chunk id(s) it drew from, in
`[doc_id::chunkN]` form. Two backends:

- **Extractive** (default, always available): scores sentences within the
  retrieved chunks by query-term overlap and returns the top-scoring
  sentences verbatim with their source chunk tagged. It cannot hallucinate
  a fact not present in a retrieved chunk, by construction -- the tradeoff
  is a less fluent, more "assembled" answer than a generative model would
  produce.
- **Claude** (`rag_engine/generator.py::AnthropicGenerator`, used only when
  `ANTHROPIC_API_KEY` is set): sends the retrieved chunks to Claude with an
  instruction to answer strictly from context and cite chunk ids. Falls
  back to the extractive path on any error (missing key, network, API
  failure) so the pipeline never breaks.

## Evaluation: what's measured and what's a proxy

- **Retrieval metrics** (Recall@k, Precision@k, Hit Rate@k, MRR) are exact,
  standard information-retrieval metrics computed against hand-labeled
  ground truth (`data/eval/qa_eval_set.jsonl`) -- not a heuristic.
- **Citation validity** is checked exactly: every `[chunk_id]` tag in a
  generated answer is looked up against the chunks that were actually
  retrieved for that question, so a hallucinated citation is caught
  deterministically.
- **Keyword coverage** is a heuristic proxy for answer correctness (does a
  hand-picked expected keyword/number appear in the answer?), not a
  substitute for human grading or an LLM-as-judge faithfulness score. It's
  reported as a proxy explicitly rather than dressed up as a real accuracy
  metric -- a genuine LLM-judge evaluation (e.g. via RAGAS) is a natural
  next step and is called out as a limitation, not silently assumed.

## Known limitations

- The corpus is synthetic and small (12 documents); retrieval metrics at
  this scale are illustrative of the *methodology*, not a claim about
  performance on a real enterprise document set with thousands of pages,
  scanned PDFs, and tables.
- The extractive fallback is the only generation path actually exercised
  without a paid API key; the Claude backend is implemented and unit-tested
  for its fallback behavior, but end-to-end generation quality with a live
  key has not been evaluated as part of this project.
