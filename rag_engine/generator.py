"""Answer generation from retrieved chunks.

Two backends:

- `extractive_answer` (always available, no API key required): scores
  sentences within the retrieved chunks by query-term overlap and returns
  the top-scoring sentences verbatim, each tagged with its source chunk.
  This is a deliberately honest fallback -- it never invents text not
  present in the retrieved context, so "groundedness" is true by
  construction, at the cost of reading less like a fluent chatbot answer.

- `AnthropicGenerator` (used only if `ANTHROPIC_API_KEY` is set): sends the
  retrieved chunks to Claude with an instruction to answer strictly from the
  provided context and cite chunk ids. Any failure (missing key, network,
  API error) falls back to the extractive path rather than raising, so the
  pipeline always returns an answer.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from rag_engine.tokenize import tokenize
from rag_engine.vectorstore import RetrievedChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class AnswerResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    backend: str = "extractive"


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def extractive_answer(query: str, retrieved: list[RetrievedChunk], max_sentences: int = 3) -> AnswerResult:
    if not retrieved:
        return AnswerResult(answer="No relevant context was retrieved for this question.", citations=[], backend="extractive")

    query_tokens = set(tokenize(query))
    scored_sentences: list[tuple[float, str, str]] = []  # (score, sentence, chunk_id)
    for chunk in retrieved:
        for sentence in _split_sentences(chunk.text):
            sentence_tokens = set(tokenize(sentence))
            if not sentence_tokens:
                continue
            overlap = len(query_tokens & sentence_tokens)
            if overlap == 0:
                continue
            score = overlap / len(sentence_tokens) ** 0.5  # mild length normalization
            scored_sentences.append((score, sentence, chunk.chunk_id))

    if not scored_sentences:
        # No lexical overlap at the sentence level -- fall back to the top retrieved chunk verbatim.
        top = retrieved[0]
        return AnswerResult(answer=f"{top.text} [{top.chunk_id}]", citations=[top.chunk_id], backend="extractive")

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top_sentences = scored_sentences[:max_sentences]
    # Preserve source order for readability rather than pure score order.
    top_sentences.sort(key=lambda x: retrieved.index(next(r for r in retrieved if r.chunk_id == x[2])))

    parts = []
    citations = []
    for _, sentence, chunk_id in top_sentences:
        parts.append(f"{sentence} [{chunk_id}]")
        if chunk_id not in citations:
            citations.append(chunk_id)

    return AnswerResult(answer=" ".join(parts), citations=citations, backend="extractive")


class AnthropicGenerator:
    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")

    def is_configured(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def generate(self, query: str, retrieved: list[RetrievedChunk]) -> AnswerResult:
        if not self.is_configured():
            return extractive_answer(query, retrieved)

        try:
            import anthropic

            context = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in retrieved)
            prompt = (
                "Answer the question using ONLY the numbered context below. "
                "Cite the chunk id (e.g. [meridian_water_stewardship.txt::chunk0]) for every claim. "
                "If the context does not contain the answer, say so explicitly.\n\n"
                f"Context:\n{context}\n\nQuestion: {query}"
            )
            client = anthropic.Anthropic()
            response = client.messages.create(
                model=self.model,
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(block.text for block in response.content if getattr(block, "type", None) == "text")
            cited = [c.chunk_id for c in retrieved if c.chunk_id in text]
            return AnswerResult(answer=text.strip(), citations=cited, backend="anthropic")
        except Exception:
            return extractive_answer(query, retrieved)
