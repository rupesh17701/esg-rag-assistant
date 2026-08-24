"""ESG/Sustainability Report RAG Assistant -- Streamlit chat UI.

Run: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from rag_engine.evaluate import load_eval_set
from rag_engine.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = ROOT / "data" / "documents"
PERSIST_DIR = ROOT / "data" / "chroma_index"
EVAL_SET_PATH = ROOT / "data" / "eval" / "qa_eval_set.jsonl"
EVAL_REPORT_PATH = ROOT / "docs" / "eval_report.md"

st.set_page_config(page_title="ESG Report RAG Assistant", layout="wide")


@st.cache_resource
def load_pipeline(retriever_mode: str) -> RAGPipeline:
    return RAGPipeline(documents_dir=DOCUMENTS_DIR, persist_dir=PERSIST_DIR, retriever_mode=retriever_mode)


st.title("ESG / Sustainability Report RAG Assistant")
st.caption(
    "Hybrid (dense + BM25) retrieval-augmented question answering over synthetic corporate sustainability "
    "reports for **Meridian Manufacturing Co.** and **Solstice Renewables Inc.**, with citation-grounded answers."
)

with st.sidebar:
    st.header("Controls")
    retriever_mode = st.radio("Retriever", ["hybrid", "dense", "sparse"], index=0, help="hybrid = dense + BM25 fused via Reciprocal Rank Fusion")
    top_k = st.slider("Chunks retrieved (k)", 1, 8, 5)
    st.markdown("---")
    st.markdown(
        "**Generation backend**: uses Claude if `ANTHROPIC_API_KEY` is set in the environment; otherwise falls "
        "back to an extractive answer built only from retrieved sentences (always grounded by construction)."
    )
    if EVAL_REPORT_PATH.exists():
        with st.expander("Retrieval evaluation report"):
            st.markdown(EVAL_REPORT_PATH.read_text())

pipeline = load_pipeline(retriever_mode)
st.caption(f"Indexed {len(pipeline.chunks)} chunks from {len(set(c.doc_id for c in pipeline.chunks))} documents.")

eval_set = load_eval_set(EVAL_SET_PATH) if EVAL_SET_PATH.exists() else []
sample_questions = [""] + [item["question"] for item in eval_set]
sample_choice = st.selectbox("Try a sample question (or type your own below)", sample_questions)

query = st.text_input("Ask a question about Meridian's or Solstice's sustainability report:", value=sample_choice)

if st.button("Ask", type="primary") and query.strip():
    with st.spinner("Retrieving and generating..."):
        answer, retrieved = pipeline.ask(query, top_k=top_k)

    st.subheader("Answer")
    st.markdown(answer.answer)
    st.caption(f"Backend: {answer.backend} · Citations: {', '.join(answer.citations) if answer.citations else 'none'}")

    st.subheader("Retrieved context")
    for chunk in retrieved:
        with st.expander(f"{chunk.chunk_id}  (score: {chunk.score:.3f})"):
            st.write(chunk.text)
