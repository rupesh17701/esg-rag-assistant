from rag_engine.generator import extractive_answer
from rag_engine.vectorstore import RetrievedChunk


def test_extractive_answer_picks_sentence_with_query_term_overlap():
    chunk = RetrievedChunk(
        chunk_id="water.txt::chunk0",
        doc_id="water.txt",
        text="Meridian operates four facilities. Meridian withdrew 184 million gallons of water in FY2024. Water discharge is monitored for compliance.",
        score=0.9,
    )
    result = extractive_answer("How much water did Meridian withdraw?", [chunk], max_sentences=1)

    assert "184 million gallons" in result.answer
    assert result.citations == ["water.txt::chunk0"]
    assert result.backend == "extractive"


def test_extractive_answer_cites_only_retrieved_chunks():
    chunk_a = RetrievedChunk(chunk_id="a::chunk0", doc_id="a", text="Women held 27 percent of management roles at Meridian in FY2024.", score=0.9)
    chunk_b = RetrievedChunk(chunk_id="b::chunk0", doc_id="b", text="Meridian's TRIR was 1.8 in FY2024, down from 2.4 in FY2023.", score=0.8)

    result = extractive_answer("What was Meridian's TRIR in FY2024?", [chunk_a, chunk_b], max_sentences=2)

    assert set(result.citations).issubset({"a::chunk0", "b::chunk0"})
    assert "b::chunk0" in result.citations  # the actually relevant chunk must be cited


def test_extractive_answer_handles_no_retrieved_chunks():
    result = extractive_answer("Any question", [])
    assert result.citations == []
    assert "No relevant context" in result.answer


def test_extractive_answer_falls_back_to_top_chunk_when_no_lexical_overlap():
    chunk = RetrievedChunk(chunk_id="x::chunk0", doc_id="x", text="Zebra hippopotamus quokka.", score=0.5)
    result = extractive_answer("unrelated gibberish query terms", [chunk])
    assert result.citations == ["x::chunk0"]
    assert "x::chunk0" in result.answer
