from rag_engine.ingest import build_corpus, chunk_text, load_documents


def test_chunk_text_respects_overlap():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text("doc.txt", text, chunk_words=30, overlap_words=10)

    assert len(chunks) > 1
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert len(first_words) == 30
    # Last 10 words of chunk 0 should equal the first 10 words of chunk 1 (the overlap).
    assert first_words[-10:] == second_words[:10]


def test_chunk_text_ids_are_unique_and_ordered():
    text = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_text("doc.txt", text, chunk_words=90, overlap_words=20)

    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids == [f"doc.txt::chunk{i}" for i in range(len(chunks))]


def test_chunk_text_short_document_single_chunk():
    text = "Only a few words here."
    chunks = chunk_text("short.txt", text, chunk_words=90, overlap_words=20)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_chunk_text_rejects_overlap_ge_chunk_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("doc.txt", "a b c", chunk_words=10, overlap_words=10)


def test_load_documents_and_build_corpus(tmp_path):
    (tmp_path / "a.txt").write_text("Alpha document about emissions and water.")
    (tmp_path / "b.txt").write_text("Beta document about workforce diversity.")

    docs = load_documents(tmp_path)
    assert set(docs) == {"a.txt", "b.txt"}

    corpus = build_corpus(tmp_path, chunk_words=90, overlap_words=20)
    assert {c.doc_id for c in corpus} == {"a.txt", "b.txt"}
