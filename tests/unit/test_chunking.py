from llama_index.core import Document

from mcp_rag.ingestion.chunking import chunk_documents, chunk_id


def doc(text, page=1, source="a.pdf"):
    return Document(
        id_=f"{source}#page={page}",
        text=text,
        metadata={"source": source, "page": page},
    )


LONG_TEXT = "This is a sentence about apples. " * 400  # ~2,800 tokens


def test_chunk_id_format():
    assert chunk_id(2, doc("x", page=5)) == "a.pdf#page=5#chunk=2"


def test_short_document_is_one_chunk():
    chunks = chunk_documents([doc("A short page.")])

    assert len(chunks) == 1
    assert chunks[0].text == "A short page."


def test_long_document_is_split_into_several_chunks():
    chunks = chunk_documents([doc(LONG_TEXT)])

    assert len(chunks) > 1


def test_chunks_keep_metadata_and_parent():
    chunks = chunk_documents([doc(LONG_TEXT, page=3)])

    for c in chunks:
        assert c.metadata == {"source": "a.pdf", "page": 3}
        assert c.ref_doc_id == "a.pdf#page=3"


def test_chunk_ids_are_deterministic_and_unique():
    first = chunk_documents([doc(LONG_TEXT)])
    second = chunk_documents([doc(LONG_TEXT)])

    ids = [c.node_id for c in first]
    assert ids == [c.node_id for c in second]
    assert len(set(ids)) == len(ids)
    assert ids[0] == "a.pdf#page=1#chunk=0"


def test_neighbouring_chunks_overlap():
    numbered = " ".join(f"Sentence number {i}." for i in range(200))
    chunks = chunk_documents([doc(numbered)], chunk_size=100, chunk_overlap=20)

    # Every sentence is unique, so a shared sentence proves real overlap:
    # the last sentence of chunk 0 must reappear in chunk 1.
    last_sentence = chunks[0].text.split(". ")[-1]
    assert last_sentence in chunks[1].text


def test_empty_input_gives_empty_list():
    assert chunk_documents([]) == []
