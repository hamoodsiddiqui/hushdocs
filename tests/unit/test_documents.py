from mcp_rag.ingestion.documents import pages_to_documents


def page(n, text, source="a.pdf"):
    return {"source": source, "page": n, "text": text}


def test_one_document_per_page_with_metadata():
    docs = pages_to_documents([page(1, "First"), page(2, "Second")])

    assert [d.text for d in docs] == ["First", "Second"]
    assert docs[0].metadata == {"source": "a.pdf", "page": 1}
    assert docs[1].metadata == {"source": "a.pdf", "page": 2}


def test_ids_are_deterministic():
    pages = [page(3, "Hello")]

    first = pages_to_documents(pages)
    second = pages_to_documents(pages)

    assert first[0].id_ == "a.pdf#page=3"
    assert first[0].id_ == second[0].id_


def test_blank_pages_are_skipped():
    docs = pages_to_documents([page(1, ""), page(2, "  \n "), page(3, "Text")])

    assert [d.metadata["page"] for d in docs] == [3]


def test_empty_input_gives_empty_list():
    assert pages_to_documents([]) == []
