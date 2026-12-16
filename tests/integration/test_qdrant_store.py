"""Embedded Qdrant on a real folder (tmp_path), with tiny hand-made vectors."""

import pytest
from llama_index.core import Document

from mcp_rag.ingestion.chunking import chunk_documents
from mcp_rag.retrieval.similarity import top_k
from mcp_rag.retrieval.vector_store import (
    CHUNK_ID_KEY,
    add_chunks,
    delete_source,
    open_store,
    query_store,
    source_exists,
)

TEXTS = {1: "Invoices must be paid within 30 days.", 2: "Cats sleep most of the day.", 3: "Late payment costs a fee."}
VECTORS = {1: [1.0, 0.0, 0.0], 2: [0.0, 1.0, 0.0], 3: [0.7, 0.0, 0.7]}
PAYMENT_QUESTION = [0.9, 0.1, 0.2]


def make_chunks():
    docs = [
        Document(id_=f"a.pdf#page={p}", text=t, metadata={"source": "a.pdf", "page": p})
        for p, t in TEXTS.items()
    ]
    chunks = chunk_documents(docs)
    for c in chunks:
        c.embedding = VECTORS[c.metadata["page"]]
    return chunks


def count(store):
    return store.client.count(store.collection_name).count


# --- open_store ---

def test_creates_missing_folders(tmp_path):
    path = tmp_path / "nested" / "qdrant"
    with open_store(path):
        pass
    assert path.is_dir()


def test_folder_is_locked_while_open(tmp_path, monkeypatch):
    import mcp_rag.retrieval.vector_store as vs

    monkeypatch.setattr(vs, "LOCK_WAIT_SECONDS", 0.3)
    with open_store(tmp_path):
        with pytest.raises(RuntimeError, match="in use by another"):  # IndexBusyError is a RuntimeError
            with open_store(tmp_path):
                pass


def test_lock_is_released_after_the_block_even_on_error(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with open_store(tmp_path):
            1 / 0
    with open_store(tmp_path):  # would raise RuntimeError if still locked
        pass


# --- add_chunks ---

def test_add_returns_number_written(tmp_path):
    with open_store(tmp_path) as store:
        assert add_chunks(store, make_chunks()) == 3
        assert count(store) == 3


def test_adding_same_chunks_twice_does_not_duplicate(tmp_path):
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks())
        add_chunks(store, make_chunks())
        assert count(store) == 3


def test_add_empty_list_writes_nothing(tmp_path):
    with open_store(tmp_path) as store:
        assert add_chunks(store, []) == 0
        assert query_store(store, PAYMENT_QUESTION) == []


def test_add_requires_embeddings(tmp_path):
    chunks = make_chunks()
    chunks[1].embedding = None
    with open_store(tmp_path) as store:
        with pytest.raises(ValueError, match="embedding"):
            add_chunks(store, chunks)


# --- query_store ---

def test_query_returns_best_first_with_provenance(tmp_path):
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks())
        hits = query_store(store, PAYMENT_QUESTION, k=2)

    assert [h.node.metadata["page"] for h in hits] == [1, 3]
    assert hits[0].score > hits[1].score
    top = hits[0].node
    assert top.get_content() == TEXTS[1]
    assert top.metadata["source"] == "a.pdf"
    assert top.metadata[CHUNK_ID_KEY] == "a.pdf#page=1#chunk=0"
    assert top.ref_doc_id == "a.pdf#page=1"


def test_index_survives_closing_and_reopening(tmp_path):
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks())

    with open_store(tmp_path) as store:  # fresh client, nothing in memory
        hits = query_store(store, PAYMENT_QUESTION, k=1)
    assert hits[0].node.metadata[CHUNK_ID_KEY] == "a.pdf#page=1#chunk=0"


def test_same_ranking_and_scores_as_numpy_top_k(tmp_path):
    chunks = make_chunks()
    expected = top_k(PAYMENT_QUESTION, chunks, k=3)
    with open_store(tmp_path) as store:
        add_chunks(store, chunks)
        hits = query_store(store, PAYMENT_QUESTION, k=3)

    assert [h.node.metadata[CHUNK_ID_KEY] for h in hits] == [e.node.id_ for e in expected]
    assert [h.score for h in hits] == pytest.approx([e.score for e in expected], abs=1e-5)


def test_query_empty_index_returns_empty_list(tmp_path):
    with open_store(tmp_path) as store:
        assert query_store(store, PAYMENT_QUESTION) == []


def test_k_larger_than_index_returns_all(tmp_path):
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks())
        assert len(query_store(store, PAYMENT_QUESTION, k=10)) == 3


def test_k_below_one_raises(tmp_path):
    with open_store(tmp_path) as store:
        with pytest.raises(ValueError, match="k must be"):
            query_store(store, PAYMENT_QUESTION, k=0)


# --- source_exists / delete_source ---

def b_pdf_chunk():
    chunks = chunk_documents([Document(id_="b.pdf#page=1", text="Dogs bark.", metadata={"source": "b.pdf", "page": 1})])
    chunks[0].embedding = [0.0, 0.0, 1.0]
    return chunks


def test_source_exists_on_empty_index_is_false(tmp_path):
    with open_store(tmp_path) as store:
        assert source_exists(store, "a.pdf") is False


def test_source_exists_only_for_indexed_files(tmp_path):
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks())
        assert source_exists(store, "a.pdf") is True
        assert source_exists(store, "b.pdf") is False


def test_delete_source_removes_only_that_file(tmp_path):
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks() + b_pdf_chunk())
        assert delete_source(store, "a.pdf") == 3
        assert source_exists(store, "a.pdf") is False
        assert source_exists(store, "b.pdf") is True
        assert count(store) == 1


def test_delete_missing_source_returns_zero(tmp_path):
    with open_store(tmp_path) as store:
        assert delete_source(store, "a.pdf") == 0  # no collection yet
        add_chunks(store, b_pdf_chunk())
        assert delete_source(store, "a.pdf") == 0
        assert count(store) == 1


def test_upsert_alone_leaves_stale_chunks_delete_first_does_not(tmp_path):
    """Why overwrite must delete: a shorter new version keeps old pages."""
    shorter = [c for c in make_chunks() if c.metadata["page"] == 1]
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks())
        add_chunks(store, shorter)
        assert count(store) == 3  # pages 2 and 3 are stale

        delete_source(store, "a.pdf")
        add_chunks(store, shorter)
        assert count(store) == 1


# --- list_sources ---

from mcp_rag.retrieval.vector_store import list_sources  # noqa: E402


def test_list_sources_counts_chunks_and_pages_per_file(tmp_path):
    other = Document(id_="b.pdf#page=7", text="Other file.", metadata={"source": "b.pdf", "page": 7})
    (b_chunk,) = chunk_documents([other])
    b_chunk.embedding = [0.0, 0.0, 1.0]
    with open_store(tmp_path) as store:
        add_chunks(store, make_chunks() + [b_chunk])
        listed = list_sources(store)

    assert listed == [
        {"source": "a.pdf", "chunks": 3, "pages": [1, 2, 3]},
        {"source": "b.pdf", "chunks": 1, "pages": [7]},
    ]


def test_list_sources_on_empty_store(tmp_path):
    with open_store(tmp_path) as store:
        assert list_sources(store) == []


def test_busy_index_waits_for_the_lock(tmp_path):
    import threading

    import mcp_rag.retrieval.vector_store as vs

    path = tmp_path / "index"
    first = vs.open_store(path)
    first.__enter__()
    threading.Timer(0.5, lambda: first.__exit__(None, None, None)).start()

    with vs.open_store(path):  # waits ~0.5 s instead of failing
        pass
