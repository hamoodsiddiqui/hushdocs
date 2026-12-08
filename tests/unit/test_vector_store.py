import uuid

from llama_index.core import Document
from llama_index.core.schema import MetadataMode

from mcp_rag.ingestion.chunking import chunk_documents
from mcp_rag.retrieval.vector_store import CHUNK_ID_KEY, point_id, to_qdrant_nodes


def make_chunks():
    doc = Document(
        id_="a.pdf#page=3",
        text="Invoices must be paid within 30 days.",
        metadata={"source": "a.pdf", "page": 3},
    )
    chunks = chunk_documents([doc])
    for c in chunks:
        c.embedding = [0.1, 0.2, 0.3]
    return chunks


# --- point_id ---

def test_point_id_is_a_valid_uuid():
    assert uuid.UUID(point_id("a.pdf#page=3#chunk=0"))


def test_point_id_is_deterministic():
    assert point_id("a.pdf#page=3#chunk=0") == point_id("a.pdf#page=3#chunk=0")


def test_point_id_differs_per_chunk():
    assert point_id("a.pdf#page=3#chunk=0") != point_id("a.pdf#page=3#chunk=1")


# --- to_qdrant_nodes ---

def test_node_gets_uuid_id_and_keeps_readable_id_in_metadata():
    [node] = to_qdrant_nodes(make_chunks())

    assert node.id_ == point_id("a.pdf#page=3#chunk=0")
    assert node.metadata[CHUNK_ID_KEY] == "a.pdf#page=3#chunk=0"


def test_text_embedding_and_provenance_are_unchanged():
    [chunk] = make_chunks()
    [node] = to_qdrant_nodes([chunk])

    assert node.text == chunk.text
    assert node.embedding == chunk.embedding
    assert node.metadata["source"] == "a.pdf"
    assert node.metadata["page"] == 3
    assert node.ref_doc_id == "a.pdf#page=3"


def test_chunk_id_is_not_embedded_or_shown_to_llm():
    [node] = to_qdrant_nodes(make_chunks())

    assert "a.pdf#page=3#chunk=0" not in node.get_content(MetadataMode.EMBED)
    assert "a.pdf#page=3#chunk=0" not in node.get_content(MetadataMode.LLM)


def test_input_chunks_are_not_modified():
    chunks = make_chunks()
    to_qdrant_nodes(chunks)

    assert chunks[0].id_ == "a.pdf#page=3#chunk=0"
    assert CHUNK_ID_KEY not in chunks[0].metadata


def test_converting_twice_does_not_duplicate_exclusions():
    [node] = to_qdrant_nodes(to_qdrant_nodes(make_chunks()))

    assert node.excluded_embed_metadata_keys.count(CHUNK_ID_KEY) == 1


def test_empty_list():
    assert to_qdrant_nodes([]) == []
