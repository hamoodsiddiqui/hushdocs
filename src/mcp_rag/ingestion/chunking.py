"""Split LlamaIndex Documents into chunks (nodes) for embedding."""

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, TextNode

# Starting values; to be tuned with measurements in v0.5.
CHUNK_SIZE = 1024  # tokens
CHUNK_OVERLAP = 200  # tokens shared between neighbouring chunks


def chunk_id(i: int, doc: BaseNode) -> str:
    """Deterministic chunk ID, e.g. "a.pdf#page=3#chunk=0"."""
    return f"{doc.id_}#chunk={i}"


def chunk_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextNode]:
    """Split Documents into sentence-aware chunks.

    Each chunk keeps its Document's metadata (source, page) and points
    back to it via `ref_doc_id`.
    """
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        id_func=chunk_id,
    )
    return splitter.get_nodes_from_documents(documents)
