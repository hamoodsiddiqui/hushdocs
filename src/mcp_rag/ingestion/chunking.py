"""Split LlamaIndex Documents into chunks (nodes) for embedding."""

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, TextNode

# Chosen in v0.6 from docs/eval-results.md: with hybrid search, 256, 512
# and 1024 tie on the eval set (recall@1 0.907) and 128 is worse; 512 put
# the right chunk first on a real document where 1024 did not, and sends half
# as much text per passage to the agent as 1024.
CHUNK_SIZE = 512  # tokens
CHUNK_OVERLAP = 102  # tokens shared between neighbouring chunks (20%)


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
