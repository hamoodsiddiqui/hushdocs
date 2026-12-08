"""Store chunks in Qdrant so the index survives restarts (v0.2).

Qdrant point IDs must be an unsigned integer or a UUID, so our readable
chunk IDs ("a.pdf#page=3#chunk=0") can't be used directly.
"""

import uuid

from llama_index.core.schema import TextNode

# The readable ID is kept in metadata under this key.
CHUNK_ID_KEY = "chunk_id"


def point_id(chunk_id: str) -> str:
    """Deterministic UUID for a readable chunk ID.

    uuid5 hashes the string, so the same chunk always gets the same point
    ID: re-indexing a file overwrites its points instead of duplicating.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def to_qdrant_nodes(chunks: list[TextNode]) -> list[TextNode]:
    """Copies of `chunks` with UUID IDs, ready for Qdrant.

    - The readable ID moves to metadata["chunk_id"] so results can still
      show it. It is excluded from embedding and LLM text: it is
      bookkeeping, not content.
    - Text, embedding, source/page metadata and the link to the parent
      page (ref_doc_id) are unchanged.
    - The input chunks are not modified.
    """
    nodes = []
    for chunk in chunks:
        node = chunk.model_copy(deep=True)
        node.id_ = point_id(chunk.id_)
        node.metadata[CHUNK_ID_KEY] = chunk.id_
        for excluded in (node.excluded_embed_metadata_keys, node.excluded_llm_metadata_keys):
            if CHUNK_ID_KEY not in excluded:
                excluded.append(CHUNK_ID_KEY)
        nodes.append(node)
    return nodes
