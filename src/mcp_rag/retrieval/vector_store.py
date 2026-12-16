"""Store chunks in Qdrant so the index survives restarts (v0.2).

Qdrant point IDs must be an unsigned integer or a UUID, so our readable
chunk IDs ("a.pdf#page=3#chunk=0") can't be used directly.

Qdrant runs *embedded*: inside this Python process, saving to a folder.
No server, no Docker, no network port.
"""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

# The readable ID is kept in metadata under this key.
CHUNK_ID_KEY = "chunk_id"

# Where the index lives on disk (gitignored) and the collection name.
DEFAULT_INDEX_PATH = Path("data/index/qdrant")
COLLECTION = "chunks"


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


@contextmanager
def open_store(
    path: str | Path = DEFAULT_INDEX_PATH, collection: str = COLLECTION
) -> Iterator[QdrantVectorStore]:
    """Open the on-disk Qdrant index; always closed when the block ends.

        with open_store() as store:
            add_chunks(store, chunks)

    Embedded Qdrant locks the folder: a second open of the same path, while
    this one is open, raises RuntimeError. Closing in `finally` releases
    the lock even if the block fails.
    """
    client = QdrantClient(path=str(path))
    try:
        # index_doc_id=False: the payload index it would build has no
        # effect in embedded mode (Qdrant warns about it).
        yield QdrantVectorStore(collection_name=collection, client=client, index_doc_id=False)
    finally:
        client.close()


def add_chunks(store: QdrantVectorStore, chunks: list[TextNode]) -> int:
    """Upsert embedded chunks; return how many were written.

    Point IDs are uuid5 of the chunk ID, so adding the same chunks again
    overwrites them instead of duplicating. The collection is created on
    the first add, sized from the first vector (cosine distance).
    """
    if any(c.embedding is None for c in chunks):
        raise ValueError("every chunk needs an embedding; run embed_chunks first")
    nodes = to_qdrant_nodes(chunks)
    if nodes:
        store.add(nodes)
    return len(nodes)


def _source_filter(source: str) -> models.Filter:
    """Match every point whose payload `source` equals the file name."""
    return models.Filter(
        must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
    )


def source_exists(store: QdrantVectorStore, source: str) -> bool:
    """True if any chunk of the file `source` (e.g. "a.pdf") is indexed.

    Used before indexing: a second file with the same name would clash
    with the first one's IDs, so the caller must rename or overwrite.
    """
    if not store.client.collection_exists(store.collection_name):
        return False
    hits = store.client.count(store.collection_name, count_filter=_source_filter(source), exact=True)
    return hits.count > 0


def delete_source(store: QdrantVectorStore, source: str) -> int:
    """Delete every chunk of the file `source`; return how many were removed.

    Needed for overwrite: upserting the new version alone would leave
    stale chunks behind when it has fewer chunks than the old one.
    """
    if not source_exists(store, source):
        return 0
    flt = _source_filter(source)
    removed = store.client.count(store.collection_name, count_filter=flt, exact=True).count
    store.client.delete(store.collection_name, points_selector=models.FilterSelector(filter=flt))
    return removed


def query_store(
    store: QdrantVectorStore, query_embedding: list[float], k: int = 3
) -> list[NodeWithScore]:
    """The `k` stored chunks most similar to `query_embedding`, best first.

    Same output type as the v0.1 NumPy `top_k`, so callers don't change.
    An index with nothing added yet returns [] instead of an error.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if not store.client.collection_exists(store.collection_name):
        return []
    result = store.query(VectorStoreQuery(query_embedding=query_embedding, similarity_top_k=k))
    return [NodeWithScore(node=n, score=s) for n, s in zip(result.nodes, result.similarities)]


def list_sources(store: QdrantVectorStore) -> list[dict]:
    """Every indexed file: {"source", "chunks", "pages"}, sorted by name.

    Reads only the payload (no vectors, no text), page by page with
    Qdrant's scroll, so it stays cheap on big indexes.
    """
    if not store.client.collection_exists(store.collection_name):
        return []
    stats: dict[str, dict] = {}
    offset = None
    while True:
        points, offset = store.client.scroll(
            store.collection_name, limit=256, offset=offset, with_payload=["source", "page"], with_vectors=False
        )
        for point in points:
            source = point.payload.get("source", "?")
            entry = stats.setdefault(source, {"source": source, "chunks": 0, "pages": set()})
            entry["chunks"] += 1
            if point.payload.get("page") is not None:
                entry["pages"].add(point.payload["page"])
        if offset is None:
            break
    return [{**e, "pages": sorted(e["pages"])} for _, e in sorted(stats.items())]


def source_hash(store: QdrantVectorStore, source: str) -> str | None:
    """The `file_hash` stored with the file's chunks, or None (not indexed,
    or indexed before hashes were stored)."""
    if not store.client.collection_exists(store.collection_name):
        return None
    points, _ = store.client.scroll(
        store.collection_name, scroll_filter=_source_filter(source), limit=1, with_payload=["file_hash"]
    )
    return points[0].payload.get("file_hash") if points else None
