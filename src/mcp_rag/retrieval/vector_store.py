"""Store chunks in Qdrant so the index survives restarts (v0.2).

Qdrant point IDs must be an unsigned integer or a UUID, so our readable
chunk IDs ("a.pdf#page=3#chunk=0") can't be used directly.

Qdrant runs *embedded*: inside this Python process, saving to a folder.
No server, no Docker, no network port.
"""

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery, VectorStoreQueryMode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from mcp_rag.retrieval.sparse import SparseEncoder

# The readable ID is kept in metadata under this key.
CHUNK_ID_KEY = "chunk_id"

# Where the index lives on disk (gitignored) and the collection name.
DEFAULT_INDEX_PATH = Path("data/index/qdrant")
COLLECTION = "chunks"

# Per-index settings, saved in the index folder when the index is created:
# {"sparse": "bge-m3"} for hybrid search, {"sparse": null} for dense only.
# Indexes from before v0.6 have no file and are dense only
# (dense_only_warning).
INDEX_CONFIG = "mcp_rag_index.json"

# Hybrid search: how many candidates each side (dense, sparse) contributes
# before fusion, and the default weight of the dense side.
HYBRID_CANDIDATES = 20
DEFAULT_ALPHA = 0.5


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


def index_sparse_kind(path: str | Path) -> str | None:
    """The index's sparse encoder ("bge-m3", "bm25") or None for dense only."""
    file = Path(path) / INDEX_CONFIG
    if not file.is_file():
        return None
    return json.loads(file.read_text(encoding="utf-8")).get("sparse")


def dense_only_warning(path: str | Path) -> str | None:
    """A warning when the index has no keyword search and nobody chose that.

    Such an index still works but misses exact words (names, codes,
    abbreviations), which looks like bad search rather than a setting.
    `--sparse none` is a choice and is recorded, so it gives no warning.
    """
    path = Path(path)
    if (path / INDEX_CONFIG).is_file() or not (path / "collection" / COLLECTION).exists():
        return None
    return (
        f"The index at {path} has no keyword search, so exact words may be missed. "
        "To add it, delete that folder and run `mcp-rag index` on your PDFs again."
    )


def _needs_encoder(texts: list[str]):
    raise RuntimeError("this index uses hybrid search: open it with its sparse encoder")


LOCK_WAIT_SECONDS = 10.0


class IndexBusyError(RuntimeError):
    """Another process (e.g. `mcp-rag index` while the MCP server searches) has the index open."""


def connect(path: Path, wait: float = LOCK_WAIT_SECONDS) -> QdrantClient:
    """An embedded Qdrant client for `path`, waiting up to `wait` seconds
    if another process holds the folder lock (short searches finish fast)."""
    deadline = time.monotonic() + wait
    while True:
        try:
            return QdrantClient(path=str(path))
        except RuntimeError as err:
            if "already accessed" not in str(err):
                raise
            if time.monotonic() >= deadline:
                raise IndexBusyError(
                    f"The index at {path} is in use by another mcp-rag process (for example "
                    "`mcp-rag index` while the MCP server searches). Try again when it has finished."
                ) from None
            time.sleep(0.25)


@contextmanager
def open_store(
    path: str | Path = DEFAULT_INDEX_PATH,
    collection: str = COLLECTION,
    sparse: SparseEncoder | None = None,
) -> Iterator[QdrantVectorStore]:
    """Open the on-disk Qdrant index; always closed when the block ends.

        with open_store() as store:
            add_chunks(store, chunks)

    - `sparse`: the encoder for hybrid search. A *new* index created with
      an encoder becomes hybrid and records its kind in INDEX_CONFIG; an
      existing index keeps the mode it was created with (a different
      encoder raises ValueError). Listing, counting and deleting work
      without an encoder.
    - Embedded Qdrant locks the folder: a second open of the same path,
      while this one is open, waits up to LOCK_WAIT_SECONDS, then raises
      IndexBusyError. Closing in `finally` releases the lock even if the
      block fails.
    """
    path = Path(path)
    client = connect(path)
    try:
        kind = index_sparse_kind(path)
        if kind is None and sparse is not None and not client.collection_exists(collection):
            kind = sparse.name  # new index: hybrid from the start
            (path / INDEX_CONFIG).write_text(json.dumps({"sparse": kind}), encoding="utf-8")
        if sparse is not None and kind is not None and sparse.name != kind:
            raise ValueError(f"index at {path} uses {kind!r} sparse vectors, not {sparse.name!r}")

        options: dict = {}
        if kind is not None:
            needs_idf = sparse.needs_idf if sparse is not None else kind == "bm25"
            options = {
                "enable_hybrid": True,
                "sparse_doc_fn": sparse.encode_documents if sparse else _needs_encoder,
                "sparse_query_fn": sparse.encode_queries if sparse else _needs_encoder,
                "sparse_config": models.SparseVectorParams(modifier=models.Modifier.IDF if needs_idf else None),
            }
        # index_doc_id=False: the payload index it would build has no
        # effect in embedded mode (Qdrant warns about it).
        yield QdrantVectorStore(collection_name=collection, client=client, index_doc_id=False, **options)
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
    store: QdrantVectorStore,
    query_embedding: list[float],
    k: int = 3,
    query_str: str | None = None,
    alpha: float = DEFAULT_ALPHA,
) -> list[NodeWithScore]:
    """The `k` stored chunks most similar to the query, best first.

    - Dense index, or no `query_str`: cosine similarity of the vectors.
    - Hybrid index with `query_str`: the best HYBRID_CANDIDATES chunks by
      dense and by sparse score are fused (relative score fusion: each
      side scaled to 0..1, then alpha * dense + (1 - alpha) * sparse).
    Same output type as the v0.1 NumPy `top_k`, so callers don't change.
    An index with nothing added yet returns [] instead of an error.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if not store.client.collection_exists(store.collection_name):
        return []
    if store.enable_hybrid and query_str is not None:
        candidates = max(k, HYBRID_CANDIDATES)
        query = VectorStoreQuery(
            query_embedding=query_embedding,
            query_str=query_str,
            similarity_top_k=candidates,
            sparse_top_k=candidates,
            hybrid_top_k=k,
            alpha=alpha,
            mode=VectorStoreQueryMode.HYBRID,
        )
    else:
        query = VectorStoreQuery(query_embedding=query_embedding, similarity_top_k=k)
    result = store.query(query)
    if result.nodes is None:
        return []
    hits = [NodeWithScore(node=n, score=s) for n, s in zip(result.nodes, result.similarities)]
    return hits[:k]  # LlamaIndex's fusion can return more than hybrid_top_k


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
