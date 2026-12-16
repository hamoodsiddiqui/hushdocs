"""One search function for the CLI, the MCP server and the evaluation (v0.6).

    question -> embed (dense) + BM25 (sparse) -> fuse -> [rerank] -> top k
"""

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore
from llama_index.vector_stores.qdrant import QdrantVectorStore

from mcp_rag.retrieval.rerank import RERANK_CANDIDATES, Reranker
from mcp_rag.retrieval.vector_store import DEFAULT_ALPHA, query_store


def search_index(
    store: QdrantVectorStore,
    model: BaseEmbedding,
    question: str,
    k: int,
    reranker: Reranker | None = None,
    alpha: float = DEFAULT_ALPHA,
    candidates: int = RERANK_CANDIDATES,
) -> list[NodeWithScore]:
    """The k best chunks for `question`.

    Without a reranker: hybrid (or dense) retrieval of k chunks. With one:
    retrieve `candidates` chunks, let the cross-encoder order them, keep k.
    """
    n = max(k, candidates) if reranker else k
    hits = query_store(store, model.get_query_embedding(question), n, query_str=question, alpha=alpha)
    return reranker.rerank(question, hits, k) if reranker else hits
