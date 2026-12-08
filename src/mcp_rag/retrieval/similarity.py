"""Find the chunks most similar to a question (in-memory, brute force).

Deliberately hand-written with NumPy so cosine similarity and top-k are
visible. Qdrant replaces this in v0.2.
"""

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore, TextNode


def cosine_similarity(query: list[float], vectors: list[list[float]]) -> np.ndarray:
    """Cosine of the angle between `query` and each row of `vectors`.

    1 = same direction (same meaning), 0 = unrelated, -1 = opposite.
    Computed as dot product divided by both lengths, so it works even if
    the vectors aren't normalized.
    """
    q = np.asarray(query, dtype=float)
    m = np.asarray(vectors, dtype=float).reshape(-1, q.size)
    norms = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
    if np.any(norms == 0):
        raise ValueError("cannot compare a zero vector")
    return (m @ q) / norms


def top_k(query: list[float], chunks: list[TextNode], k: int = 3) -> list[NodeWithScore]:
    """Return the `k` chunks most similar to `query`, best first.

    Ties keep the original chunk order (stable sort), so results are
    deterministic.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if not chunks:
        return []
    if any(c.embedding is None for c in chunks):
        raise ValueError("every chunk needs an embedding; run embed_chunks first")

    scores = cosine_similarity(query, [c.embedding for c in chunks])
    best = np.argsort(-scores, kind="stable")[:k]
    return [NodeWithScore(node=chunks[i], score=float(scores[i])) for i in best]


def retrieve(
    question: str, chunks: list[TextNode], embed_model: BaseEmbedding, k: int = 3
) -> list[NodeWithScore]:
    """Embed the question with the same model as the chunks, then top-k."""
    return top_k(embed_model.get_query_embedding(question), chunks, k)
