import numpy as np
import pytest
from llama_index.core import MockEmbedding
from llama_index.core.schema import TextNode

from mcp_rag.retrieval.similarity import cosine_similarity, retrieve, top_k


def chunk(text, embedding):
    return TextNode(text=text, embedding=embedding)


# --- cosine_similarity ---

def test_same_direction_is_one():
    assert cosine_similarity([1, 2], [[2, 4]])[0] == pytest.approx(1.0)


def test_perpendicular_is_zero():
    assert cosine_similarity([1, 0], [[0, 3]])[0] == pytest.approx(0.0)


def test_opposite_is_minus_one():
    assert cosine_similarity([1, 1], [[-1, -1]])[0] == pytest.approx(-1.0)


def test_ignores_vector_length():
    scores = cosine_similarity([1, 0], [[1, 1], [10, 10]])

    assert scores[0] == pytest.approx(scores[1])
    assert scores[0] == pytest.approx(1 / np.sqrt(2))


def test_zero_vector_raises():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [[1, 0]])


# --- top_k ---

CHUNKS = [
    chunk("east", [1, 0]),
    chunk("north", [0, 1]),
    chunk("north-east", [1, 1]),
    chunk("west", [-1, 0]),
]


def test_ranks_best_first():
    result = top_k([1, 0.1], CHUNKS, k=4)

    assert [r.node.text for r in result] == ["east", "north-east", "north", "west"]
    scores = [r.score for r in result]
    assert scores == sorted(scores, reverse=True)


def test_returns_only_k():
    assert len(top_k([1, 0], CHUNKS, k=2)) == 2


def test_k_larger_than_chunks_returns_all():
    assert len(top_k([1, 0], CHUNKS, k=10)) == 4


def test_returns_original_chunk_objects():
    assert top_k([1, 0], CHUNKS, k=1)[0].node is CHUNKS[0]


def test_ties_keep_original_order():
    tied = [chunk("a", [1, 0]), chunk("b", [2, 0]), chunk("c", [3, 0])]

    assert [r.node.text for r in top_k([1, 0], tied, k=3)] == ["a", "b", "c"]


def test_empty_chunks_gives_empty_list():
    assert top_k([1, 0], [], k=3) == []


def test_k_below_one_raises():
    with pytest.raises(ValueError):
        top_k([1, 0], CHUNKS, k=0)


def test_missing_embedding_raises():
    with pytest.raises(ValueError, match="embed_chunks"):
        top_k([1, 0], [TextNode(text="no vector")], k=1)


# --- retrieve ---

class FixedQueryEmbedding(MockEmbedding):
    """Fake model whose query vector we choose."""

    def _get_query_embedding(self, query):
        return [0.0, 1.0]


def test_retrieve_embeds_question_and_ranks():
    result = retrieve("which way is north?", CHUNKS, FixedQueryEmbedding(embed_dim=2), k=1)

    assert result[0].node.text == "north"
    assert result[0].score == pytest.approx(1.0)
