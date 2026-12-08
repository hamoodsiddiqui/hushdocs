"""End to end with the real bge-m3 model: question -> right chunk."""

import pytest
from llama_index.core.schema import TextNode

from mcp_rag.embeddings.embedder import embed_chunks, get_embed_model
from mcp_rag.retrieval.similarity import retrieve


@pytest.fixture(scope="module")
def model():
    return get_embed_model()


def test_question_finds_relevant_chunk(model):
    chunks = embed_chunks(
        [
            TextNode(text="Our cat sleeps on the sofa all afternoon."),
            TextNode(text="Invoices must be paid by bank transfer within 30 days."),
            TextNode(text="The office is closed on public holidays."),
        ],
        model,
    )

    result = retrieve("When do I have to pay?", chunks, model, k=3)

    assert "Invoices" in result[0].node.text
    assert result[0].score > result[-1].score
