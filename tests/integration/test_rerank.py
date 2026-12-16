"""The real cross-encoders put the answering passage first."""

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.retrieval.rerank import Reranker

PASSAGES = [
    "The office cafeteria serves lunch from noon.",
    "Invoices must be paid within 30 days of receipt.",
    "The router supports Wi-Fi 7.",
]


@pytest.mark.parametrize("name", ["minilm", "bge-v2-m3"])
def test_reranker_puts_answer_first(name):
    hits = [NodeWithScore(node=TextNode(text=t), score=0.5) for t in PASSAGES]
    out = Reranker(name).rerank("How long do I have to pay an invoice?", hits, k=2)

    assert len(out) == 2
    assert out[0].node.text == PASSAGES[1]
    assert out[0].score > out[1].score


def test_unknown_reranker_is_refused():
    with pytest.raises(ValueError, match="unknown reranker"):
        Reranker("gpt")


def test_empty_hits_need_no_model_call():
    assert Reranker("minilm").rerank("q", [], 3) == []
