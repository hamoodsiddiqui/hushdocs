"""search_index: retrieval, then the optional reranker."""

from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.retrieval import pipeline


class FakeModel:
    def get_query_embedding(self, q):
        return [1.0]


class Reverse:
    """A 'reranker' that reverses the order and records what it saw."""

    def rerank(self, question, hits, k):
        self.seen = (question, len(hits), k)
        return list(reversed(hits))[:k]


def hits(n):
    return [NodeWithScore(node=TextNode(text=str(i)), score=1 - i / 10) for i in range(n)]


def test_without_reranker_asks_store_for_k(monkeypatch):
    asked = {}

    def fake_query(store, emb, n, query_str=None, alpha=0.5):
        asked.update(n=n, query_str=query_str)
        return hits(n)

    monkeypatch.setattr(pipeline, "query_store", fake_query)
    out = pipeline.search_index("store", FakeModel(), "q?", 3)

    assert asked == {"n": 3, "query_str": "q?"} and len(out) == 3


def test_reranker_reads_candidates_and_keeps_k(monkeypatch):
    monkeypatch.setattr(pipeline, "query_store", lambda store, emb, n, query_str=None, alpha=0.5: hits(n))
    rr = Reverse()
    out = pipeline.search_index("store", FakeModel(), "q?", 3, reranker=rr, candidates=8)

    assert rr.seen == ("q?", 8, 3)
    assert [h.node.text for h in out] == ["7", "6", "5"]
