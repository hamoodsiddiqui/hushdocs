"""Retrieval metrics and the question file."""

import json

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.evaluation.retrieval import EvalResult, Question, evaluate, first_relevant_rank, is_relevant, load_questions

Q = Question("q1", "When are invoices due?", "a.pdf", 2, "within 30 days")


def hit(text, source="a.pdf"):
    return NodeWithScore(node=TextNode(text=text, metadata={"source": source, "page": 1}), score=0.5)


def test_relevant_needs_source_and_phrase_ignoring_case_and_spaces():
    assert is_relevant(hit("Invoices are paid WITHIN\n30   days."), Q)
    assert not is_relevant(hit("within 30 days", source="b.pdf"), Q)
    assert not is_relevant(hit("within 45 days"), Q)


def test_first_relevant_rank():
    hits = [hit("nothing"), hit("paid within 30 days"), hit("within 30 days again")]

    assert first_relevant_rank(hits, Q) == 2
    assert first_relevant_rank([hit("nothing")], Q) is None


def test_recall_and_mrr():
    result = EvalResult(k=5, ranks={"a": 1, "b": 2, "c": None, "d": 4})

    assert result.recall_at(1) == 0.25
    assert result.recall_at(3) == 0.5
    assert result.recall_at(5) == 0.75
    assert result.mrr == pytest.approx((1 + 0.5 + 0.25) / 4)
    assert result.misses == ["c"]


def test_empty_result_is_zero():
    assert EvalResult(k=5).recall_at(1) == 0.0 and EvalResult(k=5).mrr == 0.0


def test_latency_quantiles():
    result = EvalResult(k=1, seconds=[i / 1000 for i in range(1, 101)])

    assert result.latency_ms(0.5) == pytest.approx(50.5, abs=1)
    assert result.latency_ms(0.95) == pytest.approx(95, abs=1.5)
    assert EvalResult(k=1, seconds=[0.02]).latency_ms(0.5) == 20


def test_evaluate_calls_search_for_every_question():
    asked = []

    def search(question, k):
        asked.append((question, k))
        return [hit("due within 30 days")]

    result = evaluate([Q], search, k=3)

    assert asked == [("When are invoices due?", 3)] and result.ranks == {"q1": 1}
    assert len(result.seconds) == 1


def test_load_questions_and_duplicate_ids(tmp_path):
    line = json.dumps({"id": "x", "question": "?", "source": "a.pdf", "page": 1, "answer": "y"})
    f = tmp_path / "q.jsonl"
    f.write_text(line + "\n\n")
    assert load_questions(f)[0].id == "x"

    f.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="duplicate question id"):
        load_questions(f)


def test_peak_memory_reports_ram():
    from mcp_rag.evaluation.runner import peak_memory

    assert peak_memory().startswith("peak RAM ")
