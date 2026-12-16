"""Answers with citations, and the local-only HTTP backend."""

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.generation.answer import NO_ANSWER, answer_question, build_messages
from mcp_rag.generation.llm import HttpLlm, is_local_host


def hit(text, source="a.pdf", page=1):
    return NodeWithScore(node=TextNode(text=text, metadata={"source": source, "page": page}), score=1.0)


class Fake:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def chat(self, messages, max_new_tokens=512):
        self.seen = messages
        return self.reply(messages) if callable(self.reply) else self.reply


def test_prompt_numbers_passages_with_source_and_page():
    msgs = build_messages("When?", [hit("Due in 30 days.", "b.pdf", 4)])
    assert msgs[0]["role"] == "system" and "[1] (b.pdf, page 4)\nDue in 30 days." in msgs[1]["content"]
    assert msgs[1]["content"].endswith("Question: When?")


def test_citations_are_checked_against_passages():
    a = answer_question("q", [hit("x", "a.pdf", 2), hit("y", "c.pdf", 7)], Fake("Due in 30 days [2][5]."))
    assert a.text == "Due in 30 days [2]." and [(c.source, c.page) for c in a.citations] == [("c.pdf", 7)]


def test_no_passages_means_no_model_call():
    llm = Fake("should not be called")
    assert answer_question("q", [], llm).text == NO_ANSWER and llm.seen is None


def test_unknown_answer_is_detected():
    assert answer_question("q", [hit("x")], Fake(NO_ANSWER)).is_unknown


def test_http_backend_refuses_remote_hosts():
    assert is_local_host("localhost") and is_local_host("127.0.0.1") and is_local_host("192.168.1.20")
    assert not is_local_host("8.8.8.8")
    HttpLlm("http://localhost:11434", "llama3")  # fine
    with pytest.raises(ValueError, match="not this machine"):
        HttpLlm("http://8.8.8.8:8000", allow_remote=False)
    assert HttpLlm("http://8.8.8.8:8000", allow_remote=True).name == "http:default"
