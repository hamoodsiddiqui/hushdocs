"""`ask` with a fake embedding model and a fake LLM."""

import pymupdf
from llama_index.core import MockEmbedding

from mcp_rag.search import build_parser, main, run_ask

FAKE = MockEmbedding(embed_dim=4)


class CannedLlm:
    name = "canned"

    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages, max_new_tokens=300):
        return self.reply


def test_ask_prints_answer_and_sources(tmp_path, capsys):
    pdf = tmp_path / "notes.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "The office opens at nine.")
    doc.save(pdf)
    store = tmp_path / "index"
    main(["index", str(pdf), "--store", str(store)], embed_model=FAKE)
    capsys.readouterr()

    args = build_parser().parse_args(["ask", "When does the office open?", "--store", str(store), "--show-passages"])
    code = run_ask(args, FAKE, llm=CannedLlm("At nine [1]."))

    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("At nine [1].")
    assert "[1] notes.pdf, page 1" in out and "The office opens at nine." in out


def test_ask_without_index_is_a_clear_error(tmp_path, capsys):
    args = build_parser().parse_args(["ask", "anything?", "--store", str(tmp_path / "none")])

    assert run_ask(args, FAKE, llm=CannedLlm("x")) == 1
    assert "No index" in capsys.readouterr().out
