"""The evaluation corpus and question set are consistent, and the eval
command runs end to end (fake embedding model: fast)."""

import json
from pathlib import Path

import pytest
from llama_index.core import MockEmbedding

from mcp_rag.evaluation.corpus import PAGE_BREAK, build_corpus, build_pdf, split_pages
from mcp_rag.evaluation.retrieval import load_questions
from mcp_rag.ingestion.pdf_loader import load_pdf
from mcp_rag.search import main

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval" / "corpus"
QUESTIONS = ROOT / "eval" / "questions.jsonl"


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    return build_corpus(CORPUS, tmp_path_factory.mktemp("corpus"))


def test_every_answer_is_on_the_page_its_question_names(pdfs):
    pages = {(p["source"], p["page"]): " ".join(p["text"].lower().split()) for pdf in pdfs for p in load_pdf(pdf)}

    for q in load_questions(QUESTIONS):
        text = pages.get((q.source, q.page))
        assert text is not None, f"{q.id}: no page {q.page} in {q.source}"
        assert " ".join(q.answer.lower().split()) in text, f"{q.id}: answer not on {q.source} p.{q.page}"


def test_split_pages_removes_heading_marks():
    assert split_pages(f"# Title\nBody\n{PAGE_BREAK}\n## Part\nMore") == ["Title\nBody", "Part\nMore"]


def test_too_long_page_is_refused(tmp_path):
    src = tmp_path / "long.md"
    src.write_text("word " * 5000)

    with pytest.raises(ValueError, match="too long"):
        build_pdf(src, tmp_path)


def test_empty_corpus_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_corpus(tmp_path, tmp_path / "out")


def test_eval_command_prints_table_and_writes_json(tmp_path, capsys):
    out = tmp_path / "results.json"

    code = main(["eval", "--chunk-sizes", "128,512", "-k", "3", "--out", str(out)], embed_model=MockEmbedding(embed_dim=8))

    printed = capsys.readouterr().out
    assert code == 0
    assert "| hybrid bm25 a=0.5, chunk 128/25 |" in printed and "| hybrid bm25 a=0.5, chunk 512/102 |" in printed
    data = json.loads(out.read_text())
    assert len(data["rows"]) == 2 and set(data["ranks"]) == {r["setting"] for r in data["rows"]}
