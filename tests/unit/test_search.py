"""Wiring of the CLI, with a fake embedding model (no download, fast)."""

import pymupdf
import pytest
from llama_index.core import MockEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.search import format_hit, index_pdfs, main

FAKE = MockEmbedding(embed_dim=4)


def make_pdf(path, page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


# --- format_hit ---

def hit(text, score=0.5):
    node = TextNode(text=text, metadata={"source": "a.pdf", "page": 2})
    return NodeWithScore(node=node, score=score)


def test_format_hit_shows_rank_score_source_page():
    assert format_hit(1, hit("Pay in 30 days.", 0.6612)) == (
        "1. [0.661] a.pdf p.2: Pay in 30 days."
    )


def test_format_hit_collapses_line_breaks():
    assert "one two three" in format_hit(1, hit("one\ntwo\n\n  three"))


def test_format_hit_truncates_long_text():
    line = format_hit(1, hit("x" * 500), preview_chars=10)

    assert line.endswith("x" * 10 + "...")


# --- index_pdfs ---

def test_index_pdfs_combines_files_and_embeds(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Alpha page"])
    make_pdf(tmp_path / "b.pdf", ["Beta page one", "Beta page two"])

    chunks = index_pdfs([tmp_path / "a.pdf", tmp_path / "b.pdf"], FAKE)

    assert [(c.metadata["source"], c.metadata["page"]) for c in chunks] == [
        ("a.pdf", 1), ("b.pdf", 1), ("b.pdf", 2),
    ]
    assert all(len(c.embedding) == 4 for c in chunks)


def test_index_pdfs_skips_blank_pages(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["", "Only text"])

    chunks = index_pdfs([tmp_path / "a.pdf"], FAKE)

    assert [c.metadata["page"] for c in chunks] == [2]


# --- main ---

def test_main_prints_k_results(tmp_path, capsys):
    make_pdf(tmp_path / "a.pdf", ["one", "two", "three"])

    code = main(["question?", str(tmp_path / "a.pdf"), "-k", "2"], embed_model=FAKE)

    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert len(lines) == 2
    assert lines[0].startswith("1. [")


def test_main_no_text_returns_error_code(tmp_path, capsys):
    make_pdf(tmp_path / "scan.pdf", [""])

    code = main(["question?", str(tmp_path / "scan.pdf")], embed_model=FAKE)

    assert code == 1
    assert "No extractable text" in capsys.readouterr().out


def test_main_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["question?", str(tmp_path / "nope.pdf")], embed_model=FAKE)
