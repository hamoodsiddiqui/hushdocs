"""Wiring of the CLI, with a fake embedding model (no download, fast)."""

import pymupdf
import pytest
from llama_index.core import MockEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.search import default_overlap, format_hit, index_pdfs, main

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


def test_format_hit_none_prints_full_text():
    assert format_hit(1, hit("x" * 500), preview_chars=None).endswith("x" * 500)


# --- default_overlap ---

def test_default_overlap_is_200_for_big_chunks():
    assert default_overlap(1024) == 200


def test_default_overlap_is_20_percent_for_small_chunks():
    assert default_overlap(128) == 25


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


def test_index_pdfs_smaller_chunk_size_gives_more_chunks(tmp_path):
    pdf = tmp_path / "a.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for line in range(40):  # ~40 short lines of text on one page
        page.insert_text((72, 40 + line * 18), f"Sentence number {line} is here.")
    doc.save(pdf)
    doc.close()

    big = index_pdfs([pdf], FAKE, chunk_size=1024, chunk_overlap=200)
    small = index_pdfs([pdf], FAKE, chunk_size=64, chunk_overlap=10)

    assert len(big) == 1
    assert len(small) > 1


def test_main_full_flag_prints_whole_chunk(tmp_path, capsys):
    pdf = tmp_path / "a.pdf"
    doc = pymupdf.open()
    # several short lines (one long line would run off the page): >120 chars
    doc.new_page().insert_text((72, 72), "\n".join(["word " * 8] * 5 + ["THE_END"]))
    doc.save(pdf)
    doc.close()

    main(["q?", str(pdf), "--full"], embed_model=FAKE)

    assert "THE_END" in capsys.readouterr().out


def test_main_small_chunk_size_uses_safe_overlap(tmp_path, capsys):
    make_pdf(tmp_path / "a.pdf", ["one"])

    # overlap 200 would be > chunk size 64 and crash; default must adapt
    assert main(["q?", str(tmp_path / "a.pdf"), "--chunk-size", "64"], embed_model=FAKE) == 0


def test_main_no_text_returns_error_code(tmp_path, capsys):
    make_pdf(tmp_path / "scan.pdf", [""])

    code = main(["question?", str(tmp_path / "scan.pdf")], embed_model=FAKE)

    assert code == 1
    assert "No extractable text" in capsys.readouterr().out


def test_main_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["question?", str(tmp_path / "nope.pdf")], embed_model=FAKE)
