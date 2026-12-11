"""The `index` / `search` CLI against a real on-disk Qdrant folder (tmp_path).

Most tests use a fake embedding model (fast); the last one uses real
bge-m3 to check that the right page comes back from disk.
"""

import os
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
from llama_index.core import MockEmbedding

from mcp_rag.retrieval.vector_store import open_store
from mcp_rag.search import main

FAKE = MockEmbedding(embed_dim=4)


def make_pdf(path, page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return str(path)


def stored_count(store_path):
    with open_store(store_path) as store:
        return store.client.count(store.collection_name).count


# --- run_index ---

def test_index_saves_chunks_and_reports_count(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "a.pdf", ["one", "two", "three"])
    store = tmp_path / "index"

    code = main(["index", pdf, "--store", str(store)], embed_model=FAKE)

    assert code == 0
    assert "Indexed 3 chunks from 1 file(s)" in capsys.readouterr().out
    assert stored_count(store) == 3


def test_indexing_same_pdf_twice_does_not_duplicate(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", ["one", "two"])
    store = str(tmp_path / "index")

    main(["index", pdf, "--store", store], embed_model=FAKE)
    main(["index", pdf, "--store", store], embed_model=FAKE)

    assert stored_count(store) == 2


def test_index_adds_to_existing_index(tmp_path):
    store = str(tmp_path / "index")

    main(["index", make_pdf(tmp_path / "a.pdf", ["one"]), "--store", store], embed_model=FAKE)
    main(["index", make_pdf(tmp_path / "b.pdf", ["two"]), "--store", store], embed_model=FAKE)

    assert stored_count(store) == 2


def test_index_small_chunk_size_uses_safe_overlap(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", ["one"])

    # overlap 200 would be > chunk size 64 and crash; default must adapt
    code = main(["index", pdf, "--chunk-size", "64", "--store", str(tmp_path / "i")], embed_model=FAKE)

    assert code == 0


def test_index_no_text_returns_error_and_writes_nothing(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "scan.pdf", [""])
    store = tmp_path / "index"

    code = main(["index", pdf, "--store", str(store)], embed_model=FAKE)

    assert code == 1
    assert "No extractable text" in capsys.readouterr().out
    assert not store.exists()


def test_index_missing_file_fails_before_loading_model(tmp_path):
    good = make_pdf(tmp_path / "a.pdf", ["one"])
    store = tmp_path / "i"

    # embed_model=None: would load bge-m3 if reached
    with pytest.raises(FileNotFoundError, match="nope.pdf"):
        main(["index", good, str(tmp_path / "nope.pdf"), "--store", str(store)])
    assert not store.exists()  # nothing half-indexed


# --- run_search ---

def test_search_prints_k_hits_from_disk(tmp_path, capsys):
    store = str(tmp_path / "index")
    main(["index", make_pdf(tmp_path / "a.pdf", ["one", "two", "three"]), "--store", store], embed_model=FAKE)
    capsys.readouterr()  # drop the index message

    code = main(["search", "question?", "-k", "2", "--store", store], embed_model=FAKE)

    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert len(lines) == 2
    assert lines[0].startswith("1. [")
    assert "a.pdf p." in lines[0]


def test_search_full_flag_prints_whole_chunk(tmp_path, capsys):
    pdf = tmp_path / "a.pdf"
    doc = pymupdf.open()
    # several short lines (one long line would run off the page): >120 chars
    doc.new_page().insert_text((72, 72), "\n".join(["word " * 8] * 5 + ["THE_END"]))
    doc.save(pdf)
    doc.close()
    store = str(tmp_path / "index")
    main(["index", str(pdf), "--store", store], embed_model=FAKE)

    main(["search", "q?", "--full", "--store", store], embed_model=FAKE)

    assert "THE_END" in capsys.readouterr().out


def test_search_empty_index_returns_error(tmp_path, capsys):
    store = tmp_path / "index"
    store.mkdir()  # folder exists but nothing was ever indexed

    code = main(["search", "q?", "--store", str(store)], embed_model=FAKE)

    assert code == 1
    assert "empty" in capsys.readouterr().out


# --- python -m mcp_rag ---

SRC = Path(__file__).parents[2] / "src"


def test_module_entry_point_shows_both_commands():
    # a child process doesn't get pytest's `pythonpath`, so pass src/ along
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run(
        [sys.executable, "-m", "mcp_rag", "--help"], capture_output=True, text=True, check=True, env=env
    )

    assert "index" in result.stdout
    assert "search" in result.stdout


# --- real bge-m3 ---

def test_index_then_search_finds_right_page(tmp_path, capsys):
    pdf = make_pdf(
        tmp_path / "handbook.pdf",
        [
            "Our cat sleeps on the sofa all afternoon.",
            "Invoices must be paid by bank transfer within 30 days.",
            "The office is closed on public holidays.",
        ],
    )
    store = str(tmp_path / "index")

    assert main(["index", pdf, "--store", store]) == 0
    capsys.readouterr()
    code = main(["search", "When do I have to pay?", "-k", "1", "--store", store])

    out = capsys.readouterr().out
    assert code == 0
    assert "handbook.pdf p.2" in out
