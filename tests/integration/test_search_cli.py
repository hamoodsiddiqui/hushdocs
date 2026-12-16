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
from mcp_rag.search import already_indexed, main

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


def test_indexing_same_name_again_is_refused_and_changes_nothing(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "a.pdf", ["one", "two"])
    store = str(tmp_path / "index")
    main(["index", pdf, "--store", store], embed_model=FAKE)
    capsys.readouterr()
    make_pdf(tmp_path / "a.pdf", ["one, edited", "two"])  # same name, new content

    # embed_model=None: would load bge-m3 if reached, so refusal is before the model
    code = main(["index", pdf, "--store", store])

    out = capsys.readouterr().out
    assert code == 1
    assert "Already indexed: a.pdf" in out
    assert "--overwrite" in out
    assert stored_count(store) == 2


def test_overwrite_replaces_without_stale_chunks(tmp_path, capsys):
    store = str(tmp_path / "index")
    main(["index", make_pdf(tmp_path / "a.pdf", ["one", "two", "three"]), "--store", store], embed_model=FAKE)
    capsys.readouterr()

    shorter = make_pdf(tmp_path / "a.pdf", ["only one now"])  # same name, 1 page
    code = main(["index", shorter, "--overwrite", "--store", store], embed_model=FAKE)

    out = capsys.readouterr().out
    assert code == 0
    assert "Replaced a.pdf (removed 3 old chunks)" in out
    assert stored_count(store) == 1  # pages 2 and 3 are gone


def test_overwrite_leaves_other_files_alone(tmp_path):
    store = str(tmp_path / "index")
    main(["index", make_pdf(tmp_path / "a.pdf", ["one"]), "--store", store], embed_model=FAKE)
    main(["index", make_pdf(tmp_path / "b.pdf", ["two", "three"]), "--store", store], embed_model=FAKE)

    main(["index", make_pdf(tmp_path / "a.pdf", ["new"]), "--overwrite", "--store", store], embed_model=FAKE)

    assert stored_count(store) == 3


def test_overwrite_on_new_file_just_indexes(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "a.pdf", ["one"])
    code = main(["index", pdf, "--overwrite", "--store", str(tmp_path / "i")], embed_model=FAKE)

    out = capsys.readouterr().out
    assert code == 0
    assert "Replaced" not in out


def test_overwrite_with_no_text_keeps_old_version(tmp_path):
    store = str(tmp_path / "index")
    main(["index", make_pdf(tmp_path / "a.pdf", ["one", "two"]), "--store", store], embed_model=FAKE)

    blank = make_pdf(tmp_path / "a.pdf", [""])
    code = main(["index", blank, "--overwrite", "--store", store], embed_model=FAKE)

    assert code == 1
    assert stored_count(store) == 2  # nothing deleted when nothing could replace it


def test_overwrite_many_files_keeps_old_version_of_one_with_no_text(tmp_path, capsys):
    """Bug found in review: a blank new a.pdf used to wipe the old a.pdf
    whenever another file in the same command had text."""
    store = str(tmp_path / "index")
    main(["index", make_pdf(tmp_path / "a.pdf", ["one", "two"]), "--store", store], embed_model=FAKE)
    main(["index", make_pdf(tmp_path / "b.pdf", ["three"]), "--store", store], embed_model=FAKE)
    capsys.readouterr()

    blank_a = make_pdf(tmp_path / "a.pdf", [""])
    new_b = make_pdf(tmp_path / "b.pdf", ["four", "five"])
    code = main(["index", blank_a, new_b, "--overwrite", "--store", store], embed_model=FAKE)

    out = capsys.readouterr().out
    assert code == 0
    assert "No extractable text, skipped: a.pdf" in out
    assert "Kept the old indexed version of: a.pdf" in out
    assert "Replaced b.pdf (removed 1 old chunks)" in out
    assert "from 1 file(s)" in out
    assert stored_count(store) == 4  # a.pdf's 2 old + b.pdf's 2 new


def test_index_reports_skipped_blank_file_among_others(tmp_path, capsys):
    store = str(tmp_path / "index")
    blank = make_pdf(tmp_path / "scan.pdf", [""])
    good = make_pdf(tmp_path / "a.pdf", ["one"])

    code = main(["index", blank, good, "--store", store], embed_model=FAKE)

    out = capsys.readouterr().out
    assert code == 0
    assert "No extractable text, skipped: scan.pdf" in out
    assert "Indexed 1 chunks from 1 file(s)" in out


def test_same_name_twice_in_one_command_is_refused(tmp_path, capsys):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a = make_pdf(tmp_path / "x" / "report.pdf", ["one"])
    b = make_pdf(tmp_path / "y" / "report.pdf", ["two"])
    store = tmp_path / "index"

    code = main(["index", a, b, "--store", str(store)])  # no model: refused first

    assert code == 1
    assert "Same file name given twice: report.pdf" in capsys.readouterr().out
    assert not store.exists()


# --- already_indexed ---

def test_already_indexed_lists_only_names_in_the_index(tmp_path):
    store = tmp_path / "index"
    main(["index", make_pdf(tmp_path / "a.pdf", ["one"]), "--store", str(store)], embed_model=FAKE)

    assert already_indexed(store, [tmp_path / "a.pdf", tmp_path / "b.pdf"]) == ["a.pdf"]


def test_already_indexed_missing_store_is_empty_and_not_created(tmp_path):
    store = tmp_path / "index"
    assert already_indexed(store, ["a.pdf"]) == []
    assert not store.exists()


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


def test_reindexing_identical_file_is_skipped_as_unchanged(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "a.pdf", ["one", "two"])
    store = str(tmp_path / "index")
    main(["index", pdf, "--store", store], embed_model=FAKE)
    capsys.readouterr()

    code = main(["index", pdf, "--store", store])  # no model needed: nothing to embed

    out = capsys.readouterr().out
    assert code == 0
    assert "Unchanged, already indexed: a.pdf." in out and stored_count(store) == 2


def test_busy_index_is_a_clear_cli_error(tmp_path, capsys, monkeypatch):
    import mcp_rag.retrieval.vector_store as vs

    pdf = make_pdf(tmp_path / "a.pdf", ["one"])
    store = tmp_path / "index"
    main(["index", pdf, "--store", str(store)], embed_model=FAKE)
    monkeypatch.setattr(vs, "LOCK_WAIT_SECONDS", 0.3)

    with vs.open_store(store):
        code = main(["search", "one", "--store", str(store)], embed_model=FAKE)

    assert code == 1 and "in use by another mcp-rag process" in capsys.readouterr().err


def test_index_a_folder(tmp_path, capsys):
    folder = tmp_path / "papers"
    folder.mkdir()
    make_pdf(folder / "one.pdf", ["alpha"])
    make_pdf(folder / "two.pdf", ["beta"])
    store = tmp_path / "index"

    assert main(["index", str(folder), "--store", str(store)], embed_model=FAKE) == 0
    assert stored_count(store) == 2
    assert main(["index", str(tmp_path / "index"), "--store", str(tmp_path / "other")], embed_model=FAKE) == 1
    assert "No PDF files" in capsys.readouterr().out


def test_demo_script_is_valid_bash():
    script = Path(__file__).parents[2] / "scripts" / "demo.sh"

    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
