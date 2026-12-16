"""Broken, empty, locked and oversized PDFs fail clearly, one at a time."""

import logging

import pymupdf
import pytest
from llama_index.core import MockEmbedding

from mcp_rag.indexing import index_files
from mcp_rag.ingestion.pdf_loader import PdfError, load_pdf
from mcp_rag.search import main

FAKE = MockEmbedding(embed_dim=4)


def good_pdf(path, text="Invoices are due in 30 days.", pages=1):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    return path


@pytest.fixture
def bad(tmp_path):
    (tmp_path / "garbage.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "empty.pdf").write_bytes(b"")
    data = pymupdf.open(good_pdf(tmp_path / "whole.pdf")).tobytes()
    (tmp_path / "truncated.pdf").write_bytes(data[: len(data) // 2])
    locked = pymupdf.open()
    locked.new_page().insert_text((72, 72), "secret")
    locked.save(tmp_path / "locked.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    return tmp_path


@pytest.mark.parametrize(
    "name, message",
    [
        ("garbage.pdf", "not a readable PDF"),
        ("truncated.pdf", "not a readable PDF"),
        ("empty.pdf", "is empty"),
        ("locked.pdf", "password-protected"),
    ],
)
def test_bad_files_raise_pdf_error_with_reason(bad, name, message):
    with pytest.raises(PdfError, match=message):
        load_pdf(bad / name)


def test_page_and_size_limits(tmp_path, monkeypatch):
    pdf = good_pdf(tmp_path / "long.pdf", pages=3)

    monkeypatch.setenv("MCP_RAG_MAX_PAGES", "2")
    with pytest.raises(PdfError, match="3 pages, over the 2 page limit"):
        load_pdf(pdf)

    monkeypatch.delenv("MCP_RAG_MAX_PAGES")
    monkeypatch.setenv("MCP_RAG_MAX_PDF_MB", "0")
    with pytest.raises(PdfError, match="over the 0 MB limit"):
        load_pdf(pdf)


def test_bad_file_in_a_batch_is_skipped_others_indexed(bad):
    good = good_pdf(bad / "good.pdf")

    report = index_files([good, bad / "garbage.pdf", bad / "locked.pdf"], bad / "idx", lambda: FAKE)

    assert report.indexed == ["good.pdf"] and report.ok
    assert set(report.failed) == {"garbage.pdf", "locked.pdf"}
    assert report.no_text == []


def test_cli_prints_skipped_files(bad, capsys):
    good = good_pdf(bad / "good.pdf")

    code = main(["index", str(good), str(bad / "empty.pdf"), "--store", str(bad / "idx")], embed_model=FAKE)

    out = capsys.readouterr().out
    assert code == 0
    assert "Skipped empty.pdf: empty.pdf is empty (0 bytes)." in out and "Indexed 1 chunks from 1 file(s)" in out


def test_cli_only_bad_files_exits_1_without_ocr_hint(bad, capsys):
    code = main(["index", str(bad / "garbage.pdf"), "--store", str(bad / "idx")], embed_model=FAKE)

    out = capsys.readouterr().out
    assert code == 1 and "Skipped garbage.pdf" in out and "OCR" not in out


def test_logs_have_counts_but_never_document_text(tmp_path, caplog):
    pdf = good_pdf(tmp_path / "hr.pdf", text="Jane Doe earns 91,000 euros.")

    with caplog.at_level(logging.INFO, logger="mcp_rag"):
        index_files([pdf], tmp_path / "idx", lambda: FAKE)

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "loaded hr.pdf: 1 pages" in logged and "wrote 1 chunks" in logged
    assert "Jane" not in logged and "91,000" not in logged
