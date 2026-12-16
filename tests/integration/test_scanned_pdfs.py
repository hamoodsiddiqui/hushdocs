"""Scanned-looking PDFs: an image on every page plus a watermark line."""

from pathlib import Path

import pymupdf
import pytest
from llama_index.core import MockEmbedding

from mcp_rag.indexing import index_files
from mcp_rag.search import main

FAKE = MockEmbedding(embed_dim=8)
GUIDE = Path(__file__).resolve().parents[2] / "data/private/guide.pdf"


def scanned_pdf(path: Path, pages: int = 4, body_on: int | None = None) -> Path:
    """Every page: a gray 'scan' image and a watermark. One page may also have real text."""
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 50, 50), False)
    pix.clear_with(200)
    for i in range(pages):
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(72, 100, 500, 700), pixmap=pix)
        page.insert_text((72, 60), "Downloaded from shared-library.example")
        if body_on == i + 1:
            page.insert_textbox(pymupdf.Rect(72, 720, 540, 820), "Real paragraph about leave policy. " * 6)
    doc.save(path)
    return path


def test_watermark_only_pdf_indexes_nothing_and_names_the_pages(tmp_path):
    report = index_files([scanned_pdf(tmp_path / "scan.pdf")], tmp_path / "idx", lambda: FAKE, ocr="off")

    assert report.indexed == [] and report.no_text == ["scan.pdf"]
    assert report.low_text == {"scan.pdf": [1, 2, 3, 4]}


def test_real_page_is_indexed_and_others_reported(tmp_path, capsys):
    pdf = scanned_pdf(tmp_path / "mixed.pdf", body_on=2)

    code = main(["index", str(pdf), "--store", str(tmp_path / "idx"), "--ocr", "off"], embed_model=FAKE)
    out = capsys.readouterr().out

    assert code == 0
    assert "mixed.pdf: 3 pages have little or no text (scanned or image-only?): 1, 3, 4." in out
    assert "Indexed" in out


@pytest.mark.skipif(not GUIDE.is_file(), reason="private test document not present")
def test_real_image_only_guide_is_flagged_not_indexed(tmp_path):
    report = index_files([GUIDE], tmp_path / "idx", lambda: FAKE, ocr="off")

    assert report.indexed == []
    assert len(report.low_text[GUIDE.name]) == 63


# --- OCR -------------------------------------------------------------------

TEXT = "Travel claims use form EXP-7 and are paid within 14 days."


def text_scan(path: Path, pages: int = 3) -> Path:
    """Image-only pages whose picture shows TEXT, plus a text-layer watermark."""
    src = pymupdf.open()
    src.new_page().insert_textbox(pymupdf.Rect(72, 72, 540, 300), TEXT, fontsize=14)
    pix = src[0].get_pixmap(dpi=150)
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        page.insert_image(page.rect, pixmap=pix)
        page.insert_text((72, 820), "Downloaded from shared-library.example", fontsize=8)
    doc.save(path)
    return path


class FakeOcr:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def read(self, png):
        self.calls += 1
        return f"Downloaded from shared-library.example\n{TEXT}"


def test_ocr_text_is_indexed_with_marker_and_without_watermark(tmp_path, monkeypatch):
    fake = FakeOcr()
    monkeypatch.setattr("mcp_rag.indexing.make_ocr", lambda name: fake)
    chunks = []
    monkeypatch.setattr("mcp_rag.indexing.add_chunks", lambda store, c: chunks.extend(c))

    report = index_files([text_scan(tmp_path / "scan.pdf")], tmp_path / "idx", lambda: FAKE, ocr="fake")

    assert fake.calls == 3 and report.ocr == {"scan.pdf": [1, 2, 3]} and report.low_text == {}
    assert chunks[0].metadata["ocr"] == "fake"
    assert "Downloaded" not in chunks[0].text and "EXP-7" in chunks[0].text
    assert "ocr" in chunks[0].excluded_embed_metadata_keys


def test_pages_with_real_text_are_never_ocrd(tmp_path, monkeypatch):
    monkeypatch.setattr("mcp_rag.indexing.make_ocr", lambda name: pytest.fail("OCR loaded for a text PDF"))
    pdf = tmp_path / "text.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 540, 400), TEXT * 4)
    doc.save(pdf)

    report = index_files([pdf], tmp_path / "idx", lambda: FAKE, ocr="fake")

    assert report.indexed == ["text.pdf"] and report.ocr == {}


def test_rapidocr_reads_a_scanned_page(tmp_path):
    report = index_files([text_scan(tmp_path / "scan.pdf", pages=1)], tmp_path / "idx", lambda: FAKE, ocr="rapidocr")

    assert report.ocr == {"scan.pdf": [1]}
    from mcp_rag.retrieval.vector_store import open_store

    with open_store(tmp_path / "idx") as store:
        text = " ".join(p.payload.get("_node_content", "") for p in store.client.scroll(store.collection_name)[0])
    assert "EXP-7" in text and "14 days" in text


def test_cli_reports_ocr_pages(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("mcp_rag.indexing.make_ocr", lambda name: FakeOcr())

    main(["index", str(text_scan(tmp_path / "s.pdf", 2)), "--store", str(tmp_path / "i"), "--ocr", "rapidocr"], embed_model=FAKE)

    assert "s.pdf: read 2 scanned page(s) with OCR" in capsys.readouterr().out
