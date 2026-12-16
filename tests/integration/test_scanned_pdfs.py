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
    report = index_files([scanned_pdf(tmp_path / "scan.pdf")], tmp_path / "idx", lambda: FAKE)

    assert report.indexed == [] and report.no_text == ["scan.pdf"]
    assert report.low_text == {"scan.pdf": [1, 2, 3, 4]}


def test_real_page_is_indexed_and_others_reported(tmp_path, capsys):
    pdf = scanned_pdf(tmp_path / "mixed.pdf", body_on=2)

    code = main(["index", str(pdf), "--store", str(tmp_path / "idx")], embed_model=FAKE)
    out = capsys.readouterr().out

    assert code == 0
    assert "mixed.pdf: 3 pages have little or no text (scanned or image-only?): 1, 3, 4." in out
    assert "Indexed" in out


@pytest.mark.skipif(not GUIDE.is_file(), reason="private test document not present")
def test_real_image_only_guide_is_flagged_not_indexed(tmp_path):
    report = index_files([GUIDE], tmp_path / "idx", lambda: FAKE)

    assert report.indexed == []
    assert len(report.low_text[GUIDE.name]) == 63
