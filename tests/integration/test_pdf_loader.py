import pymupdf
import pytest

from mcp_rag.ingestion.pdf_loader import load_pdf


def make_pdf(path, page_texts):
    """Build a small real PDF with one page per string."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def test_load_pdf_returns_one_entry_per_page(tmp_path):
    pdf = tmp_path / "sample.pdf"
    make_pdf(pdf, ["Hello page one", "Second page here"])

    pages = load_pdf(pdf)

    assert len(pages) == 2
    assert [p["page"] for p in pages] == [1, 2]
    assert "Hello page one" in pages[0]["text"]
    assert "Second page here" in pages[1]["text"]
    assert all(p["source"] == "sample.pdf" for p in pages)


def test_load_pdf_blank_page_gives_empty_text(tmp_path):
    pdf = tmp_path / "blank.pdf"
    make_pdf(pdf, [""])

    pages = load_pdf(pdf)

    assert pages[0]["text"].strip() == ""


def test_load_pdf_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "nope.pdf")
