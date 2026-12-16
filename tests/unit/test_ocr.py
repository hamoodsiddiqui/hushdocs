"""OCR helpers: engine choice, applying OCR text, scanned-copy scoring."""

import pymupdf
import pytest

from mcp_rag.evaluation.scanned import char_error_rate, normalize, scan_copy
from mcp_rag.ingestion.ocr import apply_ocr, make_ocr, render_page


def page(n, text, **extra):
    return {"source": "a.pdf", "page": n, "text": text, **extra}


def test_apply_ocr_replaces_low_text_and_marks_page():
    out = apply_ocr([page(1, ""), page(2, "kept text")], {1: "WATERMARK\nreal words"}, "rapidocr", {"WATERMARK"})

    assert out[0] == page(1, "real words", ocr="rapidocr")
    assert out[1] == page(2, "kept text")


def test_apply_ocr_keeps_text_when_ocr_finds_less():
    assert apply_ocr([page(1, "Chapter 3")], {1: ""}, "x") == [page(1, "Chapter 3")]


def test_make_ocr_off_and_unknown():
    assert make_ocr(None) is None and make_ocr("off") is None
    with pytest.raises(ValueError, match="unknown OCR engine"):
        make_ocr("tesseract")


def test_render_page_is_png():
    with pymupdf.open() as doc:
        doc.new_page()
        assert render_page(doc[0], dpi=50).startswith(b"\x89PNG")


def test_cer_ignores_layout_marks():
    assert normalize("| a |  b\n## c ---- d") == "a b c d"
    assert char_error_rate("hello world", "hello  world") == 0.0
    assert char_error_rate("abcd", "abxd") == 0.25
    assert char_error_rate("", "") == 0.0 and char_error_rate("", "x") == 1.0


def test_scan_copy_has_no_text_but_watermark(tmp_path):
    src = tmp_path / "a.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "secret words")
        doc.save(src)

    scan_copy(src, tmp_path / "s.pdf", dpi=50)

    with pymupdf.open(tmp_path / "s.pdf") as doc:
        text = doc[0].get_text()
    assert "secret" not in text and "Scanned copy" in text
