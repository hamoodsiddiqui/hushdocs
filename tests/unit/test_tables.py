"""Table-aware page text: Markdown tables in place, ligatures expanded."""

import pymupdf
import pytest

from mcp_rag.evaluation.corpus import TABLE_CSS, has_table, markdown_to_html
from mcp_rag.ingestion.tables import page_text

PAGE = """# Price list
Prices per user.
| Plan | Price |
|---|---|
| Team | 19 EUR |
| Business | 29 EUR |
Discounts apply."""


@pytest.fixture
def table_page():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_htmlbox(pymupdf.Rect(50, 50, 550, 700), markdown_to_html(PAGE), css=TABLE_CSS)
    yield page
    doc.close()


def test_tables_layout_keeps_rows_together_in_reading_order(table_page):
    text = page_text(table_page, "tables")

    assert "| Team | 19 EUR |" in text and "| Business | 29 EUR |" in text
    assert text.index("Prices per user") < text.index("| Plan |") < text.index("Discounts apply")
    assert text.count("19 EUR") == 1  # table text not repeated as plain text


def test_plain_layout_splits_cells(table_page):
    assert "| Team |" not in page_text(table_page, "plain")


def test_page_without_table_is_plain_text():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Address: 12 Baker Street")
        assert page_text(page, "tables") == page_text(page, "plain")


def test_ligatures_are_expanded():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_htmlbox(pymupdf.Rect(50, 50, 550, 200), "<p>the final office</p>")  # set with fi/ffi ligatures
        assert "\ufb01" in page.get_text()  # the PDF really holds a ligature
        assert "final office" in page_text(page, "plain")


def test_unknown_layout_is_refused(table_page):
    with pytest.raises(ValueError, match="unknown layout"):
        page_text(table_page, "ocr")


def test_markdown_to_html_and_has_table():
    html = markdown_to_html(PAGE)
    assert "<h1>Price list</h1>" in html and "<td>19 EUR</td>" in html and "---" not in html
    assert has_table(PAGE) and not has_table("no table here")


def test_grid_check_skips_plain_pages(table_page):
    from mcp_rag.ingestion.tables import might_have_grid

    assert might_have_grid(table_page)
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_rect(page.rect, fill=(1, 1, 1))  # page background only
        page.insert_text((72, 72), "Just prose.")
        assert not might_have_grid(page)


def test_row_integrity_helpers():
    from mcp_rag.evaluation.layout import row_kept, source_rows

    assert source_rows(PAGE) == [["Plan", "Price"], ["Team", "19 EUR"], ["Business", "29 EUR"]]
    assert row_kept(["Team", "19 EUR"], "x\n| **Team** | 19 EUR |\ny")
    assert not row_kept(["Team", "19 EUR"], "Team\n19 EUR")
    assert not row_kept(["Team", "19 EUR"], "19 EUR Team")  # order matters


def test_row_integrity_on_real_corpus_pdf(tmp_path):
    from pathlib import Path

    from mcp_rag.evaluation.corpus import build_pdf
    from mcp_rag.evaluation.layout import row_integrity

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "p.md").write_text(PAGE)
    build_pdf(corpus / "p.md", tmp_path)

    assert row_integrity(corpus, tmp_path, "tables") == (3, 3)
    assert row_integrity(corpus, tmp_path, "plain")[0] < 3
