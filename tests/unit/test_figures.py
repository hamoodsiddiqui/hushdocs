"""Figure boxes, descriptions appended to page text, chart pictures."""

import pymupdf
import pytest

from mcp_rag.evaluation.charts import bar_chart_png, parse_figure
from mcp_rag.ingestion.figures import describe_figures, figure_boxes


class FakeVlm:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def ask(self, png, prompt, max_new_tokens=256):
        self.calls += 1
        assert png.startswith(b"\x89PNG")
        return "Bar chart:   Q3 is highest (420)."


def pdf_with(tmp_path, rects):
    png = bar_chart_png("T", [("A", 1), ("B", 2)])
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Some page text.")
    for r in rects:
        page.insert_image(pymupdf.Rect(*r), stream=png, keep_proportion=False)
    path = tmp_path / "f.pdf"
    doc.save(path)
    return path


def test_small_and_full_page_images_are_not_figures(tmp_path):
    path = pdf_with(tmp_path, [(72, 100, 400, 300), (500, 20, 530, 50), (0, 0, 595, 842)])
    with pymupdf.open(path) as doc:
        boxes = figure_boxes(doc[0])
    assert len(boxes) == 1 and boxes[0].x0 == pytest.approx(72, abs=1)


def test_descriptions_are_appended_and_ocr_pages_skipped(tmp_path):
    path = pdf_with(tmp_path, [(72, 100, 400, 300)])
    vlm = FakeVlm()
    page = {"source": "f.pdf", "page": 1, "text": "Some page text."}

    out = describe_figures(path, [page], vlm)
    skipped = describe_figures(path, [page], vlm, skip={1})

    assert out[0]["text"] == "Some page text.\n\n[Figure on page 1: Bar chart: Q3 is highest (420).]"
    assert out[0]["figures"] == 1 and vlm.calls == 1
    assert skipped == [page]


def test_index_files_reports_figures(tmp_path, monkeypatch):
    from llama_index.core import MockEmbedding

    from mcp_rag.indexing import index_files

    monkeypatch.setattr("mcp_rag.indexing.LocalVlm", lambda name: FakeVlm())
    path = pdf_with(tmp_path, [(72, 100, 400, 300)])

    report = index_files(
        [path], tmp_path / "idx", lambda: MockEmbedding(embed_dim=8), ocr="off", figures="qwen3-vl-2b"
    )

    assert report.figures == {"f.pdf": 1} and report.indexed == ["f.pdf"]


def test_chart_page_is_described_even_when_ocr_read_it(tmp_path, monkeypatch):
    from llama_index.core import MockEmbedding

    from mcp_rag.indexing import index_files

    class FakeOcr:
        name = "fake-ocr"

        def read(self, png):
            return "T A B 1 2 chart labels read by OCR " * 5

    monkeypatch.setattr("mcp_rag.indexing.LocalVlm", lambda name: FakeVlm())
    monkeypatch.setattr("mcp_rag.indexing.make_ocr", lambda name: FakeOcr())
    path = pdf_with(tmp_path, [(72, 100, 400, 300)])

    report = index_files([path], tmp_path / "idx", lambda: MockEmbedding(embed_dim=8), figures="qwen3-vl-2b")

    assert report.ocr == {"f.pdf": [1]} and report.figures == {"f.pdf": 1}


def test_parse_figure_and_chart_png():
    assert parse_figure("Sales | Q1=3, Q2=4.5") == ("Sales", [("Q1", 3.0), ("Q2", 4.5)])
    with pytest.raises(ValueError):
        parse_figure("no data")
    assert bar_chart_png("t", [("a", 1)]).startswith(b"\x89PNG")


def test_corpus_figure_numbers_exist_only_as_pixels(tmp_path):
    from mcp_rag.evaluation.corpus import build_pdf

    src = tmp_path / "r.md"
    src.write_text("Intro text about tickets.\n\n<<<FIGURE: Tickets | Q1=310, Q2=275>>>\n")
    with pymupdf.open(build_pdf(src, tmp_path)) as doc:
        text = doc[0].get_text()
        assert "Intro text" in text and "310" not in text and "FIGURE" not in text
        assert len(doc[0].get_images()) == 1
