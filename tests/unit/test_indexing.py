"""index_files report, with a fake embedding model."""

import pymupdf
import pytest
from llama_index.core import MockEmbedding

from mcp_rag.indexing import IndexReport, index_files

FAKE = MockEmbedding(embed_dim=4)


def make_pdf(path, texts):
    doc = pymupdf.open()
    for t in texts:
        page = doc.new_page()
        if t:
            page.insert_text((72, 72), t)
    doc.save(path)


def test_new_files_are_indexed(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Hello", "World"])

    report = index_files([tmp_path / "a.pdf"], tmp_path / "idx", lambda: FAKE)

    assert report.ok and report.indexed == ["a.pdf"] and report.written == 2


def test_clash_is_refused_without_loading_the_model(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Hello"])
    index_files([tmp_path / "a.pdf"], tmp_path / "idx", lambda: FAKE)

    def no_model():
        raise AssertionError("model must not load")

    report = index_files([tmp_path / "a.pdf"], tmp_path / "idx", no_model)

    assert report.refused == ["a.pdf"] and not report.ok and report.written == 0


def test_overwrite_reports_replaced_and_removed(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["One", "Two", "Three"])
    index_files([tmp_path / "a.pdf"], tmp_path / "idx", lambda: FAKE)
    make_pdf(tmp_path / "a.pdf", ["Only one now"])

    report = index_files([tmp_path / "a.pdf"], tmp_path / "idx", lambda: FAKE, overwrite=True)

    assert report.replaced == ["a.pdf"] and report.removed == 3 and report.written == 1


def test_blank_file_is_reported_not_indexed(tmp_path):
    make_pdf(tmp_path / "blank.pdf", [""])

    report = index_files([tmp_path / "blank.pdf"], tmp_path / "idx", lambda: FAKE)

    assert report.no_text == ["blank.pdf"] and not report.ok


def test_missing_file_raises_first(tmp_path):
    with pytest.raises(FileNotFoundError):
        index_files([tmp_path / "nope.pdf"], tmp_path / "idx", lambda: FAKE)


def test_empty_report_is_not_ok():
    assert not IndexReport().ok
