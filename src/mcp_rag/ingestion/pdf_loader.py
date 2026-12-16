"""Load a PDF and extract its text page by page.

Problems with a file (not a PDF, damaged, empty, password-protected, too
big) raise `PdfError` with a message a user can act on, so indexing can
skip that one file and continue with the others.
"""

import os
import sys
from pathlib import Path

import pymupdf

from mcp_rag.ingestion.tables import DEFAULT_LAYOUT, page_text

# Limits against accidental (or hostile) huge files. Override with
# MCP_RAG_MAX_PDF_MB / MCP_RAG_MAX_PAGES.
DEFAULT_MAX_MB = 200
DEFAULT_MAX_PAGES = 2000


class PdfError(ValueError):
    """This file can't be indexed; the message says why."""


def limits() -> tuple[int, int]:
    """(max size in MB, max pages), from the environment or the defaults."""
    return (
        int(os.environ.get("MCP_RAG_MAX_PDF_MB", DEFAULT_MAX_MB)),
        int(os.environ.get("MCP_RAG_MAX_PAGES", DEFAULT_MAX_PAGES)),
    )


def load_pdf(path: str | Path, layout: str = DEFAULT_LAYOUT) -> list[dict]:
    """Return one dict per page: {"source", "page", "text"}.

    `page` is 1-based (what a human sees in a PDF viewer).
    `layout`: how text is read (see ingestion/tables.py); by default
    tables come out as Markdown tables and ligatures are expanded.
    Pages with no extractable text (e.g. scanned images) get text == "".
    Raises FileNotFoundError for a missing file and PdfError for a file
    that isn't a readable, unlocked PDF within the size limits.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    max_mb, max_pages = limits()
    size = path.stat().st_size
    if size == 0:
        raise PdfError(f"{path.name} is empty (0 bytes).")
    if size > max_mb * 1024 * 1024:
        raise PdfError(f"{path.name} is {size / 1024 / 1024:.0f} MB, over the {max_mb} MB limit (MCP_RAG_MAX_PDF_MB).")

    try:
        doc = pymupdf.open(path, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as err:
        raise PdfError(f"{path.name} is not a readable PDF (damaged or another file type).") from err

    with doc:
        if doc.needs_pass:
            raise PdfError(f"{path.name} is password-protected. Save an unlocked copy and index that.")
        if doc.page_count > max_pages:
            raise PdfError(f"{path.name} has {doc.page_count} pages, over the {max_pages} page limit (MCP_RAG_MAX_PAGES).")
        return [{"source": path.name, "page": index + 1, "text": page_text(page, layout)} for index, page in enumerate(doc)]


if __name__ == "__main__":
    # Quick inspection: python -m mcp_rag.ingestion.pdf_loader some.pdf
    for p in load_pdf(sys.argv[1]):
        print(f"--- page {p['page']} ({len(p['text'])} chars) ---")
        print(p["text"][:200])
