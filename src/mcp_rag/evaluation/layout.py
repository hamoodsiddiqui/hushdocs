"""Do table rows survive text extraction? (v0.7)

Search recall can't tell extractors apart: the words of a table are on
the page either way. What changes is whether a row stays a row: with
"Team / 19 EUR / 500 GB" on one line, an LLM reading the passage can
tell what the Team plan costs; with cells scattered over lines it has
to guess. A row is **kept** if all its cells appear, in order, on one
line of the extracted text.
"""

import re
from pathlib import Path

import pymupdf

from mcp_rag.evaluation.corpus import PAGE_BREAK
from mcp_rag.ingestion.tables import page_text


def source_rows(page_md: str) -> list[list[str]]:
    """Table rows (cell lists) of one corpus page, separator rows left out."""
    rows = []
    for line in page_md.splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not set("".join(cells)) <= set("-: "):
                rows.append(cells)
    return rows


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[|*_#]", " ", text.lower()).split())


def row_kept(cells: list[str], text: str) -> bool:
    for line in text.splitlines():
        line, pos = _norm(line), 0
        for cell in map(_norm, cells):
            pos = line.find(cell, pos)
            if pos < 0:
                break
            pos += len(cell)
        else:
            return True
    return False


def row_integrity(corpus_dir: str | Path, pdf_dir: str | Path, layout: str) -> tuple[int, int]:
    """(rows kept, table rows) over all corpus pages that have tables."""
    kept = total = 0
    for source in sorted(Path(corpus_dir).glob("*.md")):
        pages = source.read_text(encoding="utf-8").split(PAGE_BREAK)
        with pymupdf.open(Path(pdf_dir) / f"{source.stem}.pdf") as doc:
            for number, page_md in enumerate(pages):
                rows = source_rows(page_md)
                if rows:
                    text = page_text(doc[number], layout)
                    kept += sum(row_kept(r, text) for r in rows)
                    total += len(rows)
    return kept, total
