"""Build the evaluation PDFs from plain-text sources (v0.5).

The corpus lives in the repo as text (`eval/corpus/*.md`, pages split by
a line `<<<PAGE>>>`), and PDFs are generated from it. Text diffs well,
can be reviewed, and contains only invented data; the PDFs are
reproducible build output (gitignored).
"""

from pathlib import Path

import pymupdf

PAGE_BREAK = "<<<PAGE>>>"
PAGE_RECT = pymupdf.Rect(56, 56, 539, 786)  # A4 with ~2 cm margins


def split_pages(text: str) -> list[str]:
    """Page texts of a source file; markdown '#' heading marks removed."""
    pages = []
    for raw in text.split(PAGE_BREAK):
        lines = [line.lstrip("#").strip() if line.startswith("#") else line for line in raw.strip().splitlines()]
        pages.append("\n".join(lines).strip())
    return pages


def build_pdf(source: Path, out_dir: Path) -> Path:
    """Write `<out_dir>/<source stem>.pdf`, one PDF page per source page.

    Raises ValueError if a page's text doesn't fit (it would be cut off
    silently, and the evaluation would test missing text).
    """
    out = out_dir / f"{source.stem}.pdf"
    doc = pymupdf.open()
    for number, text in enumerate(split_pages(source.read_text(encoding="utf-8")), start=1):
        page = doc.new_page(width=595, height=842)
        left = page.insert_textbox(PAGE_RECT, text, fontsize=10.5, fontname="helv")
        if left < 0:
            raise ValueError(f"{source.name} page {number} is too long for one PDF page")
    doc.save(out)
    doc.close()
    return out


def build_corpus(corpus_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """Build every `*.md` in `corpus_dir` into `out_dir`; return the PDF paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path(corpus_dir).glob("*.md"))
    if not sources:
        raise FileNotFoundError(f"No *.md corpus files in {corpus_dir}")
    return [build_pdf(s, out_dir) for s in sources]
