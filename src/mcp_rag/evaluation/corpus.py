"""Build the evaluation PDFs from plain-text sources (v0.5).

The corpus lives in the repo as text (`eval/corpus/*.md`, pages split by
a line `<<<PAGE>>>`), and PDFs are generated from it. Pages with a pipe
table (`| a | b |`) are drawn as HTML with ruled cells, and a line
`<<<FIGURE: Title | A=1, B=2>>>` becomes a bar chart picture (v0.7). Text diffs well,
can be reviewed, and contains only invented data; the PDFs are
reproducible build output (gitignored).
"""

import re
from pathlib import Path

import pymupdf

from mcp_rag.evaluation.charts import bar_chart_png, parse_figure

PAGE_BREAK = "<<<PAGE>>>"
PAGE_RECT = pymupdf.Rect(56, 56, 539, 786)  # A4 with ~2 cm margins


def split_pages(text: str) -> list[str]:
    """Page texts of a source file; markdown '#' heading marks removed."""
    pages = []
    for raw in text.split(PAGE_BREAK):
        lines = [line.lstrip("#").strip() if line.startswith("#") else line for line in raw.strip().splitlines()]
        pages.append("\n".join(lines).strip())
    return pages


TABLE_CSS = (
    "body {font-family: sans-serif; font-size: 10.5pt;} h1 {font-size: 15pt;} h2 {font-size: 12.5pt;} "
    "table {border-collapse: collapse; margin: 6pt 0;} "
    "td, th {border: 0.6pt solid #444; padding: 3pt 5pt; text-align: left;}"
)


def has_table(page_md: str) -> bool:
    return any(line.lstrip().startswith("|") for line in page_md.splitlines())


def markdown_to_html(page_md: str) -> str:
    """Tiny converter for corpus pages: '#' headings, paragraphs, pipe tables."""
    html, rows = [], []

    def flush_table():
        if rows:
            head, body = rows[0], [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
            html.append(
                "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
                + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
                + "</table>"
            )
            rows.clear()

    for line in page_md.strip().splitlines():
        line = line.strip()
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
            continue
        flush_table()
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 2)
            html.append(f"<h{level}>{line.lstrip('#').strip()}</h{level}>")
        elif line:
            html.append(f"<p>{line}</p>")
    flush_table()
    return "\n".join(html)


FIGURE = re.compile(r"^<<<FIGURE:\s*(.+?)>>>\s*$", re.MULTILINE)
TEXT_ABOVE_FIGURE = pymupdf.Rect(56, 56, 539, 470)
FIGURE_RECT = pymupdf.Rect(80, 490, 515, 760)


def build_pdf(source: Path, out_dir: Path) -> Path:
    """Write `<out_dir>/<source stem>.pdf`, one PDF page per source page.

    Raises ValueError if a page's text doesn't fit (it would be cut off
    silently, and the evaluation would test missing text).
    """
    out = out_dir / f"{source.stem}.pdf"
    doc = pymupdf.open()
    raw_pages = source.read_text(encoding="utf-8").split(PAGE_BREAK)
    for number, (raw, text) in enumerate(zip(raw_pages, split_pages(source.read_text(encoding="utf-8"))), start=1):
        page = doc.new_page(width=595, height=842)
        figure = FIGURE.search(raw)
        if figure:  # text on top, a chart picture below (its numbers exist only as pixels)
            title, data = parse_figure(figure.group(1))
            page.insert_image(FIGURE_RECT, stream=bar_chart_png(title, data), keep_proportion=True)
            fits = page.insert_textbox(TEXT_ABOVE_FIGURE, FIGURE.sub("", text).strip(), fontsize=10.5, fontname="helv") >= 0
        elif has_table(raw):  # ruled table, like a real price list or schedule
            _spare, scale = page.insert_htmlbox(PAGE_RECT, markdown_to_html(raw), css=TABLE_CSS, scale_low=1)
            fits = scale >= 1
        else:
            fits = page.insert_textbox(PAGE_RECT, text, fontsize=10.5, fontname="helv") >= 0
        if not fits:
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
