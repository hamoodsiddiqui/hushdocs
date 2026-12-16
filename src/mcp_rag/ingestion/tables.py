"""Keep tables as tables when reading a page (v0.7).

Plain text extraction reads a table cell by cell, and rows fall apart:
"Team / 19 EUR / 500 GB" can end up on different lines than "Team", or
merged with the next row. A question like "what does the Team plan
cost?" then retrieves the right page but the answer is ambiguous.

`page_text` finds tables with PyMuPDF's table finder (ruling lines and
text alignment) and writes each one as a Markdown table, in place,
between the normal text blocks around it. Pages without tables come out
as before (`page.get_text()`, with ligatures expanded), so masking,
which relies on labels like "Address:", sees the same text.
"""

import pymupdf

# get_text flags: like the default, but ligatures expanded ("ﬁ" -> "fi"),
# so "ofﬁce" can be found by searching "office".
FLAGS = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES

# Extractors compared in docs/eval-results.md (v0.7 layout).
LAYOUTS = ["plain", "tables", "markdown"]
DEFAULT_LAYOUT = "tables"


def page_text(page: pymupdf.Page, layout: str = DEFAULT_LAYOUT) -> str:
    """The page's text; tables as Markdown if `layout` asks for it.

    - "plain": `page.get_text()` (v0.1 behaviour, ligatures expanded).
    - "tables": plain text, tables replaced by Markdown tables.
    - "markdown": the whole page as Markdown via pymupdf4llm (headings,
      bold, lists, tables); compared as a candidate.
    """
    if layout == "plain":
        return page.get_text(flags=FLAGS)
    if layout == "tables":
        return _with_tables(page)
    if layout == "markdown":
        import pymupdf4llm

        return pymupdf4llm.to_markdown(page.parent, pages=[page.number], show_progress=False)
    raise ValueError(f"unknown layout {layout!r} (choose {', '.join(LAYOUTS)})")


def might_have_grid(page: pymupdf.Page) -> bool:
    """At least 2 horizontal and 2 vertical ruling edges (lines, thin bars or
    box sides), not counting page-sized backgrounds. The table finder looks
    for exactly these, so without them it can't find a table."""
    horizontal = vertical = 0
    page_area = page.rect.get_area()
    for drawing in page.get_cdrawings():
        for item in drawing["items"]:
            if item[0] == "l":
                (x0, y0), (x1, y1) = item[1], item[2]
                horizontal += abs(y0 - y1) < 1
                vertical += abs(x0 - x1) < 1
            elif item[0] == "re":
                rect = pymupdf.Rect(item[1])
                if rect.get_area() > 0.8 * page_area:
                    continue  # background
                horizontal += 1 if rect.height < 2 else 2
                vertical += 1 if rect.width < 2 else 2
        if horizontal >= 2 and vertical >= 2:
            return True
    return False


def _with_tables(page: pymupdf.Page) -> str:
    if not might_have_grid(page):  # skip the ~90 ms table finder on ordinary pages
        return page.get_text(flags=FLAGS)
    tables = [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
    if not tables:
        return page.get_text(flags=FLAGS)
    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    pending = sorted(zip(boxes, tables), key=lambda bt: bt[0].y0)
    parts = []
    for block in page.get_text("blocks", flags=FLAGS):  # natural reading order
        rect, text, is_image = pymupdf.Rect(block[:4]), block[4], block[6]
        if is_image or any(rect.intersects(box) for box in boxes):
            continue  # table text comes from the Markdown table instead
        while pending and pending[0][0].y0 <= rect.y0:  # table starts above this block
            parts.append(_markdown(page, pending.pop(0)[1]))
        parts.append(text)
    parts += [_markdown(page, table) for _, table in pending]
    return "\n".join(part.rstrip("\n") + "\n" for part in parts)


def _cell_text(words: list, cell) -> str:
    """Words whose centre is inside the cell, in reading order, joined by spaces.

    Built from word boxes rather than table.extract(), which glues words
    together when a PDF positions each word without space characters.
    """
    if cell is None:  # merged cell
        return ""
    x0, y0, x1, y1 = cell
    inside = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
    return " ".join(w[4] for w in sorted(inside, key=lambda w: (round(w[3]), w[0])))


def _markdown(page: pymupdf.Page, table) -> str:
    """The table as Markdown, one line per row; `|` in cells escaped."""
    words = page.get_text("words", clip=table.bbox, flags=FLAGS)
    rows = [[_cell_text(words, cell).replace("|", "/") for cell in row.cells] for row in table.rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines) + "\n"
