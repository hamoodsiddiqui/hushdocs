"""Check how much real text each page has (v0.7).

A scanned PDF often still has *some* text: a watermark or a download
stamp on every page. Counting characters alone says "this page has
text", and indexing would store the same watermark once per page while
the real content (in the images) is lost. So:

1. Lines that appear on at least half of the pages of a document with 3+
   pages are *repeated* (watermarks, running headers and footers).
2. A page's *content* is its text without those lines.
3. Pages with less than LOW_TEXT_CHARS of content are flagged: they are
   probably scanned or image-only and need OCR (`needs_ocr`).

Pages that only hold repeated lines are emptied, so the watermark isn't
indexed 63 times. Pages with real content keep their full text,
including headers: a header like "Northwind Handbook" helps search.
"""

from collections import Counter

LOW_TEXT_CHARS = 100  # less content than this: probably scanned
REPEAT_SHARE = 0.5  # a line on >= half the pages is repeated
MIN_PAGES_FOR_REPEATS = 3  # with 1-2 pages, "repeated" means nothing


def repeated_lines(pages: list[dict]) -> set[str]:
    """Lines (stripped) that appear on at least REPEAT_SHARE of the pages."""
    if len(pages) < MIN_PAGES_FOR_REPEATS:
        return set()
    counts = Counter(line for page in pages for line in _lines(page["text"]))
    needed = max(2, REPEAT_SHARE * len(pages))
    return {line for line, n in counts.items() if n >= needed}


def content(text: str, repeated: set[str]) -> str:
    """The page text without repeated lines."""
    return "\n".join(line for line in text.splitlines() if line.strip() and line.strip() not in repeated)


def check_pages(pages: list[dict]) -> list[dict]:
    """Pages with a `quality` field ("ok" or "low_text"), watermark-only pages emptied.

    Input and output are load_pdf() pages; the input is not changed.
    """
    repeated = repeated_lines(pages)
    checked = []
    for page in pages:
        own = content(page["text"], repeated)
        low = len(own.strip()) < LOW_TEXT_CHARS
        text = page["text"] if not low else own  # low: keep only what is real
        checked.append({**page, "text": text, "quality": "low_text" if low else "ok"})
    return checked


def needs_ocr(pages: list[dict]) -> list[int]:
    """Page numbers flagged as low text by check_pages."""
    return [p["page"] for p in pages if p.get("quality") == "low_text"]


def _lines(text: str) -> set[str]:
    return {line.strip() for line in text.splitlines() if line.strip()}
