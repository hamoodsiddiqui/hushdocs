"""Load a PDF and extract its text page by page."""

from pathlib import Path

import pymupdf


def load_pdf(path: str | Path) -> list[dict]:
    """Return one dict per page: {"source", "page", "text"}.

    `page` is 1-based (what a human sees in a PDF viewer).
    Pages with no extractable text (e.g. scanned images) get text == "".
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages = []
    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc):
            pages.append(
                {
                    "source": path.name,
                    "page": index + 1,
                    "text": page.get_text(),
                }
            )
    return pages


if __name__ == "__main__":
    # Quick inspection: python -m mcp_rag.ingestion.pdf_loader some.pdf
    import sys

    for p in load_pdf(sys.argv[1]):
        print(f"--- page {p['page']} ({len(p['text'])} chars) ---")
        print(p["text"][:200])
