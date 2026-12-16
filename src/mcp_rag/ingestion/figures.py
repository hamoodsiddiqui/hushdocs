"""Describe charts, diagrams and photos with a local vision model (v0.7).

Text search can't see inside an image: a bar chart showing that Q4 sales
were highest is invisible to it. With `--figures`, each sizeable picture
on a page is cropped, shown to a local vision-language model (vision.py),
and its description is added to that page's text:

    [Figure on page 3: Bar chart "Northwind sales 2025" ... Q4 is highest (22).]

Then "what does the sales chart show?" finds page 3 like any other text.
The description goes through PII masking like all page text, and the
image itself never leaves the machine.

Skipped: small images (logos, icons) and page-sized images (a scanned
page is text, not a figure: OCR handles it). A chart on a page with
little text is still described, even if OCR also read its labels.
"""

import logging

import pymupdf

from mcp_rag.vision import LocalVlm

MIN_AREA_SHARE = 0.04  # of the page: smaller images are logos and icons
MIN_SIDE_PT = 72  # 1 inch
MAX_AREA_SHARE = 0.85  # bigger: a scanned page, OCR's job
MAX_FIGURES_PER_PAGE = 4
FIGURE_DPI = 150
FIGURE_PROMPT = (
    "Describe this figure from a document so it can be found by search. "
    "Say what kind of figure it is, its title, axis labels and legend, and the key values, "
    "comparisons and trends, with the numbers you can read. Be factual and brief (at most 120 words). "
    "Do not guess values you cannot read."
)

log = logging.getLogger(__name__)


def figure_boxes(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Where the page's sizeable images are drawn (largest first)."""
    area = page.rect.width * page.rect.height
    boxes = []
    for info in page.get_image_info():
        box = pymupdf.Rect(info["bbox"]) & page.rect
        share = box.width * box.height / area if area else 0
        if MIN_AREA_SHARE <= share <= MAX_AREA_SHARE and min(box.width, box.height) >= MIN_SIDE_PT:
            if not any(box.intersects(b) and (box & b).get_area() > 0.8 * box.get_area() for b in boxes):
                boxes.append(box)
    return sorted(boxes, key=lambda b: -b.get_area())[:MAX_FIGURES_PER_PAGE]


def describe_figures(path, pages: list[dict], vlm: LocalVlm, skip: set[int] = frozenset()) -> list[dict]:
    """Pages with figure descriptions appended to their text (`figures` = count)."""
    out = []
    with pymupdf.open(path) as doc:
        for page in pages:
            if page["page"] in skip:
                out.append(page)
                continue
            pdf_page = doc[page["page"] - 1]
            notes = []
            for box in sorted(figure_boxes(pdf_page), key=lambda b: (b.y0, b.x0)):
                png = pdf_page.get_pixmap(clip=box, dpi=FIGURE_DPI).tobytes("png")
                text = " ".join(vlm.ask(png, FIGURE_PROMPT, max_new_tokens=256).split())
                if text:
                    notes.append(f"[Figure on page {page['page']}: {text}]")
            if notes:
                page = {**page, "text": (page["text"].rstrip() + "\n\n" + "\n".join(notes)).strip(), "figures": len(notes)}
            out.append(page)
    described = sum(p.get("figures", 0) for p in out)
    if described:
        log.info("described %d figure(s) with %s", described, vlm.name)
    return out
