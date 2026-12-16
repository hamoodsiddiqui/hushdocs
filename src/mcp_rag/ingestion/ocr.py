"""Read the text of scanned pages (OCR), locally (v0.7).

Only pages that `quality.check_pages` flagged as low text are read: OCR
is slow, and on pages with a real text layer it would only add errors.

Engines (one interface: `read(png bytes) -> text`):
- "rapidocr": PP-OCR detection + recognition models on ONNX Runtime
  (CPU, ~15 MB of models). Line by line, no understanding of layout.
- "qwen3-vl-2b" / "qwen3-vl-4b": a local vision-language model asked to
  transcribe the page (GPU). Reads layout and reading order; slower.
Which one is the default is decided by the measurements in
docs/eval-results.md (character error rate and search recall on
scanned copies of the eval corpus).

Tesseract is not a candidate: it needs a system package (apt), which
this project avoids so `pip install` is the only setup step.
"""

import logging
from typing import Protocol

import pymupdf

from mcp_rag.ingestion.quality import content
from mcp_rag.vision import VLMS, LocalVlm

OCR_DPI = 200  # render resolution: enough for 9-10 pt text, still fast
OCR_PROMPT = (
    "Transcribe all text on this page exactly, in reading order. "
    "Keep line breaks between paragraphs. Write tables as Markdown tables. "
    "Output only the transcription."
)

log = logging.getLogger(__name__)


class OcrEngine(Protocol):
    name: str

    def read(self, image_png: bytes) -> str: ...


class RapidOcr:
    name = "rapidocr"

    def __init__(self):
        try:
            from rapidocr import RapidOCR
        except ImportError as err:
            raise ImportError("This OCR engine needs rapidocr: pip install rapidocr") from err
        self.engine = RapidOCR()

    def read(self, image_png: bytes) -> str:
        result = self.engine(image_png)
        return "\n".join(result.txts or ()) if result is not None else ""


class VlmOcr:
    def __init__(self, name: str):
        self.name = name
        self.vlm = LocalVlm(name)

    def read(self, image_png: bytes) -> str:
        return self.vlm.ask(image_png, OCR_PROMPT, max_new_tokens=2048)


OCR_ENGINES = ["rapidocr", *VLMS]


def make_ocr(name: str | None) -> OcrEngine | None:
    """The engine for an --ocr choice (None or "off" = no OCR)."""
    if name in (None, "off"):
        return None
    if name == "rapidocr":
        return RapidOcr()
    if name in VLMS:
        return VlmOcr(name)
    raise ValueError(f"unknown OCR engine {name!r} (choose {', '.join(OCR_ENGINES)} or off)")


def render_page(page: pymupdf.Page, dpi: int = OCR_DPI) -> bytes:
    """The page as a PNG image."""
    return page.get_pixmap(dpi=dpi).tobytes("png")


def has_visual_content(page: pymupdf.Page) -> bool:
    """Images or vector drawings: something OCR could read. A page with
    neither is truly blank (or holds only its small text layer)."""
    return bool(page.get_images(full=False)) or bool(page.get_drawings())


def ocr_candidates(path, page_numbers: list[int]) -> list[int]:
    """The low-text pages worth OCR: those with images or drawings."""
    with pymupdf.open(path) as doc:
        return [n for n in page_numbers if has_visual_content(doc[n - 1])]


def ocr_pages(path, page_numbers: list[int], engine: OcrEngine, dpi: int = OCR_DPI) -> dict[int, str]:
    """{page number: OCR text} for the given 1-based pages of the PDF."""
    texts = {}
    with pymupdf.open(path) as doc:
        for number in page_numbers:
            texts[number] = engine.read(render_page(doc[number - 1], dpi)).strip()
    log.info("OCR (%s) read %d page(s)", engine.name, len(texts))
    return texts


def apply_ocr(
    pages: list[dict], texts: dict[int, str], engine_name: str, repeated: set[str] = frozenset()
) -> list[dict]:
    """Pages with OCR text in place of the low text, marked with `ocr`.

    - `repeated` lines (the watermark the text layer already showed) are
      dropped from the OCR text too.
    - A page keeps its extracted text if OCR found less (e.g. a blank page).
    """
    out = []
    for page in pages:
        ocr_text = content(texts.get(page["page"], ""), set(repeated))
        if len(ocr_text.strip()) > len(page["text"].strip()):
            page = {**page, "text": ocr_text, "ocr": engine_name}
        out.append(page)
    return out
