"""Evaluate OCR on scanned copies of the eval corpus (v0.7).

`scan_copy` turns each eval PDF into an image-only PDF (like a scanner
would), with a watermark line like the real 63-page guide. We know every
page's true text, so OCR can be scored exactly:
- character error rate (CER): edits needed to turn the OCR text into the
  true text, divided by the true text's length (0 = perfect);
- search recall on the scanned corpus, with the same questions.
"""

import re
import time
from pathlib import Path

import pymupdf
from rapidfuzz.distance import Levenshtein

from mcp_rag.ingestion.ocr import OcrEngine, render_page

WATERMARK = "Scanned copy - shared-library.example"


def scan_copy(src: str | Path, dst: str | Path, dpi: int = 150, watermark: str | None = WATERMARK) -> Path:
    """An image-only copy of `src`: each page rendered at `dpi` and pasted as a picture."""
    dst = Path(dst)
    with pymupdf.open(src) as doc, pymupdf.open() as out:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, pixmap=pix)
            if watermark:
                new.insert_text((36, page.rect.height - 20), watermark, fontsize=8)
        out.save(dst)
    return dst


def normalize(text: str) -> str:
    """Collapse whitespace, drop Markdown table/heading marks: compare words, not layout."""
    text = re.sub(r"[|#*]+", " ", text)
    text = re.sub(r"-{3,}", " ", text)
    return " ".join(text.split())


def char_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def ocr_quality(originals: list[Path], scans: list[Path], engine: OcrEngine) -> dict:
    """Mean CER and seconds per page of `engine` over all scanned pages."""
    errors, seconds = [], []
    for original, scan in zip(originals, scans):
        with pymupdf.open(original) as truth, pymupdf.open(scan) as doc:
            for true_page, page in zip(truth, doc):
                start = time.perf_counter()
                text = engine.read(render_page(page))
                seconds.append(time.perf_counter() - start)
                errors.append(char_error_rate(true_page.get_text(), text))
    return {
        "engine": engine.name,
        "pages": len(errors),
        "cer": sum(errors) / len(errors),
        "worst_cer": max(errors),
        "s_per_page": sum(seconds) / len(seconds),
    }
