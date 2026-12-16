"""Bar charts as pictures, for figure questions in the eval corpus (v0.7).

The chart is drawn with PyMuPDF on a scratch page and turned into a PNG,
so its title, labels and numbers exist only as pixels: text extraction
can't read them, only a vision model can. That makes the figure
questions a fair test of `--figures`.
"""

import pymupdf

COLORS = [(0.20, 0.40, 0.70), (0.85, 0.45, 0.15), (0.25, 0.60, 0.35), (0.60, 0.30, 0.60), (0.55, 0.55, 0.55)]


def parse_figure(spec: str) -> tuple[str, list[tuple[str, float]]]:
    """'Title | A=1, B=2.5' -> ('Title', [('A', 1.0), ('B', 2.5)])."""
    title, _, items = spec.partition("|")
    data = []
    for item in items.split(","):
        label, _, value = item.partition("=")
        if label.strip():
            data.append((label.strip(), float(value)))
    if not title.strip() or not data:
        raise ValueError(f"figure spec needs 'Title | label=value, ...': {spec!r}")
    return title.strip(), data


def bar_chart_png(title: str, data: list[tuple[str, float]], unit: str = "", dpi: int = 150) -> bytes:
    """A vertical bar chart with value labels, as PNG bytes."""
    w, h = 420, 260
    left, right, top, bottom = 40, 15, 40, 40
    peak = max(v for _, v in data) or 1
    with pymupdf.open() as doc:
        page = doc.new_page(width=w, height=h)
        page.draw_rect(page.rect, color=None, fill=(1, 1, 1))
        page.insert_text((left, 24), title, fontsize=13, fontname="hebo")
        page.draw_line((left, h - bottom), (w - right, h - bottom), color=(0, 0, 0), width=0.8)
        slot = (w - left - right) / len(data)
        for i, (label, value) in enumerate(data):
            bar_h = (h - top - bottom - 15) * value / peak
            x0 = left + i * slot + slot * 0.2
            x1 = x0 + slot * 0.6
            page.draw_rect(pymupdf.Rect(x0, h - bottom - bar_h, x1, h - bottom), color=None, fill=COLORS[i % len(COLORS)])
            shown = f"{value:g}{unit}"
            page.insert_text((x0 + (x1 - x0) / 2 - 3 * len(shown), h - bottom - bar_h - 4), shown, fontsize=10)
            page.insert_text((x0 + (x1 - x0) / 2 - 3 * len(label), h - bottom + 16), label, fontsize=10)
        return page.get_pixmap(dpi=dpi).tobytes("png")
