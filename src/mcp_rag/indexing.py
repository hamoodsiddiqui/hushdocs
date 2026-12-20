"""Index PDFs into the store: the shared logic behind the CLI and MCP (v0.4).

Returns an `IndexReport` instead of printing, so the CLI can print it and
the MCP server can return it as structured data.
"""

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode

from mcp_rag.embeddings.embedder import embed_chunks
from mcp_rag.ingestion.chunking import CHUNK_OVERLAP, CHUNK_SIZE, chunk_documents
from mcp_rag.ingestion.documents import pages_to_documents
from mcp_rag.ingestion.pdf_loader import PdfError, load_pdf
from mcp_rag.ingestion.figures import describe_figures
from mcp_rag.ingestion.ocr import apply_ocr, make_ocr, ocr_candidates, ocr_pages
from mcp_rag.ingestion.quality import check_pages, needs_ocr, repeated_lines
from mcp_rag.ingestion.tables import DEFAULT_LAYOUT
from mcp_rag.retrieval.sparse import make_sparse
from mcp_rag.vision import LocalVlm
from mcp_rag.retrieval.vector_store import (
    COLLECTION,
    INDEX_CONFIG,
    add_chunks,
    delete_source,
    index_sparse_kind,
    open_store,
    source_exists,
    source_hash,
)

# Search mode for NEW indexes ("bge-m3" / "bm25" = hybrid, None = dense).
# Chosen from the eval numbers in docs/eval-results.md.
DEFAULT_SPARSE: str | None = "bm25"

# OCR engine for pages with little text ("off" = never). Chosen from the
# scanned-copy measurements in docs/eval-results.md.
DEFAULT_OCR: str | None = "rapidocr"

# Vision model that describes charts and photos ("off" = don't). Off by
# default: it needs a GPU and ~10 s per figure. MCP_RAG_FIGURES turns it
# on for the MCP server, e.g. MCP_RAG_FIGURES=qwen3-vl-2b.
DEFAULT_FIGURES: str | None = os.environ.get("MCP_RAG_FIGURES") or None

# Logs say what happened (files, counts, timings), never document text.
log = logging.getLogger(__name__)


@dataclass
class IndexReport:
    """What happened, per file name. Empty lists mean "none"."""

    duplicates: list[str] = field(default_factory=list)  # same name twice in one call
    refused: list[str] = field(default_factory=list)  # already indexed, no overwrite
    indexed: list[str] = field(default_factory=list)  # files that produced chunks
    replaced: list[str] = field(default_factory=list)  # old version deleted
    kept_old: list[str] = field(default_factory=list)  # new version had no text
    no_text: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # file name -> why it was skipped
    unchanged: list[str] = field(default_factory=list)  # same content already indexed: nothing to do
    low_text: dict[str, list[int]] = field(default_factory=dict)  # file -> pages with little real text
    ocr: dict[str, list[int]] = field(default_factory=dict)  # file -> pages read with OCR
    figures: dict[str, int] = field(default_factory=dict)  # file -> figures described
    written: int = 0  # chunks written
    removed: int = 0  # old chunks deleted

    @property
    def ok(self) -> bool:
        return not self.duplicates and not self.refused and bool(self.indexed or self.unchanged)


def low_text_note(pages: list[int]) -> str:
    """'3 pages have little or no text (scanned?): 2, 5, 9.' (long lists shortened)"""
    shown = ", ".join(map(str, pages[:10])) + (", ..." if len(pages) > 10 else "")
    noun = "page has" if len(pages) == 1 else "pages have"
    return f"{len(pages)} {noun} little or no text (scanned or image-only?): {shown}."


def expand_pdfs(paths: list[str | Path]) -> list[Path]:
    """Files as given; a folder becomes the PDFs inside it (and in its
    subfolders), sorted. `mcp-rag index ~/papers/` indexes them all."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() == ".pdf")
        else:
            out.append(p)
    return out


def default_overlap(chunk_size: int) -> int:
    """20% of the chunk size (102 for the default 512; must stay < size)."""
    return chunk_size // 5


def index_pdfs(
    paths: list[str | Path],
    embed_model: BaseEmbedding,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextNode]:
    """Load, chunk and embed every PDF; return all chunks with vectors."""
    pages = [page for path in paths for page in load_pdf(path)]
    chunks = chunk_documents(pages_to_documents(pages), chunk_size, chunk_overlap)
    return embed_chunks(chunks, embed_model)


def duplicate_names(paths: list[str | Path]) -> list[str]:
    """File names given more than once in one command (e.g. a/x.pdf b/x.pdf).

    Chunk IDs use only the file name, so the second would silently
    overwrite the first.
    """
    names = [Path(p).name for p in paths]
    return sorted({n for n in names if names.count(n) > 1})


def file_hash(path: str | Path) -> str:
    """SHA-256 of the file's bytes: same hash = same content."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unchanged_files(store_path: str | Path, paths: list[str | Path]) -> list[str]:
    """Names in `paths` whose indexed version has exactly the same content."""
    if not Path(store_path).exists():
        return []
    with open_store(store_path) as store:
        return sorted(Path(p).name for p in paths if source_hash(store, Path(p).name) == file_hash(p))


def already_indexed(store_path: str | Path, paths: list[str | Path]) -> list[str]:
    """File names from `paths` that already have chunks in the index.

    A missing index folder means nothing is indexed; it is not created.
    """
    if not Path(store_path).exists():
        return []
    with open_store(store_path) as store:
        return sorted({Path(p).name for p in paths if source_exists(store, Path(p).name)})


def effective_sparse(store_path: str | Path, requested: str | None) -> str | None:
    """An existing index keeps its own mode; only a new one uses `requested`.

    A folder without a collection is a new index even if it has files in it:
    just opening an empty folder makes Qdrant write `.lock` and `meta.json`.
    """
    path = Path(store_path)
    if (path / INDEX_CONFIG).is_file():
        return index_sparse_kind(path)
    if (path / "collection" / COLLECTION).exists():
        return None  # index from before v0.6: dense only
    return requested


def index_files(
    paths: list[str | Path],
    store_path: str | Path,
    get_model: Callable[[], BaseEmbedding],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int | None = None,
    overwrite: bool = False,
    sparse: str | None = DEFAULT_SPARSE,
    ocr: str | None = DEFAULT_OCR,
    layout: str = DEFAULT_LAYOUT,
    figures: str | None = DEFAULT_FIGURES,
) -> IndexReport:
    """Embed `paths` and save them, following the same-name policy.

    - Missing files raise FileNotFoundError before the slow model load.
    - A file that isn't a readable PDF is skipped and listed in
      `report.failed` with the reason; the others are still indexed.
    - A file whose exact content (SHA-256) is already indexed is skipped
      as `unchanged`: no re-embedding, no overwrite question.
    - A name given twice, or already indexed without `overwrite`, stops
      everything (nothing is written).
    - With `overwrite`, a file's old chunks are deleted only after the new
      version was embedded, and only if the new version has text.
    `get_model` is called only when embedding is really needed.
    """
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

    report = IndexReport(duplicates=duplicate_names(paths))
    if report.duplicates:
        return report
    report.unchanged = unchanged_files(store_path, paths)
    if report.unchanged:  # identical content is already indexed: skip, no question asked
        log.info("unchanged, skipped: %s", ", ".join(report.unchanged))
        paths = [p for p in paths if Path(p).name not in report.unchanged]
        if not paths:
            return report
    clashes = already_indexed(store_path, paths)
    if clashes and not overwrite:
        report.refused = clashes
        return report

    overlap = default_overlap(chunk_size) if chunk_overlap is None else chunk_overlap
    pages = []
    engine = vlm = None
    for path in paths:
        try:
            loaded = load_pdf(path, layout)
        except PdfError as err:  # one bad file doesn't stop the others
            report.failed[Path(path).name] = str(err)
            log.warning("skipped %s: %s", Path(path).name, err)
            continue
        name = Path(path).name
        repeated = repeated_lines(loaded)
        loaded = check_pages(loaded)
        low = needs_ocr(loaded)
        candidates = ocr_candidates(path, low) if low and ocr not in (None, "off") else []
        if candidates:
            engine = engine or make_ocr(ocr)  # loaded once, only if a page needs it
            loaded = apply_ocr(loaded, ocr_pages(path, candidates, engine), engine.name, repeated)
            if read := [p["page"] for p in loaded if p.get("ocr")]:
                report.ocr[name] = read
            low = [n for n in low if n not in read]  # still empty after OCR (blank pages)
        if figures not in (None, "off"):
            vlm = vlm or LocalVlm(figures)  # loaded once, only when asked for
            loaded = describe_figures(path, loaded, vlm)  # full-page scans are excluded by size
            if described := sum(p.get("figures", 0) for p in loaded):
                report.figures[name] = described
        if low:
            report.low_text[name] = low
        log.info("loaded %s: %d pages, %d OCR, %d with little text", name, len(loaded), len(report.ocr.get(name, [])), len(low))
        pages += loaded

    chunks = chunk_documents(pages_to_documents(pages), chunk_size, overlap)
    encoder = None
    hashes = {Path(p).name: file_hash(p) for p in paths}
    for chunk in chunks:
        chunk.metadata["file_hash"] = hashes[chunk.metadata["source"]]
        for excluded in (chunk.excluded_embed_metadata_keys, chunk.excluded_llm_metadata_keys):
            if "file_hash" not in excluded:  # bookkeeping, not content
                excluded.append("file_hash")
    if chunks:
        start = time.perf_counter()
        model = get_model()
        embed_chunks(chunks, model)
        encoder = make_sparse(effective_sparse(store_path, sparse), model)
        log.info("embedded %d chunks in %.1f s", len(chunks), time.perf_counter() - start)
    with_text = {c.metadata["source"] for c in chunks}
    report.indexed = sorted(with_text)
    report.no_text = sorted({Path(p).name for p in paths} - with_text - set(report.failed))
    report.replaced = [name for name in clashes if name in with_text]
    report.kept_old = [name for name in clashes if name not in with_text]
    if not chunks:
        return report

    chosen_dense = sparse is None and not (Path(store_path) / "collection" / COLLECTION).exists()
    with open_store(store_path, sparse=encoder) as store:
        if chosen_dense:  # remember that it was asked for (see dense_only_warning)
            (Path(store_path) / INDEX_CONFIG).write_text(json.dumps({"sparse": None}), encoding="utf-8")
        report.removed = sum(delete_source(store, name) for name in report.replaced)
        report.written = add_chunks(store, chunks)
    log.info("wrote %d chunks, removed %d old ones", report.written, report.removed)
    return report
