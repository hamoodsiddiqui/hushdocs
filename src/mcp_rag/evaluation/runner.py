"""Run retrieval experiments: one temporary index per setting (v0.5).

    mcp-rag eval --chunk-sizes 128,256,512,1024

Each setting indexes the corpus into a fresh temporary Qdrant folder,
asks every question, and reports recall@1/3/5, MRR, index time and query
latency, so a choice like the chunk size is made from numbers.
"""

import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding

from mcp_rag.evaluation.retrieval import EvalResult, Question, evaluate
from mcp_rag.indexing import default_overlap, index_files
from mcp_rag.ingestion.tables import DEFAULT_LAYOUT
from mcp_rag.retrieval.pipeline import search_index
from mcp_rag.retrieval.rerank import Reranker
from mcp_rag.retrieval.sparse import make_sparse
from mcp_rag.retrieval.vector_store import DEFAULT_ALPHA, open_store


@dataclass
class Row:
    setting: str
    chunk_size: int
    chunk_overlap: int
    chunks: int
    recall_1: float
    recall_3: float
    recall_5: float
    mrr: float
    index_seconds: float
    query_ms_p50: float
    query_ms_p95: float
    misses: list[str]


def run_setting(
    pdfs: list[Path],
    questions: list[Question],
    model: BaseEmbedding,
    chunk_size: int,
    chunk_overlap: int | None = None,
    k: int = 5,
    sparse: str | None = None,
    alpha: float = DEFAULT_ALPHA,
    reranker: Reranker | None = None,
    ocr: str | None = "off",
    layout: str = DEFAULT_LAYOUT,
    figures: str | None = "off",
) -> tuple[Row, EvalResult]:
    overlap = default_overlap(chunk_size) if chunk_overlap is None else chunk_overlap
    with tempfile.TemporaryDirectory(prefix="mcp-rag-eval-") as tmp:
        store_path = Path(tmp) / "qdrant"
        start = time.perf_counter()
        report = index_files(pdfs, store_path, lambda: model, chunk_size, overlap, sparse=sparse, ocr=ocr, layout=layout, figures=figures)
        index_seconds = time.perf_counter() - start

        encoder = make_sparse(sparse, model)
        with open_store(store_path, sparse=encoder) as store:

            def search(question: str, n: int):
                return search_index(store, model, question, n, reranker=reranker, alpha=alpha)

            result = evaluate(questions, search, k)

    mode = "dense" if sparse is None else f"hybrid {sparse} a={alpha:g}"
    if reranker is not None:
        mode += f" + rerank {reranker.name}"
    if ocr not in (None, "off"):
        mode += f" + OCR {ocr}"
    if figures not in (None, "off"):
        mode += f" + figures {figures}"
    if layout != DEFAULT_LAYOUT:
        mode += f" + layout {layout}"
    row = Row(
        setting=f"{mode}, chunk {chunk_size}/{overlap}",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        chunks=report.written,
        recall_1=round(result.recall_at(1), 3),
        recall_3=round(result.recall_at(3), 3),
        recall_5=round(result.recall_at(5), 3),
        mrr=round(result.mrr, 3),
        index_seconds=round(index_seconds, 2),
        query_ms_p50=round(result.latency_ms(0.5), 1),
        query_ms_p95=round(result.latency_ms(0.95), 1),
        misses=result.misses,
    )
    return row, result


def markdown_table(rows: list[Row]) -> str:
    head = "| setting | chunks | recall@1 | recall@3 | recall@5 | MRR | index s | query ms p50 / p95 |"
    sep = "|---|---|---|---|---|---|---|---|"
    lines = [
        f"| {r.setting} | {r.chunks} | {r.recall_1:.3f} | {r.recall_3:.3f} | {r.recall_5:.3f} | "
        f"{r.mrr:.3f} | {r.index_seconds:.1f} | {r.query_ms_p50:.0f} / {r.query_ms_p95:.0f} |"
        for r in rows
    ]
    return "\n".join([head, sep, *lines])


def rows_as_dicts(rows: list[Row]) -> list[dict]:
    return [asdict(r) for r in rows]


def peak_memory() -> str:
    """Peak RAM of this process and peak GPU memory (if CUDA was used)."""
    import resource

    import torch

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB
    text = f"peak RAM {rss_mb:.0f} MB"
    if torch.cuda.is_available() and torch.cuda.max_memory_allocated() > 0:
        text += f", peak GPU {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB"
    return text
