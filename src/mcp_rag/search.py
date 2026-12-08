"""v0.1 end to end: search PDFs for a question from the command line.

    python -m mcp_rag.search "When do I have to pay?" data/sample/invoice.pdf -k 3

Everything is in memory and rebuilt on each run (Qdrant persists it in v0.2).
"""

import argparse
from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.embeddings.embedder import embed_chunks, get_embed_model
from mcp_rag.ingestion.chunking import CHUNK_OVERLAP, CHUNK_SIZE, chunk_documents
from mcp_rag.ingestion.documents import pages_to_documents
from mcp_rag.ingestion.pdf_loader import load_pdf
from mcp_rag.retrieval.similarity import retrieve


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


def default_overlap(chunk_size: int) -> int:
    """200 tokens, but never more than 20% of the chunk (must stay < size)."""
    return min(CHUNK_OVERLAP, chunk_size // 5)


def format_hit(rank: int, hit: NodeWithScore, preview_chars: int | None = 120) -> str:
    """One readable line: rank, score, source + page, text (cut unless None)."""
    meta = hit.node.metadata
    text = " ".join(hit.node.get_content().split())  # collapse PDF line breaks
    if preview_chars is not None and len(text) > preview_chars:
        text = text[:preview_chars] + "..."
    return f"{rank}. [{hit.score:.3f}] {meta['source']} p.{meta['page']}: {text}"


def main(argv: list[str] | None = None, embed_model: BaseEmbedding | None = None) -> int:
    """CLI entry point. `embed_model` can be injected (tests use a fake)."""
    parser = argparse.ArgumentParser(description="Semantic search over PDFs.")
    parser.add_argument("question")
    parser.add_argument("pdfs", nargs="+", help="one or more PDF files")
    parser.add_argument("-k", type=int, default=3, help="number of results")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="tokens per chunk")
    parser.add_argument("--chunk-overlap", type=int, help="default: min(200, 20%% of size)")
    parser.add_argument("--full", action="store_true", help="print whole chunks")
    args = parser.parse_args(argv)
    overlap = args.chunk_overlap
    if overlap is None:
        overlap = default_overlap(args.chunk_size)

    model = embed_model or get_embed_model()
    chunks = index_pdfs(args.pdfs, model, args.chunk_size, overlap)
    if not chunks:
        print("No extractable text found (scanned PDF? OCR comes in v0.7).")
        return 1

    preview = None if args.full else 120
    for rank, hit in enumerate(retrieve(args.question, chunks, model, args.k), start=1):
        print(format_hit(rank, hit, preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
