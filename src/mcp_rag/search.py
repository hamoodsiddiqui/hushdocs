"""v0.1 end to end: search PDFs for a question from the command line.

    python -m mcp_rag.search "When do I have to pay?" data/sample/invoice.pdf -k 3

Everything is in memory and rebuilt on each run (Qdrant persists it in v0.2).
"""

import argparse
from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.embeddings.embedder import embed_chunks, get_embed_model
from mcp_rag.ingestion.chunking import chunk_documents
from mcp_rag.ingestion.documents import pages_to_documents
from mcp_rag.ingestion.pdf_loader import load_pdf
from mcp_rag.retrieval.similarity import retrieve


def index_pdfs(paths: list[str | Path], embed_model: BaseEmbedding) -> list[TextNode]:
    """Load, chunk and embed every PDF; return all chunks with vectors."""
    pages = [page for path in paths for page in load_pdf(path)]
    chunks = chunk_documents(pages_to_documents(pages))
    return embed_chunks(chunks, embed_model)


def format_hit(rank: int, hit: NodeWithScore, preview_chars: int = 120) -> str:
    """One readable line: rank, score, source + page, start of the text."""
    meta = hit.node.metadata
    text = " ".join(hit.node.get_content().split())  # collapse PDF line breaks
    if len(text) > preview_chars:
        text = text[:preview_chars] + "..."
    return f"{rank}. [{hit.score:.3f}] {meta['source']} p.{meta['page']}: {text}"


def main(argv: list[str] | None = None, embed_model: BaseEmbedding | None = None) -> int:
    """CLI entry point. `embed_model` can be injected (tests use a fake)."""
    parser = argparse.ArgumentParser(description="Semantic search over PDFs.")
    parser.add_argument("question")
    parser.add_argument("pdfs", nargs="+", help="one or more PDF files")
    parser.add_argument("-k", type=int, default=3, help="number of results")
    args = parser.parse_args(argv)

    model = embed_model or get_embed_model()
    chunks = index_pdfs(args.pdfs, model)
    if not chunks:
        print("No extractable text found (scanned PDF? OCR comes in v0.7).")
        return 1

    for rank, hit in enumerate(retrieve(args.question, chunks, model, args.k), start=1):
        print(format_hit(rank, hit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
