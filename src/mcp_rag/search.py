"""Index PDFs once, then search them many times (v0.2).

    python -m mcp_rag index data/sample/*.pdf        # slow: embed + save to disk
    python -m mcp_rag search "When do I have to pay?" -k 3   # fast: from disk

Indexing loads, chunks and embeds every PDF and saves the vectors in the
on-disk Qdrant store. Searching embeds only the question and asks the
store, so PDFs are not re-read on every question.
"""

import argparse
from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.embeddings.embedder import embed_chunks, get_embed_model
from mcp_rag.ingestion.chunking import CHUNK_OVERLAP, CHUNK_SIZE, chunk_documents
from mcp_rag.ingestion.documents import pages_to_documents
from mcp_rag.ingestion.pdf_loader import load_pdf
from mcp_rag.privacy.review import review
from mcp_rag.privacy.rules import load_rules
from mcp_rag.privacy.session import MaskSession, mapping_table
from mcp_rag.retrieval.vector_store import (
    DEFAULT_INDEX_PATH,
    add_chunks,
    delete_source,
    open_store,
    query_store,
    source_exists,
)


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


def already_indexed(store_path: str | Path, paths: list[str | Path]) -> list[str]:
    """File names from `paths` that already have chunks in the index.

    A missing index folder means nothing is indexed; it is not created.
    """
    if not Path(store_path).exists():
        return []
    with open_store(store_path) as store:
        return sorted({Path(p).name for p in paths if source_exists(store, Path(p).name)})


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


def build_parser() -> argparse.ArgumentParser:
    """Subcommands: `index` (PDFs -> store), `search` (question -> hits) and
    `mask` (preview what masking would send out)."""
    parser = argparse.ArgumentParser(prog="mcp_rag", description="Private semantic search over PDFs.")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="embed PDFs and save them to the index (slow, once)")
    index.add_argument("pdfs", nargs="+", help="one or more PDF files")
    index.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="tokens per chunk")
    index.add_argument("--chunk-overlap", type=int, help="default: min(200, 20%% of size)")
    index.add_argument(
        "--overwrite", action="store_true", help="replace files whose name is already indexed"
    )

    search = sub.add_parser("search", help="search the saved index (fast)")
    search.add_argument("question")
    search.add_argument("-k", type=int, default=3, help="number of results")
    search.add_argument("--full", action="store_true", help="print whole chunks")
    search.add_argument(
        "--masked", action="store_true", help="mask the question and hits, as an LLM would receive them"
    )
    search.add_argument(
        "--show-hidden", action="store_true", help="with --masked: also list what was hidden (local only)"
    )
    add_mask_options(search)

    for p in (index, search):
        p.add_argument("--store", type=Path, default=DEFAULT_INDEX_PATH, help="index folder")

    preview = sub.add_parser("mask", help="preview what masking would send out (nothing is sent)")
    source = preview.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="text to mask")
    source.add_argument("--pdf", type=Path, help="mask the text of this PDF instead")
    preview.add_argument("--page", type=int, help="only this page of --pdf (1-based)")
    add_mask_options(preview)
    return parser


def add_mask_options(p: argparse.ArgumentParser) -> None:
    """--config, --mask and --keep, shared by every command that masks."""
    p.add_argument("--config", type=Path, help="masking rules file (default: ~/.config/mcp-rag/mask.toml)")
    p.add_argument("--mask", action="append", default=[], metavar="TERM", help="also mask TERM (repeatable)")
    p.add_argument("--keep", action="append", default=[], metavar="TERM", help="never mask TERM (repeatable)")
    p.add_argument("--review", action="store_true", help="in a terminal: pick values to unmask or add terms first")


def mask_session(args: argparse.Namespace) -> MaskSession:
    """A session with the rules file plus this command's --mask/--keep."""
    return MaskSession(load_rules(args.config).with_extras(mask=args.mask, keep=args.keep))


def reviewed(args: argparse.Namespace, session: MaskSession, result, redo):
    """Let the user unmask values or add terms, then mask again from scratch.

    `redo(session)` re-runs all masking with a fresh session built from
    the updated --keep/--mask lists. Asks until the user presses Enter.
    Returns the final (session, result).
    """
    while True:
        keep, add = review(session.mapping)
        if not keep and not add:
            return session, result
        args.keep = args.keep + keep
        args.mask = args.mask + add
        session = mask_session(args)
        result = redo(session)


def run_mask(args: argparse.Namespace) -> int:
    """Print the masked text and, separately, what was hidden (local only)."""
    if args.pdf is None:
        texts = [("", args.text)]
    else:
        pages = load_pdf(args.pdf)
        if args.page is not None:
            pages = [p for p in pages if p["page"] == args.page]
            if not pages:
                print(f"{args.pdf.name} has no page {args.page}.")
                return 1
        texts = [(f"--- {p['source']} p.{p['page']} ---\n", p["text"]) for p in pages]

    def mask_all(session: MaskSession) -> str:
        return "\n".join(header + session.mask(text) for header, text in texts)

    session = mask_session(args)
    masked = mask_all(session)
    if args.review:
        session, masked = reviewed(args, session, masked, mask_all)
    print("=== What would be sent ===")
    print(masked)
    print("\n=== What was hidden (stays on this machine) ===")
    print(mapping_table(session.mapping))
    return 0


def run_index(args: argparse.Namespace, embed_model: BaseEmbedding | None = None) -> int:
    """Embed the PDFs and save them to the store.

    Same-name policy: a file name already in the index is refused unless
    --overwrite is given; then its old chunks are deleted before the new
    ones are added (no stale chunks). Exit code 1 on refusal or no text.
    """
    # Before the slow model load, so mistakes are reported instantly.
    for pdf in args.pdfs:
        if not Path(pdf).is_file():
            raise FileNotFoundError(f"PDF not found: {pdf}")

    dupes = duplicate_names(args.pdfs)
    if dupes:
        print(f"Same file name given twice: {', '.join(dupes)}. Rename one and run again.")
        return 1

    clashes = already_indexed(args.store, args.pdfs)
    if clashes and not args.overwrite:
        print(
            f"Already indexed: {', '.join(clashes)}. "
            "Rename the file, or run again with --overwrite to replace it."
        )
        return 1

    overlap = args.chunk_overlap
    if overlap is None:
        overlap = default_overlap(args.chunk_size)

    model = embed_model or get_embed_model()
    chunks = index_pdfs(args.pdfs, model, args.chunk_size, overlap)
    if not chunks:
        print("No extractable text found (scanned PDF? OCR comes in v0.7).")
        return 1

    # Only files that produced chunks may replace their old version: a
    # file with no text now must not wipe what was indexed before.
    with_text = {c.metadata["source"] for c in chunks}
    replaced = [name for name in clashes if name in with_text]
    no_text = sorted({Path(p).name for p in args.pdfs} - with_text)
    if no_text:
        print(f"No extractable text, skipped: {', '.join(no_text)}.")
    kept = [name for name in clashes if name not in with_text]
    if kept:
        print(f"Kept the old indexed version of: {', '.join(kept)}.")

    # Delete only now, after embedding worked: a failure above keeps the old version.
    with open_store(args.store) as store:
        removed = sum(delete_source(store, name) for name in replaced)
        written = add_chunks(store, chunks)
    if replaced:
        print(f"Replaced {', '.join(replaced)} (removed {removed} old chunks).")
    print(f"Indexed {written} chunks from {len(with_text)} file(s) into {args.store}")
    return 0


def run_search(args: argparse.Namespace, embed_model: BaseEmbedding | None = None) -> int:
    """Embed the question and print the top-k hits. Exit code 1 if no index."""
    # Checked before opening: opening would create an empty folder, and
    # before loading the model, so the mistake is reported instantly.
    if not Path(args.store).exists():
        print(f"No index at {args.store}. Run `index` on some PDFs first.")
        return 1

    model = embed_model or get_embed_model()
    with open_store(args.store) as store:
        hits = query_store(store, model.get_query_embedding(args.question), args.k)
    if not hits:
        print(f"The index at {args.store} is empty. Run `index` on some PDFs first.")
        return 1

    session = None
    if args.masked:

        def mask_all(s: MaskSession):
            return s.mask(args.question), mask_hits(hits, s)

        session = mask_session(args)
        masked = mask_all(session)
        if args.review:
            session, masked = reviewed(args, session, masked, mask_all)
        question, hits = masked
        print(f"Question as sent: {question}")

    preview = None if args.full else 120
    for rank, hit in enumerate(hits, start=1):
        print(format_hit(rank, hit, preview))
    if session is not None and args.show_hidden:
        print("\n=== What was hidden (stays on this machine) ===")
        print(mapping_table(session.mapping))
    return 0


def mask_hits(hits: list[NodeWithScore], session: MaskSession) -> list[NodeWithScore]:
    """Copies of `hits` whose text is masked with the shared `session`.

    The search itself used the real question (embedding runs locally);
    only what would be shown to an LLM is masked. Source and page stay
    readable so answers can still cite "file.pdf p.3".
    """
    masked = []
    for hit in hits:
        node = TextNode(id_=hit.node.id_, text=session.mask(hit.node.get_content()), metadata=dict(hit.node.metadata))
        masked.append(NodeWithScore(node=node, score=hit.score))
    return masked


def main(argv: list[str] | None = None, embed_model: BaseEmbedding | None = None) -> int:
    """CLI entry point. `embed_model` can be injected (tests use a fake)."""
    args = build_parser().parse_args(argv)
    if args.command == "index":
        return run_index(args, embed_model)
    if args.command == "mask":
        return run_mask(args)
    return run_search(args, embed_model)


if __name__ == "__main__":
    raise SystemExit(main())
