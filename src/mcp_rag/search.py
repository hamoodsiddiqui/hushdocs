"""Index PDFs once, then search them many times (v0.2).

    python -m mcp_rag index data/sample/*.pdf        # slow: embed + save to disk
    python -m mcp_rag search "When do I have to pay?" -k 3   # fast: from disk

Indexing loads, chunks and embeds every PDF and saves the vectors in the
on-disk Qdrant store. Searching embeds only the question and asks the
store, so PDFs are not re-read on every question.
"""

import argparse
import os
import sys
from pathlib import Path

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.embeddings.embedder import get_embed_model
from mcp_rag.indexing import (  # noqa: F401  (re-exported for older imports and tests)
    DEFAULT_OCR,
    already_indexed,
    default_overlap,
    duplicate_names,
    expand_pdfs,
    index_files,
    index_pdfs,
    low_text_note,
)
from mcp_rag.generation.llm import DEFAULT_LLM, LLMS
from mcp_rag.ingestion.chunking import CHUNK_SIZE
from mcp_rag.ingestion.ocr import OCR_ENGINES
from mcp_rag.ingestion.pdf_loader import load_pdf
from mcp_rag.privacy.masking import restore
from mcp_rag.privacy.review import review
from mcp_rag.privacy.rules import load_rules
from mcp_rag.privacy.session import MaskSession, mapping_table
from mcp_rag.privacy.store import forget, load_mapping
from mcp_rag.retrieval.pipeline import search_index
from mcp_rag.retrieval.sparse import make_sparse
from mcp_rag.vision import VLMS
from mcp_rag.retrieval.vector_store import (
    DEFAULT_INDEX_PATH,
    IndexBusyError,
    dense_only_warning,
    index_sparse_kind,
    open_store,
)


def format_hit(rank: int, hit: NodeWithScore, preview_chars: int | None = 120) -> str:
    """One readable line: rank, score, source + page, text (cut unless None)."""
    meta = hit.node.metadata
    text = " ".join(hit.node.get_content().split())  # collapse PDF line breaks
    if preview_chars is not None and len(text) > preview_chars:
        text = text[:preview_chars] + "..."
    return f"{rank}. [{hit.score:.3f}] {meta['source']} p.{meta['page']}: {text}"


def setup_logging(verbose: bool) -> None:
    """Our logs go to stderr (stdout carries results, and the MCP protocol
    when serving). INFO with -v, else warnings only."""
    import logging

    logger = logging.getLogger("mcp_rag")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO if verbose else logging.WARNING)

    hub = logging.getLogger("huggingface_hub.hf_api")
    hub.removeFilter(not_offline_notice)
    if not verbose:
        hub.addFilter(not_offline_notice)


def not_offline_notice(record) -> bool:
    """Log filter: drop "Could not reach the Hub (... offline mode is enabled
    ...)". Offline is our default, so it isn't a problem to report. The same
    message for a real network failure still gets through."""
    text = record.getMessage()
    return not ("Could not reach the Hub" in text and "offline mode is enabled" in text)


def build_parser() -> argparse.ArgumentParser:
    """Subcommands: `index` (PDFs -> store), `search` (question -> hits) and
    `mask` (preview what masking would send out)."""
    parser = argparse.ArgumentParser(prog="mcp-rag", description="Private semantic search over PDFs.")
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress to stderr (never document text)")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="embed PDFs and save them to the index (slow, once)")
    index.add_argument("pdfs", nargs="+", help="PDF files, or folders (every PDF inside is indexed)")
    index.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="tokens per chunk")
    index.add_argument("--chunk-overlap", type=int, help="default: min(200, 20%% of size)")
    index.add_argument(
        "--overwrite", action="store_true", help="replace files whose name is already indexed"
    )
    index.add_argument(
        "--ocr",
        choices=OCR_ENGINES + ["off"],
        help=f"OCR engine for scanned pages (default {DEFAULT_OCR}; vision models need a GPU)",
    )
    index.add_argument(
        "--figures",
        choices=sorted(VLMS) + ["off"],
        help="describe charts and photos with a local vision model (GPU, ~10 s per figure)",
    )
    index.add_argument(
        "--sparse",
        choices=["bge-m3", "bm25", "none"],
        help="search mode of a NEW index: hybrid with these sparse vectors, or dense only (none)",
    )

    search = sub.add_parser("search", help="search the saved index (fast)")
    search.add_argument("question")
    search.add_argument("-k", type=int, default=3, help="number of results")
    search.add_argument(
        "--rerank", choices=["bge-v2-m3", "minilm"], help="reorder the top 20 with a cross-encoder (slower)"
    )
    search.add_argument("--full", action="store_true", help="print whole chunks")
    search.add_argument(
        "--masked", action="store_true", help="mask the question and hits, as an LLM would receive them"
    )
    search.add_argument(
        "--show-hidden", action="store_true", help="with --masked: also list what was hidden (local only)"
    )
    add_mask_options(search)

    ask = sub.add_parser("ask", help="answer a question from your documents with a local LLM, with citations")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5, help="passages given to the model")
    ask.add_argument("--llm", choices=sorted(LLMS), help=f"local model (default {DEFAULT_LLM}; MCP_RAG_LLM_URL wins)")
    ask.add_argument("--show-passages", action="store_true", help="also print the passages the answer used")

    for p in (index, search, ask):
        p.add_argument("--store", type=Path, default=DEFAULT_INDEX_PATH, help="index folder")

    preview = sub.add_parser("mask", help="preview what masking would send out (nothing is sent)")
    source = preview.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="text to mask")
    source.add_argument("--pdf", type=Path, help="mask the text of this PDF instead")
    preview.add_argument("--page", type=int, help="only this page of --pdf (1-based)")
    add_mask_options(preview)

    back = sub.add_parser("restore", help="put real values back into a masked answer (MCP sessions)")
    back.add_argument("text", nargs="?", help="masked text (default: read from stdin)")
    back.add_argument("--session", help="session id (default: the most recent one)")

    drop = sub.add_parser("forget", help="delete saved MCP session mappings")
    drop.add_argument("--session", help="only this session (default: all)")

    ev = sub.add_parser("eval", help="measure search quality on a question set (recall@k, MRR)")
    ev.add_argument("--corpus", type=Path, default=Path("eval/corpus"), help="folder of *.md corpus sources")
    ev.add_argument("--pdfs", type=Path, nargs="*", help="evaluate these PDFs instead of building the corpus")
    ev.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    ev.add_argument("--chunk-sizes", default=str(CHUNK_SIZE), help="comma-separated, e.g. 128,256,512,1024")
    ev.add_argument("--sparse", default="bm25", help="comma-separated: none (dense), bge-m3, bm25")
    ev.add_argument("--scanned", action="store_true", help="evaluate image-only (scanned) copies of the PDFs")
    ev.add_argument("--figures", default="off", help="comma-separated: off, qwen3-vl-2b, qwen3-vl-4b")
    ev.add_argument("--layouts", default="tables", help="comma-separated text extractors: plain, tables, markdown")
    ev.add_argument("--ocr", default="off", help=f"comma-separated OCR engines: off, {', '.join(OCR_ENGINES)}")
    ev.add_argument("--alphas", default="0.5", help="hybrid fusion weights of the dense side, e.g. 0.3,0.5,0.7")
    ev.add_argument("--rerankers", default="none", help="comma-separated: none, minilm, bge-v2-m3")
    ev.add_argument("-k", type=int, default=5, help="hits per question")
    ev.add_argument("--out", type=Path, help="also write the results as JSON")

    evp = sub.add_parser("eval-pii", help="measure PII masking on a public labelled dataset (downloads it once)")
    evp.add_argument("--docs", type=int, default=500, help="number of documents")
    evp.add_argument("--skip", type=int, default=500, help="skip the first N (used for tuning)")
    evp.add_argument("--detectors", default="v0.3,presidio", help="comma-separated: v0.3, presidio, gliner, presidio+gliner")

    eva = sub.add_parser("eval-answers", help="measure local LLM answers: correct, cited, says \"don't know\"")
    eva.add_argument("--corpus", type=Path, default=Path("eval/corpus"), help="folder of *.md corpus sources")
    eva.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    eva.add_argument("--unanswerable", type=Path, default=Path("eval/unanswerable.jsonl"))
    eva.add_argument("--keys", type=Path, default=Path("eval/answer_keys.jsonl"), help="key facts per question")
    eva.add_argument("--llms", default=DEFAULT_LLM, help=f"comma-separated: {', '.join(LLMS)}")
    eva.add_argument("-k", type=int, default=5, help="passages per question")

    serve = sub.add_parser("serve", help="run the MCP server over stdio (for Claude Code, Cursor, ...)")
    serve.add_argument("--store", type=Path, default=DEFAULT_INDEX_PATH, help="index folder")
    serve.add_argument("--config", type=Path, help="masking rules file (default: ~/.config/mcp-rag/mask.toml)")
    return parser


def run_eval(args: argparse.Namespace, embed_model: BaseEmbedding | None = None) -> int:
    """Index the corpus once per chunk size into a temp store and score it."""
    import json
    import tempfile

    from mcp_rag.evaluation.corpus import build_corpus
    from mcp_rag.evaluation.retrieval import load_questions
    from mcp_rag.evaluation.runner import (
        markdown_table,
        peak_memory,
        rows_as_dicts,
        run_setting,
    )
    from mcp_rag.evaluation.scanned import ocr_quality, scan_copy
    from mcp_rag.ingestion.ocr import make_ocr
    from mcp_rag.retrieval.rerank import Reranker

    questions = load_questions(args.questions)
    sizes = [int(s) for s in args.chunk_sizes.split(",") if s.strip()]
    model = embed_model or get_embed_model()
    engines = [e.strip() for e in args.ocr.split(",") if e.strip()]
    ocr_rows = []
    with tempfile.TemporaryDirectory(prefix="mcp-rag-corpus-") as tmp:
        pdfs = args.pdfs or build_corpus(args.corpus, tmp)
        if args.scanned:
            originals = pdfs
            (Path(tmp) / "scanned").mkdir()
            pdfs = [scan_copy(p, Path(tmp) / "scanned" / Path(p).name) for p in originals]  # same names: questions match
            for name in engines:
                if name != "off":
                    ocr_rows.append(ocr_quality(originals, pdfs, make_ocr(name)))
        rerankers = [None if r.strip() == "none" else Reranker(r.strip()) for r in args.rerankers.split(",")]
        runs = []
        for size in sizes:
            for kind in [k.strip() for k in args.sparse.split(",") if k.strip()]:
                sparse = None if kind == "none" else kind
                for alpha in [float(a) for a in args.alphas.split(",")] if sparse else [0.5]:
                    for reranker in rerankers:
                        for engine in engines:
                            for layout in [x.strip() for x in args.layouts.split(",") if x.strip()]:
                                for figures in [x.strip() for x in args.figures.split(",") if x.strip()]:
                                    runs.append(
                                        run_setting(
                                            pdfs, questions, model, size, k=args.k, sparse=sparse, alpha=alpha,
                                            reranker=reranker, ocr=engine, layout=layout, figures=figures,
                                        )
                                    )
    rows = [row for row, _ in runs]
    print(f"{len(questions)} questions, {len(pdfs)} documents, k={args.k}\n")
    print(markdown_table(rows))
    layouts = [x.strip() for x in args.layouts.split(",") if x.strip()]
    if len(layouts) > 1 and not args.pdfs and not args.scanned:
        from mcp_rag.evaluation.layout import row_integrity

        with tempfile.TemporaryDirectory(prefix="mcp-rag-corpus-") as tmp:
            build_corpus(args.corpus, tmp)
            print("\n| layout | table rows kept together |\n|---|---|")
            for layout in layouts:
                kept, total = row_integrity(args.corpus, tmp, layout)
                print(f"| {layout} | {kept}/{total} ({kept / max(total, 1):.0%}) |")
    if ocr_rows:
        print("\n| OCR engine | pages | CER (mean) | CER (worst page) | s / page |\n|---|---|---|---|---|")
        for r in ocr_rows:
            print(f"| {r['engine']} | {r['pages']} | {r['cer']:.3f} | {r['worst_cer']:.3f} | {r['s_per_page']:.2f} |")
    print(f"\nResources: {peak_memory()}")
    for row in rows:
        if row.misses:
            print(f"\nMissed in top {args.k} ({row.setting}): {', '.join(row.misses)}")
    if args.out:
        ranks = {row.setting: result.ranks for row, result in runs}
        args.out.write_text(json.dumps({"rows": rows_as_dicts(rows), "ranks": ranks}, indent=2))
    return 0


def run_eval_pii(args: argparse.Namespace) -> int:
    """Score the masking on labelled synthetic documents (docs/pii-results.md)."""
    from mcp_rag.evaluation.pii import detector, load_gretel, markdown_report, score

    docs = load_gretel(args.docs, args.skip)
    names = [n.strip() for n in args.detectors.split(",") if n.strip()]
    scores = [score(docs, detector(name), name) for name in names]
    print(f"{len(docs)} documents (gretelai/synthetic_pii_finance_multilingual, English test, from #{args.skip})\n")
    print(markdown_report(scores))
    return 0


def run_serve(args: argparse.Namespace) -> int:
    """Start the MCP server. Stdout belongs to the protocol: nothing else prints there."""
    from mcp_rag.server import (  # heavy import, only when serving
        ServerState,
        build_server,
    )

    rules = load_rules(args.config)
    if warning := rules.narrowing_warning():
        print(warning, file=sys.stderr)  # stderr: the MCP client's server log
    warn_if_dense_only(args.store)
    state = ServerState(args.store.resolve(), rules, rerank=os.environ.get("MCP_RAG_RERANK") or None)
    build_server(state).run("stdio")
    return 0


def run_restore(args: argparse.Namespace) -> int:
    """Restore placeholders with a saved MCP session mapping, locally."""
    try:
        session_id, mapping = load_mapping(args.session)
    except LookupError as err:
        print(err)
        return 1
    text = args.text if args.text is not None else sys.stdin.read()
    print(restore(text, mapping))
    print(f"(restored with session {session_id})", file=sys.stderr)
    return 0


def run_forget(args: argparse.Namespace) -> int:
    removed = forget(args.session)
    print(f"Deleted {removed} saved session mapping(s).")
    return 0


def add_mask_options(p: argparse.ArgumentParser) -> None:
    """--config, --mask and --keep, shared by every command that masks."""
    p.add_argument("--config", type=Path, help="masking rules file (default: ~/.config/mcp-rag/mask.toml)")
    p.add_argument("--mask", action="append", default=[], metavar="TERM", help="also mask TERM (repeatable)")
    p.add_argument("--keep", action="append", default=[], metavar="TERM", help="never mask TERM (repeatable)")
    p.add_argument("--review", action="store_true", help="in a terminal: pick values to unmask or add terms first")


def mask_session(args: argparse.Namespace) -> MaskSession:
    """A session with the rules file plus this command's --mask/--keep.
    Rules that turn off some detection say so on stderr."""
    rules = load_rules(args.config)
    if warning := rules.narrowing_warning():
        print(warning, file=sys.stderr)
    return MaskSession(rules.with_extras(mask=args.mask, keep=args.keep))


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


def sparse_option(args: argparse.Namespace) -> dict:
    """index_files(sparse=...) from --sparse; nothing when not given (default)."""
    if getattr(args, "sparse", None) is None:
        return {}
    return {"sparse": None if args.sparse == "none" else args.sparse}


def run_index(args: argparse.Namespace, embed_model: BaseEmbedding | None = None) -> int:
    """Embed the PDFs and save them to the store (see `index_files`).

    Same-name policy: a file name already in the index is refused unless
    --overwrite is given. Exit code 1 on refusal or no text.
    """
    pdfs = expand_pdfs(args.pdfs)
    if not pdfs:
        print(f"No PDF files in {', '.join(args.pdfs)}.")
        return 1
    warn_if_dense_only(args.store)
    report = index_files(
        pdfs,
        args.store,
        lambda: embed_model or get_embed_model(),
        args.chunk_size,
        args.chunk_overlap,
        args.overwrite,
        **sparse_option(args),
        **({"ocr": args.ocr} if getattr(args, "ocr", None) else {}),
        **({"figures": args.figures} if getattr(args, "figures", None) else {}),
    )
    if report.duplicates:
        print(f"Same file name given twice: {', '.join(report.duplicates)}. Rename one and run again.")
        return 1
    if report.refused:
        print(
            f"Already indexed: {', '.join(report.refused)}. "
            "Rename the file, or run again with --overwrite to replace it."
        )
        return 1
    for name, reason in report.failed.items():
        print(f"Skipped {name}: {reason}")
    for name, count in report.figures.items():
        print(f"{name}: described {count} figure(s) with a local vision model.")
    for name, pages in report.ocr.items():
        print(f"{name}: read {len(pages)} scanned page(s) with OCR; check important numbers in the original.")
    for name, pages in report.low_text.items():
        print(f"{name}: {low_text_note(pages)}")
    if report.unchanged:
        print(f"Unchanged, already indexed: {', '.join(report.unchanged)}.")
        if not report.indexed and not report.failed:
            return 0
    if not report.indexed:
        if report.no_text or not report.failed:
            print("No extractable text found (scanned PDF?).")
        return 1
    if report.no_text:
        print(f"No extractable text, skipped: {', '.join(report.no_text)}.")
    if report.kept_old:
        print(f"Kept the old indexed version of: {', '.join(report.kept_old)}.")
    if report.replaced:
        print(f"Replaced {', '.join(report.replaced)} (removed {report.removed} old chunks).")
    print(f"Indexed {report.written} chunks from {len(report.indexed)} file(s) into {args.store}")
    return 0


def reranker_for(args: argparse.Namespace):
    """The chosen cross-encoder (--rerank / MCP_RAG_RERANK), or None."""
    name = getattr(args, "rerank", None) or os.environ.get("MCP_RAG_RERANK") or None
    if name is None:
        return None
    from mcp_rag.retrieval.rerank import Reranker

    return Reranker(name)


def run_search(args: argparse.Namespace, embed_model: BaseEmbedding | None = None) -> int:
    """Embed the question and print the top-k hits. Exit code 1 if no index."""
    # Checked before opening: opening would create an empty folder, and
    # before loading the model, so the mistake is reported instantly.
    if not Path(args.store).exists():
        print(f"No index at {args.store}. Run `index` on some PDFs first.")
        return 1

    warn_if_dense_only(args.store)
    model = embed_model or get_embed_model()
    encoder = make_sparse(index_sparse_kind(args.store), model)
    with open_store(args.store, sparse=encoder) as store:
        hits = search_index(store, model, args.question, args.k, reranker=reranker_for(args))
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


def run_ask(args: argparse.Namespace, embed_model: BaseEmbedding | None = None, llm=None) -> int:
    """Search, then let a local LLM answer from the real passages (this
    machine only, so nothing needs masking) and print its sources."""
    from mcp_rag.generation.answer import answer_question
    from mcp_rag.generation.llm import make_llm

    if not Path(args.store).exists():
        print(f"No index at {args.store}. Run `index` on some PDFs first.")
        return 1
    warn_if_dense_only(args.store)
    model = embed_model or get_embed_model()
    with open_store(args.store, sparse=make_sparse(index_sparse_kind(args.store), model)) as store:
        hits = search_index(store, model, args.question, args.k)
    if not hits:
        print(f"The index at {args.store} is empty. Run `index` on some PDFs first.")
        return 1
    answer = answer_question(args.question, hits, llm or make_llm(args.llm))
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            print(f"  [{c.number}] {c.source}, page {c.page}")
    if args.show_passages:
        print("\nPassages given to the model:")
        for rank, hit in enumerate(hits, start=1):
            print(format_hit(rank, hit, None))
    return 0


def run_eval_answers(args: argparse.Namespace, embed_model: BaseEmbedding | None = None, llms=None) -> int:
    """Index the eval corpus once, then score each LLM's answers on it."""
    import gc
    import tempfile

    import torch

    from mcp_rag.evaluation.answers import HEADER, evaluate_answers, load_keys, load_unanswerable
    from mcp_rag.evaluation.corpus import build_corpus
    from mcp_rag.evaluation.retrieval import load_questions
    from mcp_rag.generation.llm import make_llm
    from mcp_rag.indexing import index_files

    questions = load_questions(args.questions)
    unanswerable = load_unanswerable(args.unanswerable)
    keys = load_keys(args.keys) if getattr(args, "keys", None) and Path(args.keys).exists() else None
    model = embed_model or get_embed_model()
    names = [n.strip() for n in args.llms.split(",") if n.strip()]
    print(f"{len(questions)} answerable + {len(unanswerable)} unanswerable questions, k={args.k}")
    print(HEADER)
    with tempfile.TemporaryDirectory(prefix="mcp-rag-answers-") as tmp:
        store_path = Path(tmp) / "index"
        index_files(build_corpus(args.corpus, tmp), store_path, lambda: model)
        with open_store(store_path, sparse=make_sparse(index_sparse_kind(store_path), model)) as store:
            hits = {q: search_index(store, model, q, args.k) for q in [q.question for q in questions] + unanswerable}
        notes = []
        for i, name in enumerate(names):
            llm = llms[i] if llms else make_llm(name)
            score = evaluate_answers(questions, unanswerable, hits.__getitem__, llm, keys)
            print(score.row(), flush=True)
            notes.append(f"{score.model}: wrong {', '.join(score.wrong) or '-'}; "
                         f"answered unanswerable: {len(score.hallucinated)}")
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("\n".join(notes))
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
    setup_logging(args.verbose)
    try:
        return run_command(args, embed_model)
    except IndexBusyError as err:
        print(err, file=sys.stderr)
        return 1


def warn_if_dense_only(store: str | Path) -> None:
    """Say on stderr when an index lacks keyword search by accident."""
    if warning := dense_only_warning(store):
        print(warning, file=sys.stderr)


def run_command(args: argparse.Namespace, embed_model: BaseEmbedding | None = None) -> int:
    if args.command == "index":
        return run_index(args, embed_model)
    if args.command == "mask":
        return run_mask(args)
    if args.command == "restore":
        return run_restore(args)
    if args.command == "forget":
        return run_forget(args)
    if args.command == "serve":
        return run_serve(args)
    if args.command == "ask":
        return run_ask(args, embed_model)
    if args.command == "eval-answers":
        return run_eval_answers(args, embed_model)
    if args.command == "eval-pii":
        return run_eval_pii(args)
    if args.command == "eval":
        return run_eval(args, embed_model)
    return run_search(args, embed_model)


if __name__ == "__main__":
    raise SystemExit(main())
