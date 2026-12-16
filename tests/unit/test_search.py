"""Wiring of the CLI, with a fake embedding model (no download, fast)."""

import pymupdf
import pytest
from llama_index.core import MockEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from mcp_rag.retrieval.vector_store import DEFAULT_INDEX_PATH
from mcp_rag.search import build_parser, default_overlap, duplicate_names, format_hit, index_pdfs, main

FAKE = MockEmbedding(embed_dim=4)


def make_pdf(path, page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


# --- format_hit ---

def hit(text, score=0.5):
    node = TextNode(text=text, metadata={"source": "a.pdf", "page": 2})
    return NodeWithScore(node=node, score=score)


def test_format_hit_shows_rank_score_source_page():
    assert format_hit(1, hit("Pay in 30 days.", 0.6612)) == (
        "1. [0.661] a.pdf p.2: Pay in 30 days."
    )


def test_format_hit_collapses_line_breaks():
    assert "one two three" in format_hit(1, hit("one\ntwo\n\n  three"))


def test_format_hit_truncates_long_text():
    line = format_hit(1, hit("x" * 500), preview_chars=10)

    assert line.endswith("x" * 10 + "...")


def test_format_hit_none_prints_full_text():
    assert format_hit(1, hit("x" * 500), preview_chars=None).endswith("x" * 500)


# --- default_overlap ---

def test_default_overlap_is_20_percent_for_default_and_big_chunks():
    assert default_overlap(512) == 102
    assert default_overlap(1024) == 204


def test_default_overlap_is_20_percent_for_small_chunks():
    assert default_overlap(128) == 25


# --- index_pdfs ---

def test_index_pdfs_combines_files_and_embeds(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Alpha page"])
    make_pdf(tmp_path / "b.pdf", ["Beta page one", "Beta page two"])

    chunks = index_pdfs([tmp_path / "a.pdf", tmp_path / "b.pdf"], FAKE)

    assert [(c.metadata["source"], c.metadata["page"]) for c in chunks] == [
        ("a.pdf", 1), ("b.pdf", 1), ("b.pdf", 2),
    ]
    assert all(len(c.embedding) == 4 for c in chunks)


def test_index_pdfs_skips_blank_pages(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["", "Only text"])

    chunks = index_pdfs([tmp_path / "a.pdf"], FAKE)

    assert [c.metadata["page"] for c in chunks] == [2]


def test_index_pdfs_smaller_chunk_size_gives_more_chunks(tmp_path):
    pdf = tmp_path / "a.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for line in range(40):  # ~40 short lines of text on one page
        page.insert_text((72, 40 + line * 18), f"Sentence number {line} is here.")
    doc.save(pdf)
    doc.close()

    big = index_pdfs([pdf], FAKE, chunk_size=1024, chunk_overlap=200)
    small = index_pdfs([pdf], FAKE, chunk_size=64, chunk_overlap=10)

    assert len(big) == 1
    assert len(small) > 1


# --- build_parser ---

def test_parser_index_takes_pdfs_and_chunk_options():
    args = build_parser().parse_args(["index", "a.pdf", "b.pdf", "--chunk-size", "128"])

    assert args.command == "index"
    assert args.pdfs == ["a.pdf", "b.pdf"]
    assert args.chunk_size == 128
    assert args.chunk_overlap is None  # filled in later by default_overlap
    assert args.store == DEFAULT_INDEX_PATH


def test_parser_search_takes_question_k_full_store(tmp_path):
    args = build_parser().parse_args(["search", "pay?", "-k", "5", "--full", "--store", str(tmp_path)])

    assert (args.command, args.question, args.k, args.full) == ("search", "pay?", 5, True)
    assert args.store == tmp_path


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_search_has_no_chunk_options():
    with pytest.raises(SystemExit):  # chunking only matters when indexing
        build_parser().parse_args(["search", "q?", "--chunk-size", "64"])


# --- run_search ---

def test_search_without_index_fails_fast(tmp_path, capsys):
    missing = tmp_path / "no-index"

    # embed_model=None: would load bge-m3 if reached, so this also proves
    # the check happens before the slow model load
    code = main(["search", "q?", "--store", str(missing)])

    assert code == 1
    assert "No index" in capsys.readouterr().out
    assert not missing.exists()  # no empty folder created


def test_duplicate_names_finds_same_name_in_different_folders():
    assert duplicate_names(["x/report.pdf", "y/report.pdf", "a.pdf"]) == ["report.pdf"]


def test_duplicate_names_empty_when_all_distinct():
    assert duplicate_names(["a.pdf", "b.pdf"]) == []


def test_parser_overwrite_defaults_off_and_can_be_set():
    parser = build_parser()
    assert parser.parse_args(["index", "a.pdf"]).overwrite is False
    assert parser.parse_args(["index", "a.pdf", "--overwrite"]).overwrite is True


def test_parser_search_has_no_overwrite():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["search", "q?", "--overwrite"])


# --- masked search (Presidio stubbed: only the user's terms) ---

from mcp_rag.privacy import masking  # noqa: E402
from mcp_rag.privacy.rules import MaskRules  # noqa: E402
from mcp_rag.privacy.session import MaskSession  # noqa: E402
from mcp_rag.search import mask_hits  # noqa: E402


def test_mask_hits_masks_text_keeps_source_page_score(monkeypatch):
    monkeypatch.setattr(masking, "detect_pii", lambda text: [])
    session = MaskSession(MaskRules(terms=("Acme Corp",)))
    original = hit("Acme Corp pays in 30 days.", 0.7)

    (masked,) = mask_hits([original], session)

    assert masked.node.get_content() == "<CUSTOM_1> pays in 30 days."
    assert masked.node.metadata == {"source": "a.pdf", "page": 2} and masked.score == 0.7
    assert original.node.get_content() == "Acme Corp pays in 30 days."  # not changed in place


def test_search_masked_masks_question_and_hits(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(masking, "detect_pii", lambda text: [])
    rules = tmp_path / "mask.toml"
    rules.write_text("")  # no personal rules (HOME stays real: model caches live there)
    pdf = tmp_path / "deal.pdf"
    make_pdf(pdf, ["Acme Corp signed the deal."])
    store = str(tmp_path / "idx")
    main(["index", str(pdf), "--store", store], embed_model=FAKE)
    capsys.readouterr()

    code = main(
        ["search", "What did Acme Corp sign?", "--store", store, "--masked", "--mask", "Acme Corp", "--show-hidden",
         "--config", str(rules)],
        embed_model=FAKE,
    )
    out = capsys.readouterr().out

    assert code == 0
    assert out.startswith("Question as sent: What did <CUSTOM_1> sign?")
    sent, hidden = out.split("=== What was hidden")
    assert "deal.pdf p.1: <CUSTOM_1> signed the deal." in sent and "Acme" not in sent
    assert "'Acme Corp'" in hidden


def test_search_without_masked_prints_real_text(tmp_path, capsys):
    pdf = tmp_path / "deal.pdf"
    make_pdf(pdf, ["Acme Corp signed the deal."])
    store = str(tmp_path / "idx")
    main(["index", str(pdf), "--store", store], embed_model=FAKE)
    capsys.readouterr()

    main(["search", "deal", "--store", store], embed_model=FAKE)

    assert "Acme Corp signed" in capsys.readouterr().out
