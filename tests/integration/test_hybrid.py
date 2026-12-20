"""Hybrid search: sparse encoders, index modes, and exact-term ranking."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
from llama_index.core import Document, MockEmbedding

from mcp_rag.indexing import effective_sparse, index_files
from mcp_rag.ingestion.chunking import chunk_documents
from mcp_rag.search import warn_if_dense_only
from mcp_rag.retrieval.sparse import Bm25Sparse, make_sparse
from mcp_rag.retrieval.vector_store import (
    INDEX_CONFIG,
    add_chunks,
    delete_source,
    dense_only_warning,
    index_sparse_kind,
    list_sources,
    open_store,
    query_store,
)

SRC = str(Path(__file__).resolve().parents[2] / "src")
TEXTS = {
    1: "Claim travel costs with form EXP-7 in the finance portal.",
    2: "Claim travel costs with form HX-2 in the staff app.",
    3: "The router firmware version is AR7-4.2.1.",
}


@pytest.fixture(scope="module")
def bm25():
    return Bm25Sparse()


def chunks(dim=4):
    docs = [Document(id_=f"a.pdf#page={p}", text=t, metadata={"source": "a.pdf", "page": p}) for p, t in TEXTS.items()]
    nodes = chunk_documents(docs)
    for n in nodes:
        n.embedding = [1.0] + [0.0] * (dim - 1)  # identical dense vectors: only sparse can tell them apart
    return nodes


def test_new_store_with_encoder_becomes_hybrid_and_finds_exact_codes(tmp_path, bm25):
    with open_store(tmp_path, sparse=bm25) as store:
        add_chunks(store, chunks())
        hits = query_store(store, [1.0, 0, 0, 0], 1, query_str="Which form is HX-2?")

    assert json.loads((tmp_path / INDEX_CONFIG).read_text()) == {"sparse": "bm25"}
    assert hits[0].node.metadata["page"] == 2


def test_dense_store_ignores_encoder_and_stays_dense(tmp_path, bm25):
    with open_store(tmp_path) as store:
        add_chunks(store, chunks())
    with open_store(tmp_path, sparse=bm25) as store:
        assert not store.enable_hybrid
        assert len(query_store(store, [1.0, 0, 0, 0], 2, query_str="HX-2")) == 2

    assert index_sparse_kind(tmp_path) is None


def test_other_encoder_on_existing_hybrid_index_is_refused(tmp_path, bm25):
    class Other:
        name, needs_idf = "bge-m3", False

    with open_store(tmp_path, sparse=bm25) as store:
        add_chunks(store, chunks())
    with pytest.raises(ValueError, match="uses 'bm25' sparse vectors"):
        with open_store(tmp_path, sparse=Other()):
            pass


def test_hybrid_store_lists_and_deletes_without_encoder(tmp_path, bm25):
    with open_store(tmp_path, sparse=bm25) as store:
        add_chunks(store, chunks())
    with open_store(tmp_path) as store:
        assert list_sources(store)[0]["chunks"] == 3
        assert delete_source(store, "a.pdf") == 3


def test_effective_sparse_keeps_existing_mode(tmp_path, bm25):
    assert effective_sparse(tmp_path / "new", "bm25") == "bm25"
    with open_store(tmp_path / "old") as store:
        add_chunks(store, chunks())
    assert effective_sparse(tmp_path / "old", "bm25") is None  # pre-v0.6 dense index
    with open_store(tmp_path / "hyb", sparse=bm25) as store:
        add_chunks(store, chunks())
    assert effective_sparse(tmp_path / "hyb", None) == "bm25"


def test_bge_m3_sparse_weights_exact_tokens():
    from mcp_rag.embeddings.embedder import get_embed_model

    encoder = make_sparse("bge-m3", get_embed_model())
    (q_idx,), (q_val,) = encoder.encode_queries(["form HX-2"])
    d_idx, d_val = encoder.encode_documents([TEXTS[1], TEXTS[2]])

    def dot(i1, v1, i2, v2):
        b = dict(zip(i2, v2))
        return sum(v * b.get(i, 0.0) for i, v in zip(i1, v1))

    assert all(v > 0 for v in q_val)
    assert dot(q_idx, q_val, d_idx[1], d_val[1]) > dot(q_idx, q_val, d_idx[0], d_val[0])


def test_make_sparse_errors():
    assert make_sparse(None, None) is None
    with pytest.raises(ValueError, match="unknown sparse encoder"):
        make_sparse("splade", None)
    with pytest.raises(ValueError, match="need the embedding model"):
        make_sparse("bge-m3", None)


def test_cli_index_sparse_none_creates_dense_index(tmp_path, capsys):
    import pymupdf

    from mcp_rag.search import main

    pdf = tmp_path / "a.pdf"
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Hello")
    d.save(pdf)
    main(["index", str(pdf), "--store", str(tmp_path / "idx"), "--sparse", "none"], embed_model=MockEmbedding(embed_dim=4))

    assert json.loads((tmp_path / "idx" / INDEX_CONFIG).read_text()) == {"sparse": None}  # the choice is recorded


def test_bm25_loads_and_encodes_without_network():
    script = """
import socket
attempts = []
def refuse(self, address):
    attempts.append(address)
    raise OSError("network blocked by test")
socket.socket.connect = refuse
from mcp_rag.retrieval.sparse import Bm25Sparse
idx, val = Bm25Sparse().encode_documents(["Invoices are due in 30 days."])
print(len(idx[0]), len(attempts))
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_")}
    env["PYTHONPATH"] = SRC
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)

    assert result.returncode == 0, result.stderr[-2000:]
    terms, attempts = result.stdout.split()[-2:]
    assert int(terms) > 0 and attempts == "0"


def small_pdf(folder):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "The notice period is thirty days. " * 4)
    doc.save(folder / "a.pdf")
    return folder / "a.pdf"


def test_indexing_into_an_empty_folder_is_hybrid(tmp_path, bm25):
    """`mkdir` before the first `mcp-rag index` must not turn keyword search off."""
    store = tmp_path / "idx"
    store.mkdir()
    index_files([small_pdf(tmp_path)], store, lambda: MockEmbedding(embed_dim=8), ocr="off")
    assert index_sparse_kind(store) == "bm25"


def test_warns_about_an_index_that_lacks_keyword_search_by_accident(tmp_path, bm25, capsys):
    assert dense_only_warning(tmp_path / "missing") is None
    with open_store(tmp_path / "old") as store:
        add_chunks(store, chunks())
    assert "no keyword search" in dense_only_warning(tmp_path / "old")
    warn_if_dense_only(tmp_path / "old")
    assert "no keyword search" in capsys.readouterr().err
    with open_store(tmp_path / "hyb", sparse=bm25) as store:
        add_chunks(store, chunks())
    assert dense_only_warning(tmp_path / "hyb") is None


def test_choosing_dense_only_is_remembered_and_not_warned_about(tmp_path):
    store = tmp_path / "idx"
    index_files([small_pdf(tmp_path)], store, lambda: MockEmbedding(embed_dim=8), sparse=None, ocr="off")
    assert index_sparse_kind(store) is None
    assert effective_sparse(store, "bm25") is None  # later runs keep the choice
    assert dense_only_warning(store) is None
