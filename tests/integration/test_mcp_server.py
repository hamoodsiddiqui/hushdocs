"""The MCP server through a real in-process MCP client.

Fake embedding model (fast), real Presidio masking. Invented data.
"""

import anyio
import pymupdf
import pytest
from llama_index.core import MockEmbedding
from mcp import Client, types

from mcp_rag.privacy import store as mapping_store
from mcp_rag.privacy.rules import MaskRules
from mcp_rag.server import ServerState, build_server

FAKE = MockEmbedding(embed_dim=8)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(mapping_store.ENV_VAR, str(tmp_path / "state"))
    docs = tmp_path / "docs"
    docs.mkdir()
    pdf = docs / "cv.pdf"
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Jane Doe works at Acme Corp in Lisbon.\nEmail: jane.doe@example.com")
    d.new_page().insert_text((72, 72), "Chris Voss wrote the negotiation book.")
    d.save(pdf)
    state = ServerState(
        tmp_path / "idx", MaskRules(terms=("Acme Corp",)), get_model=lambda: FAKE, allowed_dirs=[docs.resolve()]
    )
    return state, pdf


def call(server, name, args=None, **client_kw):
    async def go():
        async with Client(server, **client_kw) as c:
            return await c.call_tool(name, args or {})

    return anyio.run(go)


def test_tools_are_listed_without_mask_parameter(env):
    state, _ = env

    async def go():
        async with Client(build_server(state)) as c:
            return {t.name: t for t in (await c.list_tools()).tools}

    tools = anyio.run(go)
    assert set(tools) == {
        "search_documents", "ask_documents", "list_documents", "get_document_metadata", "index_document"
    }
    assert "mask" not in tools["search_documents"].input_schema["properties"]
    assert set(tools["index_document"].input_schema["properties"]) == {"path", "overwrite"}


def test_index_then_search_returns_masked_passages(env):
    state, pdf = env
    server = build_server(state)

    r = call(server, "index_document", {"path": str(pdf)})
    assert r.structured_content["status"] == "indexed"

    r = call(server, "search_documents", {"question": "Where does Jane Doe work?", "k": 2})
    data = r.structured_content
    sent = data["question_as_sent"] + " ".join(p["text"] for p in data["passages"])
    assert not r.is_error
    for secret in ("Jane Doe", "Acme Corp", "Lisbon", "jane.doe@example.com"):
        assert secret not in sent
    assert "<PERSON_1>" in data["question_as_sent"]  # same placeholder as in the passages
    assert {p["source"] for p in data["passages"]} == {"cv.pdf"}

    # mapping saved privately for `restore`
    _, mapping = mapping_store.load_mapping(state.session_id)
    assert mapping["<PERSON_1>"] == "Jane Doe"


def test_placeholders_stay_the_same_across_calls_and_keep_works(env):
    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})

    first = call(server, "search_documents", {"question": "Jane Doe", "k": 2}).structured_content
    second = call(server, "search_documents", {"question": "Where is Jane Doe?", "k": 2, "keep": ["Chris Voss"]})

    assert "<PERSON_1>" in first["question_as_sent"] and "<PERSON_1>" in second.structured_content["question_as_sent"]
    texts = " ".join(p["text"] for p in second.structured_content["passages"])
    assert "Chris Voss" in texts


def test_list_and_metadata(env):
    state, pdf = env
    server = build_server(state)
    assert call(server, "list_documents").structured_content == {"documents": []}
    call(server, "index_document", {"path": str(pdf)})

    docs = call(server, "list_documents").structured_content["documents"]
    assert docs == [{"source": "cv.pdf", "chunks": 2, "pages": [1, 2]}]
    assert call(server, "get_document_metadata", {"source": "cv.pdf"}).structured_content["pages"] == [1, 2]
    assert call(server, "get_document_metadata", {"source": "x.pdf"}).is_error


def edit(pdf):
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Updated CV text.")
    d.save(pdf)


def test_reindex_identical_file_is_unchanged(env):
    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})

    r = call(server, "index_document", {"path": str(pdf)}, elicitation_callback=None)

    assert r.structured_content["status"] == "unchanged"


def test_reindex_without_elicitation_returns_structured_status(env):
    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})
    edit(pdf)

    r = call(server, "index_document", {"path": str(pdf)})
    assert r.structured_content["status"] == "already_indexed"

    r = call(server, "index_document", {"path": str(pdf), "overwrite": True})
    assert r.structured_content["status"] == "replaced"


@pytest.mark.parametrize("answer, status", [(True, "replaced"), (False, "declined")])
def test_reindex_asks_the_user_when_client_supports_elicitation(env, answer, status):
    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})
    edit(pdf)
    asked = []

    async def user(context, params):
        asked.append(params.message)
        return types.ElicitResult(action="accept", content={"replace": answer})

    r = call(server, "index_document", {"path": str(pdf)}, elicitation_callback=user)

    assert asked == ["cv.pdf is already indexed. Replace it with the new version?"]
    assert r.structured_content["status"] == status


def test_index_outside_allowed_folder_is_an_error(env, tmp_path):
    state, _ = env
    other = tmp_path / "elsewhere.pdf"
    other.write_bytes(b"%PDF")

    r = call(build_server(state), "index_document", {"path": str(other)})

    assert r.is_error and "outside the allowed folders" in r.content[0].text


def test_search_before_indexing_is_a_clear_error(env):
    state, _ = env

    r = call(build_server(state), "search_documents", {"question": "x"})

    assert r.is_error and "No documents are indexed" in r.content[0].text


def test_crash_text_never_reaches_the_agent(env, monkeypatch):
    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})

    def boom(*a, **k):
        raise RuntimeError("Jane Doe lives at 12 Baker Street")  # document text in an error

    monkeypatch.setattr("mcp_rag.server.search_index", boom)
    r = call(server, "search_documents", {"question": "x"})

    assert r.is_error
    assert "Jane Doe" not in r.content[0].text and "Baker" not in r.content[0].text


def test_index_unreadable_pdf_is_a_clear_error(env):
    state, pdf = env
    broken = pdf.parent / "broken.pdf"
    broken.write_bytes(b"not a pdf")

    r = call(build_server(state), "index_document", {"path": str(broken)})

    assert r.is_error and "not a readable PDF" in r.content[0].text


def test_index_scanned_pdf_reports_low_text_pages(env):
    from tests.integration.test_scanned_pdfs import scanned_pdf

    state, pdf = env
    scan = scanned_pdf(pdf.parent / "scan.pdf", pages=3)

    r = call(build_server(state), "index_document", {"path": str(scan)})

    assert r.structured_content["status"] == "no_text"
    assert r.structured_content["low_text_pages"] == [1, 2, 3]


def test_placeholders_in_a_question_are_resolved_locally(env, monkeypatch):
    import mcp_rag.server as server_module

    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})
    call(server, "search_documents", {"question": "Where does Jane Doe work?", "k": 2})  # agent learns <PERSON_1>

    searched = []
    real_search = server_module.search_index
    monkeypatch.setattr(
        server_module, "search_index", lambda store, model, q, k, **kw: searched.append(q) or real_search(store, model, q, k, **kw)
    )
    r = call(server, "search_documents", {"question": "What email does <PERSON_1> use?", "k": 2})

    assert searched == ["What email does Jane Doe use?"]  # the search used the real name, on this machine
    assert r.structured_content["question_as_sent"] == "What email does <PERSON_1> use?"  # the agent never sees it


class EchoLlm:
    """Answers with the first passage's text: shows what masking does to an answer."""

    name = "echo"

    def __init__(self):
        self.prompts = []

    def chat(self, messages, max_new_tokens=300):
        self.prompts.append(messages[-1]["content"])
        return "Jane Doe works at Acme Corp, email jane.doe@example.com [1]. See also [9]."


def test_ask_documents_answers_locally_and_masks_the_answer(env):
    state, pdf = env
    llm = EchoLlm()
    state._get_llm = lambda: llm
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})
    call(server, "search_documents", {"question": "Where does Jane Doe work?", "k": 2})

    r = call(server, "ask_documents", {"question": "Where does <PERSON_1> work?", "k": 2})
    data = r.structured_content

    assert not r.is_error and data["model"] == "echo"
    assert "Jane Doe" in llm.prompts[0]  # the local model read the real text and real name
    for secret in ("Jane Doe", "Acme Corp", "jane.doe@example.com"):
        assert secret not in data["answer"] and secret not in data["question_as_sent"]
    assert "<PERSON_1>" in data["answer"]  # same placeholder as in earlier results
    assert [c["number"] for c in data["citations"]] == [1]  # [9] named no passage: dropped
    assert data["citations"][0]["source"] == "cv.pdf"


def test_ask_documents_explains_a_missing_model(env):
    state, pdf = env

    def missing():
        raise OSError("Model 'Qwen/x' is not downloaded yet")

    state._get_llm = missing
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})

    r = call(server, "ask_documents", {"question": "Where?"})

    assert r.is_error and "not downloaded" in r.content[0].text


def test_busy_index_is_a_clear_tool_error(env, monkeypatch):
    import mcp_rag.retrieval.vector_store as vs

    state, pdf = env
    server = build_server(state)
    call(server, "index_document", {"path": str(pdf)})
    monkeypatch.setattr(vs, "LOCK_WAIT_SECONDS", 0.3)

    with vs.open_store(state.store_path):  # e.g. `mcp-rag index` running in a terminal
        r = call(server, "search_documents", {"question": "Where?"})

    assert r.is_error and "in use by another mcp-rag process" in r.content[0].text


def test_personal_file_names_are_masked_everywhere(env, tmp_path):
    state, pdf = env
    named = pdf.parent / "Jane_Doe_CV.pdf"
    named.write_bytes(pdf.read_bytes())
    server = build_server(state)
    call(server, "index_document", {"path": str(named)})

    found = call(server, "search_documents", {"question": "Where does she work?", "k": 1}).structured_content
    listed = call(server, "list_documents").structured_content["documents"]
    meta = call(server, "get_document_metadata", {"source": listed[0]["source"]})

    shown = found["passages"][0]["source"]
    assert shown.startswith("<PERSON_1>") and shown.endswith(".pdf") and "Jane" not in shown
    assert [d["source"] for d in listed] == [shown]  # same name everywhere
    assert not meta.is_error and meta.structured_content["pages"] == [1, 2]
