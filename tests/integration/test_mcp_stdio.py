"""`python -m mcp_rag serve` as a real subprocess over stdio, like Claude
Code or Cursor would start it. Real embedding model and Presidio."""

import os
import sys

import anyio
import pymupdf
from mcp import Client, StdioServerParameters

from mcp_rag.search import main


def test_serve_over_stdio_end_to_end(tmp_path):
    pdf = tmp_path / "handbook.pdf"
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Invoices must be paid within 30 days.\nContact Jane Doe for payment questions.")
    d.save(pdf)
    store = tmp_path / "idx"
    assert main(["index", str(pdf), "--store", str(store)]) == 0

    rules = tmp_path / "mask.toml"
    rules.write_text("")  # no personal rules, but the real HOME (model cache)
    env = {**os.environ, "MCP_RAG_STATE_DIR": str(tmp_path / "state")}
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_rag", "serve", "--store", str(store), "--config", str(rules)],
        env=env,
        cwd=str(tmp_path),
    )

    async def go():
        async with Client(params) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            docs = await c.call_tool("list_documents", {})
            hits = await c.call_tool("search_documents", {"question": "When must invoices be paid?", "k": 1})
            return names, docs, hits

    names, docs, hits = anyio.run(go)

    assert "search_documents" in names
    assert docs.structured_content["documents"][0]["source"] == "handbook.pdf"
    passage = hits.structured_content["passages"][0]
    assert "30 days" in passage["text"] and "Jane Doe" not in passage["text"]
    assert "<PERSON_1>" in passage["text"]
