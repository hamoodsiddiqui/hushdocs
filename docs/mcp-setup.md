# Using MCP-RAG from Claude Code, Cursor and other MCP clients

## 1. Install and index

```
conda activate rag-private          # or your own environment
pip install -e .                    # adds the `mcp-rag` command
mcp-rag index ~/docs/*.pdf          # embed and save (slow, once)
```

The first run downloads the models once:
`HF_HUB_OFFLINE=0 mcp-rag index some.pdf`. After that everything runs
offline.

## 2. Add the server

**Claude Code** (from the folder that holds your documents):
```
claude mcp add mcp-rag -- mcp-rag serve --store /absolute/path/to/data/index/qdrant
```

**Cursor** (`~/.cursor/mcp.json`) or any client with a JSON config:
```json
{
  "mcpServers": {
    "mcp-rag": {
      "command": "/absolute/path/to/env/bin/mcp-rag",
      "args": ["serve", "--store", "/absolute/path/to/data/index/qdrant"],
      "env": { "MCP_RAG_ALLOWED_DIRS": "/home/you/docs" }
    }
  }
}
```
Use absolute paths: clients start the server from their own folder.

## 3. Tools the agent gets

| Tool | What it does |
|---|---|
| `search_documents(question, k=5, keep=[])` | Best passages, **masked**, with file and page |
| `list_documents()` | Indexed files, chunk and page counts |
| `get_document_metadata(source)` | One file's counts |
| `index_document(path, overwrite=false)` | Index a PDF inside `MCP_RAG_ALLOWED_DIRS` (default: the server's start folder). Asks before replacing, if the client supports elicitation |

## 4. Privacy in practice

- Results are masked before they leave your machine: `<PERSON_1>`,
  `<EMAIL_ADDRESS_1>`, ... The same value keeps the same placeholder for
  the whole session.
- Your always-mask terms go in `~/.config/mcp-rag/mask.toml` (see
  `mask.example.toml`), **never in the chat**: anything you type there
  has already reached the LLM.
- Telling the agent "Chris Voss is fine to show" is safe: it passes
  `keep=["Chris Voss"]`.
- Real names back in an answer, on your machine:
  `mcp-rag restore "<paste the answer>"`. Delete saved mappings:
  `mcp-rag forget` (they also expire after 24 hours).

Details and limits: `docs/privacy.md`.
