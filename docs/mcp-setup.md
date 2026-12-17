# Using MCP-RAG from Claude Code, Cursor and other MCP clients

## 1. Install and index

```
conda activate rag-private          # or your own environment
pip install -e .                    # adds the `mcp-rag` command
mcp-rag index ~/docs/               # a folder or PDF files: embed and save (slow, once)
```

The first run downloads the models once:
`HF_HUB_OFFLINE=0 mcp-rag index some.pdf`. After that everything runs
offline.

## 2. Add the server

**Claude Code** (once, from the project folder you'll work in; use the
full path of `mcp-rag`, from `which mcp-rag`, because Claude Code may not
have your conda environment active):
```
claude mcp add mcp-rag -e MCP_RAG_ALLOWED_DIRS=/absolute/path/to/docs \
  -- /absolute/path/to/env/bin/mcp-rag serve --store /absolute/path/to/index
```
Then start `claude` there and type `/mcp`: `mcp-rag` should be
"connected". `--scope user` makes it available in every project.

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

## 2b. Keep the originals out of reach

The server masks only what goes through its tools. A coding agent also
has its own file tools: Claude Code's Read tool opens PDFs, and Bash can
`cat` them, unmasked. So:

- Keep your documents in a folder the agent doesn't work in (not your
  project folder), and start the agent from somewhere else.
- Deny reads of that folder in the agent's settings. For Claude Code, in
  `~/.claude/settings.json` (all projects) or the project's
  `.claude/settings.json`:
  ```json
  { "permissions": { "deny": ["Read(~/private-docs/**)", "Bash(*private-docs*)"] } }
  ```
  `~/` means your home folder; `//` starts an absolute path.
- Bash rules match command text, so they are a speed bump, not a wall:
  separate folders are the real protection. Watch what the agent runs.

The index (`data/index/`) holds real text too: keep it out of reach the
same way, or under the same denied folder.

## 3. Tools the agent gets

| Tool | What it does |
|---|---|
| `search_documents(question, k=5, keep=[])` | Best passages, **masked**, with file and page |
| `ask_documents(question, k=5, keep=[])` | A short answer written by a **local** model from the real passages, then masked, with `[n]` citations (file, page). Says "I don't know" when the documents don't answer it |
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

- The agent may use placeholders in later questions ("Where did
  <PERSON_1> study?"): they are turned back into real values on your
  machine for the search, and never sent back unmasked.

Details and limits: `docs/privacy.md`.

## 5. Settings (environment variables in the `env` block)

| Variable | Default | What it does |
|---|---|---|
| `MCP_RAG_ALLOWED_DIRS` | server start folder | Folders `index_document` may read (`:`-separated) |
| `MCP_RAG_LLM` | `qwen3-4b` | Local answer model for `ask_documents` (`qwen3-4b`, `qwen3-vl-2b`); downloaded once (8 GB / 4 GB) |
| `MCP_RAG_LLM_URL` | unset | Use an OpenAI-compatible server instead (Ollama `http://localhost:11434`, llama.cpp, vLLM). Non-local hosts refused |
| `MCP_RAG_LLM_MODEL` | `default` | Model name sent to that server (e.g. `qwen3:4b`) |
| `MCP_RAG_LLM_ALLOW_REMOTE` | unset | `1` allows a non-local LLM server: **real document text leaves your machine** |
| `MCP_RAG_RERANK` | unset | `bge-v2-m3` or `minilm` cross-encoder (measured worse here: off) |
| `MCP_RAG_FIGURES` | unset | `qwen3-vl-2b`: describe charts when indexing (GPU) |
| `MCP_RAG_MASK_CONFIG` | `~/.config/mcp-rag/mask.toml` | Masking rules file |
| `MCP_RAG_STATE_DIR` | `~/.local/state/mcp-rag` | Where session mappings are saved (owner-only) |
| `HF_HUB_OFFLINE` | `1` | Models load from the local cache only; set `0` once to download |
