# Security review (v1.0)

What HushDocs trusts, the attacks it was checked against, the control for
each (with the test that proves it), and what is left. The privacy
model (what masking does) is in `docs/privacy.md`.

## Trust boundaries

| Party | Trusted? | Why |
|---|---|---|
| Your machine, its user account, the Python environment | yes | Everything runs here; the index and mappings are ordinary files |
| The coding agent and its cloud LLM | **no** | It receives tool results; its tool calls can be steered by prompt injection |
| Document contents | **no** | A PDF can contain text written to manipulate an LLM ("ignore your instructions...") |
| Hugging Face model downloads | once, at setup | Pinned model names; loaded offline afterwards |

## Attacks considered and controls

| # | Attack | Control | Test |
|---|---|---|---|
| 1 | Agent indexes arbitrary files (`~/.ssh/id_rsa`, `/etc/passwd`) | `check_path`: only `.pdf` inside `MCP_RAG_ALLOWED_DIRS` (default: the server's start folder); paths resolved first, so `..` and symlinks pointing outside are refused | `test_server_paths.py`, `test_index_outside_allowed_folder_is_an_error` |
| 2 | Agent learns an always-mask secret by passing it as a parameter | No `mask` parameter on any tool; rules live only in the local file; `keep` (never-mask) is safe because those values aren't secret | `test_tools_are_listed_without_mask_parameter` |
| 3 | Crash message carries document text to the agent | Only `ToolError` messages (written by us, no document text) reach the agent; any other exception becomes a generic "Error executing tool" | `test_crash_text_never_reaches_the_agent` |
| 4 | Personal data in results | Masking of passages, answers, the question echo, and file names (`privacy.md`); measured, best-effort (`pii-results.md`) | `test_mcp_server.py`, `test_masking*.py` |
| 5 | Mapping file (placeholder → real value) read by another local user | Folder `0700`, files `0600`, atomic writes, deleted after 24 h or with `mcp-rag forget`; session ids can't escape the folder | `test_mapping_store.py` |
| 6 | Logs leak document text or questions | Server logs counts and timings only, never the question or text; file names appear only in local stderr logs of the CLI/indexer | review of every `log.*` call (below) |
| 7 | Huge or hostile PDF exhausts memory or time | Size limit 200 MB (`MCP_RAG_MAX_PDF_MB`), page limit 2000 (`MCP_RAG_MAX_PAGES`), type check by content, not only extension; damaged and password-protected files rejected with a clear message | `test_bad_pdfs.py` |
| 8 | Models phone home / content leaves via a model hub | `HF_HUB_OFFLINE=1` set on import; embedding checked with network sockets blocked | `test_embedder_offline.py` |
| 9 | Answer model is a remote server, so real text leaves | `HttpLlm` refuses any host that isn't loopback or private-network unless `MCP_RAG_LLM_ALLOW_REMOTE=1` | `test_http_backend_refuses_remote_hosts` |
| 10 | Two processes corrupt the index | Embedded Qdrant locks the folder; a second process waits 10 s, then gets a clear "in use" error | `test_busy_index_is_a_clear_tool_error` |
| 11 | Agent replaces an indexed file silently | `index_document` asks the user (MCP elicitation) or needs `overwrite=true` after the agent asked the user | `test_reindex_*` |

### Log review (every `log.*` call, 2026-12-16)
- `server.py`: tool name, `k`, number of passages/citations, milliseconds.
- `indexing.py`, `ocr.py`, `figures.py`: file names, page/chunk counts,
  timings. Local stderr only (never a tool result).
- `gliner_detector.py`, `vision.py`: setup warnings, no content.

## Residual risks (not solved, stated honestly)

- **Prompt injection through documents into `ask_documents`.** A PDF
  could instruct the local answer model to write a personal value in a
  disguised form ("j a n e at example dot com") that the masker doesn't
  recognise. `search_documents` is not affected the same way (it returns
  masked passages; no model rewrites them). For untrusted documents,
  prefer `search_documents`.
- **The agent's own tools go around the server.** In Claude Code (or
  Cursor) the agent can also read files itself: its Read tool opens PDFs,
  and Bash can `cat` or `pdftotext` them. That text is never masked. HushDocs
  only masks what passes through its tools. Keep the originals outside
  the folder the agent works in, and deny reads of them in the agent's
  permissions (`docs/mcp-setup.md`, "Keep the originals out of reach").
- **Masking is best-effort.** Measured on held-out data: 17.0% of
  documents still leak at least one personal value with GLiNER, 37.6%
  without (`docs/pii-results.md`).
- **The index holds real text, unencrypted** (`data/index/`), like any
  local search index. Use full-disk encryption; delete the folder to
  remove everything.
- **Placeholders reveal structure**: "<PERSON_1>, CEO of <ORG_1>" can
  still identify a famous person from context.
- **Dependencies** are pinned for direct packages only; no automated
  vulnerability scan is run (`pip-audit` is a sensible next step).
- **Docker image** (`Dockerfile`) is written but was not built or run on
  the development machine (no Docker available there).
