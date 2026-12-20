# How it works: from input to output, command by command

What happens inside each command, in order: the function that does each
step and what the data looks like after it. The examples use the
invented CV in `eval/corpus/` (Jane Doe). For the design behind each
part, see `docs/architecture.md`; for the commands themselves,
`docs/running.md`.

Before any command runs, `mcp_rag/__init__.py` sets the offline
defaults (`HF_HUB_OFFLINE=1`, telemetry off), so nothing contacts the
network unless you put `HF_HUB_OFFLINE=0` in front.

---

## 1. `mcp-rag index ~/rag-docs --store ~/rag-index`

**Input:** a folder (or files). **Output:** chunks with vectors in the
Qdrant folder, and a printed report.

| # | Step | Function | Data after the step |
|---|---|---|---|
| 1 | Folder → PDF list | `indexing.expand_pdfs` | `[~/rag-docs/jane_doe_cv.pdf, ...]`, sorted, subfolders included |
| 2 | Checks before any model loads | `index_files` | missing file → error; same name twice → stop; **same SHA-256 as indexed → "unchanged", skipped**; name already indexed → refused unless `--overwrite` |
| 3 | Read each page | `pdf_loader.load_pdf` → `tables.page_text` | `[{"source": "jane_doe_cv.pdf", "page": 1, "text": "Jane Doe\nDate of birth: ...\n| Skill | Years |\n|---|---|\n| Python | 5 |"}, ...]`. A damaged, locked or oversized file → listed under "Skipped", the rest continue |
| 4 | Find watermarks and empty pages | `quality.repeated_lines`, `check_pages`, `needs_ocr` | each page gets `"quality": "ok"` or `"low_text"`; watermark-only pages emptied |
| 5 | OCR low-text pages with images | `ocr.ocr_candidates` → `ocr_pages` → `apply_ocr` | scanned page text replaced by OCR text, marked `"ocr": "rapidocr"` |
| 6 | (optional `--figures`) describe charts | `figures.describe_figures` | page text + `[Figure on page 2: bar chart of revenue by quarter: Q1 120, ...]` |
| 7 | Pages → Documents | `documents.pages_to_documents` | one Document per non-empty page, id `jane_doe_cv.pdf#page=1`, metadata `{source, page}` |
| 8 | Documents → chunks | `chunking.chunk_documents` | TextNodes of ~512 tokens, 102 overlapping, id `jane_doe_cv.pdf#page=1#chunk=0`; `file_hash` added to metadata |
| 9 | Load the model (only now) | `embedder.get_embed_model` | bge-m3 on GPU (fp16) or CPU |
| 10 | Dense vectors | `embedder.embed_chunks` | each chunk gets 1024 floats, from "source + page + text" |
| 11 | Sparse vectors | `sparse.make_sparse("bm25")` | BM25 term weights per chunk (computed as Qdrant writes) |
| 12 | Open the index | `vector_store.open_store` | folder lock taken (waits up to 10 s if busy); `mcp_rag_index.json` = `{"sparse": "bm25"}` written for a new index |
| 13 | Replace old version (`--overwrite`) | `delete_source` | old chunks of that file deleted, only now that the new ones exist |
| 14 | Write | `add_chunks` → `to_qdrant_nodes` | points with id `uuid5(chunk id)`, payload `{source, page, chunk_id, file_hash, text...}`, dense + sparse vectors |
| 15 | Report | `run_index` prints the `IndexReport` | `Indexed 24 chunks from 9 file(s) into ~/rag-index`, plus OCR pages, skipped files, low-text pages |

**Nothing is masked here**: the index is local and holds real text.
Masking happens when text is about to leave.

---

## 2. `mcp-rag search "Where does Jane work?" --store ~/rag-index`

**Input:** a question. **Output:** the k best passages (real text, your
terminal only).

| # | Step | Function | Data |
|---|---|---|---|
| 1 | Check the index exists | `run_search` | no folder → "No index at ...", exit 1 (before loading any model) |
| 2 | Load model + sparse encoder | `get_embed_model`, `make_sparse(index_sparse_kind(store))` | the index's own mode (bm25) |
| 3 | Question → vectors | `model.get_query_embedding`, BM25 query encoder | 1024 floats + sparse weights for "where, does, jane, work" |
| 4 | Two searches | `vector_store.query_store` (hybrid) | best 20 chunks by cosine, best 20 by BM25 |
| 5 | Fuse | relative score fusion | each list scaled to 0..1; `0.5 × dense + 0.5 × sparse`; top k (default 5) |
| 6 | (optional `--rerank`) | `rerank.Reranker.rerank` | the 20 candidates re-scored by a cross-encoder, top k kept |
| 7 | Print | `format_hit` | `1. [1.000] jane_doe_cv.pdf p.1: Jane Doe Date of birth: ...` (first 120 characters; `--full` for all) |

`search` finds passages. It doesn't write an answer: that's `ask`.

---

## 3. `mcp-rag search "..." --masked`

Steps 1–6 as above, with the **real** question (searching runs
locally). Then:

| # | Step | Function | Data |
|---|---|---|---|
| 7 | Load rules | `rules.load_rules` | `~/.config/mcp-rag/mask.toml` (or none), plus `--mask` / `--keep` |
| 8 | Mask question | `MaskSession.mask` → `masking.mask` | `Where does <PERSON_1> work?` |
| 9 | Mask each passage, same session | `mask_hits` | `<PERSON_2> Date of birth: <DATE_OF_BIRTH_1> Email: <EMAIL_ADDRESS_1>` |
| 10 | (optional `--review`) | `review.review` | you pick values to send as is, or add terms; everything is masked again |
| 11 | Print | | `Question as sent: ...` then the masked passages; `--show-hidden` adds the placeholder → value table |

Inside `masking.mask`, for each text:
```
detectors (Presidio + GLiNER)  ->  drop generic words ("email", "she") and impossible values ("Borrower", an IBAN without digits), keep mask_kinds
  -> cut field labels out of findings  -> + your terms, patterns, "Label:" fields
  -> + every repeat of a known value   -> - spans inside keep terms
  -> resolve overlaps (score, then length)  -> one placeholder per value
```
"Jane" and "Jane Doe" are different strings, so they get different
placeholders (`<PERSON_1>`, `<PERSON_2>`); the same string always gets
the same one.

---

## 4. `mcp-rag ask "What is Jane's email?" --store ~/rag-index`

| # | Step | Function | Data |
|---|---|---|---|
| 1–5 | Search as in §2 | `search_index` | 5 real passages |
| 6 | Build the prompt | `answer.build_messages` | system rules + `[1] (jane_doe_cv.pdf, page 1)\n<text>` ... + the question |
| 7 | Generate locally | `llm.LocalLlm.chat` (Qwen3-4B, greedy, ≤ 300 tokens) | `Jane's email is jane.doe@example.com [1].` |
| 8 | Check citations | `answer_question` | `[n]` that match no passage are removed; `[1]` → `jane_doe_cv.pdf, page 1` |
| 9 | Print | `run_ask` | the answer, then `Sources: [1] jane_doe_cv.pdf, page 1` (`--show-passages` adds the passages) |

Not masked: it is your own terminal. If the passages don't contain the
answer, the model is told to reply exactly "I don't know based on these
documents."

---

## 5. `mcp-rag mask --pdf cv.pdf`

`load_pdf` → for each page `MaskSession.mask` (one session for the
whole file) → prints "What would be sent" and, separately, "What was
hidden". Nothing is indexed or sent. `--review` lets you change it.

---

## 6. `mcp-rag serve`: the MCP server

Started by the agent (Claude Code, Cursor) as a subprocess; it talks
JSON-RPC over stdin/stdout.

| # | Step | What happens |
|---|---|---|
| 1 | Start | `load_rules` (a rule that masks less prints a warning to stderr), `ServerState` created: index path, rules, a new session id, an empty mapping. No model loaded yet |
| 2 | Handshake | the client lists the 5 tools and reads the server's instructions ("results are masked, use placeholders as is, never guess them") |
| 3 | Tool calls | see below; each returns typed JSON |
| 4 | End | the process exits with the agent; the mapping file stays for `restore` until it expires (24 h) |

### `search_documents(question, k=5, keep=[])`

```
agent's question "Where did <PERSON_1> study?"
  1. k checked (1..20), index exists?
  2. session = this server's mapping + keep
  3. restore placeholders locally        -> "Where did Jane Doe study?"
  4. hybrid search (as in §2)            -> 5 real passages (embedding model loaded on the first call)
  5. mask each passage + its file name   -> "<PERSON_1> studied ...", "Jane_Doe_CV.pdf" -> "<PERSON_1> CV.pdf"
  6. mask the question for the record    -> question_as_sent
  7. save the grown mapping              -> ~/.local/state/mcp-rag/sessions/<id>.json (0600)
returns {question_as_sent, passages: [{rank, source, page, score, text}], note}
```
The same person is `<PERSON_1>` in every call of the session, so the
agent can ask follow-ups with placeholders.

### `ask_documents(question, k=5, keep=[])`

Steps 1–4 as above, then the local LLM writes the answer from the
**real** passages (as in §4), and only then: answer masked, citation
file names masked, mapping saved. Returns `{question_as_sent, answer,
citations: [{number, source, page}], model, note}`. A missing model
gives a tool error that says how to download it.

### `list_documents()` / `get_document_metadata(source)`

Reads only the payload (`source`, `page`) with Qdrant's scroll: no text,
no vectors, no model. File names are masked like text; `get_document_
metadata` accepts the masked or the real name.

### `index_document(path, overwrite=false)`

```
  1. check_path: resolve symlinks and "..", must be inside MCP_RAG_ALLOWED_DIRS, must be .pdf
  2. already indexed with different content?  -> ask the user (elicitation): "Replace it?"
        client can't ask                      -> returns "already_indexed: ask the user, then overwrite=true"
  3. index_files (as in §1)                   -> status indexed | replaced | unchanged | no_text
```

### When something goes wrong

- Index busy (e.g. you run `mcp-rag index` meanwhile): the call waits up
  to 10 s, then returns "The index at ... is in use by another mcp-rag
  process".
- Any unexpected error reaches the agent only as a generic error; its
  details stay in the server log (which never contains document text).

---

## 7. `mcp-rag restore "<answer>"` and `mcp-rag forget`

- `restore`: loads the newest live session file (or `--session`),
  replaces every placeholder with its value, prints it. Local only.
- `forget`: deletes one or all session files. They are also deleted
  automatically 24 hours after the last use.

---

## 8. The evaluation commands

| Command | Input | What it does | Output |
|---|---|---|---|
| `mcp-rag eval` | `eval/corpus/*.md`, `eval/questions.jsonl` | builds the PDFs, indexes them in a temporary folder per setting, runs every question | recall@1/3/5, MRR, timings per setting |
| `mcp-rag eval-pii` | Gretel synthetic PII dataset (downloaded once) | masks each document with each detector, compares with the labels | recall, precision, share of documents that leak |
| `mcp-rag eval-answers` | corpus + `eval/answer_keys.jsonl` + `eval/unanswerable.jsonl` | asks every question to each local LLM | share correct, cited the right page, "don't know" when it should |

Measured numbers: `docs/eval-results.md`, `docs/pii-results.md`.
