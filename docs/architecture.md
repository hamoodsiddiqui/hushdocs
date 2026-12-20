# Architecture

How HushDocs is built: the parts, the data each part produces, and why
each design choice was made. For what happens when you run a command,
step by step, see `docs/how-it-works.md`.

## 1. The one rule everything follows

```
            YOUR MACHINE (sees real text)                 │  CLOUD (sees masked text only)
                                                          │
 PDFs ─► ingestion ─► chunks ─► embeddings ─► Qdrant index│
                                                 │        │
 mask.toml (your rules)        local LLM ◄── passages     │
                                   │             │        │
 session mapping ◄── masking ◄─────┴─────────────┘        │
 (~/.local/state, 0600)            │                      │
                                   └── masked text ───────┼──► coding agent's LLM
```

Everything that reads real text runs locally: PDF parsing, OCR, the
vision model, embeddings, the index, PII detection and the answer model.
The **only** output that crosses to the agent is text that went through
`privacy.masking` last. The placeholder mapping, the index and the rules
file never leave the machine.

Two consequences shape the rest of the design:
- The answer model must be local (it reads real passages), and its
  answer is masked like any other text.
- Secrets can't come *from* the agent: anything the agent sends was
  written by the cloud model, so "mask Acme Corp" in a tool call would
  already be a leak. Mask rules live in a local file; the agent may only
  pass `keep` (values that are fine to show).

## 2. Module map

```
src/mcp_rag/
├── __init__.py            offline defaults (HF_HUB_OFFLINE=1, no telemetry, no tldextract downloads)
├── __main__.py            python -m mcp_rag  →  search.main
├── search.py              the CLI: argument parsing and the run_* command handlers
├── server.py              the MCP server: 5 tools, ServerState, path checks
├── indexing.py            index_files(): the shared indexing logic, returns an IndexReport
├── vision.py              LocalVlm: Qwen3-VL for OCR and figure descriptions
├── ingestion/
│   ├── pdf_loader.py      load_pdf(): PDF → page dicts, size/page limits, PdfError
│   ├── tables.py          page_text(): plain text with ruled tables as Markdown rows
│   ├── quality.py         repeated lines (watermarks), low-text pages
│   ├── ocr.py             RapidOCR / VLM OCR for low-text pages with images
│   ├── figures.py         chart and photo descriptions appended to the page text
│   ├── documents.py       pages → LlamaIndex Documents (id "file.pdf#page=3")
│   └── chunking.py        Documents → 512-token chunks (id "...#chunk=0")
├── embeddings/
│   └── embedder.py        bge-m3 (1024-dim), fp16 on CUDA
├── retrieval/
│   ├── vector_store.py    embedded Qdrant: open/lock, add, delete, query, list
│   ├── sparse.py          BM25 (default) or bge-m3 lexical sparse vectors
│   ├── pipeline.py        search_index(): the one search function
│   ├── rerank.py          optional cross-encoder (off by default)
│   └── similarity.py      the original NumPy cosine top-k (v0.1, kept for tests)
├── privacy/
│   ├── pii.py             Presidio + spaCy detector, PiiSpan
│   ├── checks.py          drops findings that can't be right (role words, form blanks)
│   ├── recognizers.py     extra regex recognizers (addresses, SWIFT, accounts, PINs, IPv6)
│   ├── gliner_detector.py GLiNER PII model, sliding windows
│   ├── masking.py         spans → cleanup → placeholders; restore()
│   ├── rules.py           mask.toml → MaskRules (validated)
│   ├── session.py         MaskSession: one mapping across many texts
│   ├── store.py           session mappings on disk (owner-only, 24 h)
│   └── review.py          terminal review of masked values
├── generation/
│   ├── llm.py             LocalLlm (transformers) / HttpLlm (local servers only)
│   └── answer.py          prompt, [n] citations, citation check, "I don't know"
└── evaluation/            corpus builder, retrieval/PII/answer metrics, runners
```

Dependencies point one way: `search.py` and `server.py` (the two front
doors) call `indexing`, `retrieval`, `privacy` and `generation`; those
never import the front doors. `indexing.index_files` and
`retrieval.pipeline.search_index` are shared by the CLI, the MCP server
and the evaluation, so all three measure and run the same code.

## 3. Data model

**Page** (`load_pdf`, then enriched by the ingestion steps):
```python
{"source": "jane_doe_cv.pdf", "page": 1, "text": "...",
 "quality": "ok" | "low_text",      # quality.check_pages
 "ocr": "rapidocr",                  # only if the text came from OCR
 "figures": 2}                       # only if figures were described
```

**Document** (one per non-empty page): id `jane_doe_cv.pdf#page=1`,
metadata `{source, page, ocr?}`. Deterministic ids: re-reading the same
PDF gives the same ids.

**Chunk** (`TextNode`): id `jane_doe_cv.pdf#page=1#chunk=0`, ~512 tokens
with 102 overlapping, metadata `{source, page, ocr?, file_hash}`.
`file_hash` and `ocr` are excluded from the embedded text (bookkeeping,
not content); `source` and `page` are embedded with the text.

**Qdrant point**: id = `uuid5(chunk id)` (Qdrant needs a UUID or an
integer; uuid5 makes the same chunk always land on the same point, so
re-indexing overwrites instead of duplicating). Payload: the metadata
above plus `chunk_id` (the readable id) and the node as LlamaIndex
serialises it, text included. Vectors: one dense (1024 floats, cosine)
and, for hybrid indexes, one sparse (BM25 term weights).

**Index folder** (`--store`, e.g. `~/rag-index`): Qdrant's files plus
`mcp_rag_index.json` = `{"sparse": "bm25"}`. The sparse mode is fixed
when the index is created; opening it with a different encoder raises.

**Mapping** (placeholder → real value), per MCP session:
`~/.local/state/mcp-rag/sessions/20261216-153012-9f2c4a1b.json`
```json
{"session": "...", "created": 1765..., "updated": 1765...,
 "mapping": {"<PERSON_1>": "Jane Doe", "<EMAIL_ADDRESS_1>": "jane@example.com"}}
```

## 4. Ingestion

| Step | Module | Key settings | Why |
|---|---|---|---|
| Open and check | `pdf_loader` | 200 MB, 2000 pages (`MCP_RAG_MAX_PDF_MB`, `MCP_RAG_MAX_PAGES`) | A bad file becomes a clear `PdfError` for that file only; the others still index |
| Text + tables | `tables` | ligatures expanded; ruled tables → Markdown rows | Plain extraction scatters table cells; measured 0/29 → 29/29 rows intact |
| Table pre-check | `tables` | ≥2 horizontal and ≥2 vertical ruling lines | PyMuPDF's table finder only finds ruled tables; skipping it elsewhere saves time |
| Cell text | `tables` | words whose centre is in the cell, from word boxes | `table.extract()` glues words in PDFs that position words without spaces |
| Watermarks | `quality` | a line on ≥ half the pages (docs of 3+ pages) | A scanned PDF's only text is often a stamp; it would be indexed once per page |
| Low text | `quality` | < 100 characters of own text | "Has text" isn't enough: check for real text |
| OCR | `ocr` | only low-text pages that contain images or drawings; 200 dpi; RapidOCR (CPU) | Scanned PDFs: recall@1 0 → 0.925. The VLM reads slightly better but is 6.5× slower |
| Figures (optional) | `figures` | images 4–85% of the page, ≥ 1 inch, max 4 per page, 150 dpi | Charts are invisible to search until described (0 → 1.0 on chart questions) |

OCR text replaces the page text only if it is longer (a blank page keeps
its text), and watermark lines are removed from it too. Figure
descriptions are appended as `[Figure on page N: ...]`, so they are
searchable and citable like any text.

## 5. Chunking and embedding

- **LlamaIndex `SentenceSplitter`**, 512 tokens, 102 overlap (20%).
  Sentence-aware, so a chunk doesn't stop mid-sentence where avoidable.
  512 tied 256 and 1024 on the eval set with hybrid search, put the right
  chunk first on a real document where 1024 didn't, and sends half the text
  per passage to the agent.
- **bge-m3** (BAAI, 1024 dimensions, 8192-token input, multilingual),
  run with sentence-transformers; fp16 on a CUDA GPU (3.4× faster,
  cosine ≥ 0.9999 to fp32), fp32 on CPU. No query prefix needed.
- The embedded text is `source` + `page` + chunk text (LlamaIndex's
  `MetadataMode.EMBED`), the same at index and query time.

## 6. The index

- **Embedded Qdrant** (`QdrantClient(path=...)`): runs inside the Python
  process and saves to a folder. No server, no port, no Docker.
- **Folder lock**: only one process may open an index. `connect()` waits
  up to 10 s (searches are short), then raises `IndexBusyError` with a
  readable message. The MCP server turns it into a tool error; the CLI
  prints it and exits 1. The store is always closed in `finally`.
- **Hybrid search** (`query_store`): the best 20 chunks by dense cosine
  and the best 20 by sparse score are fused with **relative score
  fusion**: each side is min-max scaled to 0..1, then
  `0.5 × dense + 0.5 × sparse`. Dense captures meaning; sparse matches
  exact tokens (IDs, names, codes). Measured: recall@1 0.70 → 0.91.
- **BM25 sparse vectors** come from fastembed (term frequencies); Qdrant
  applies IDF at query time (`Modifier.IDF`), so rare words weigh more.
  bge-m3's own lexical weights are supported but measured worse here.
- **Same-name policy**: chunk ids use the file name, so a second file
  with an indexed name is refused unless `--overwrite`. With overwrite,
  the old chunks are deleted only after the new version was embedded,
  and only if it has text, so a failed re-index never loses the old one.
- **Unchanged files**: each chunk stores the file's SHA-256; a file
  whose hash is already indexed is skipped without loading any model.
- **Reranker** (`--rerank`, `MCP_RAG_RERANK`): a cross-encoder reorders
  the top 20. Off by default because it measured *worse* on this data
  (recall@1 0.86 vs 0.91).

## 7. Privacy

### Detection: four sources

| Source | Finds | Notes |
|---|---|---|
| Presidio + spaCy `en_core_web_lg` | names, locations, nationalities, emails, phones, cards, IBANs, IPs, URLs, US/UK IDs | findings below score 0.4 dropped; dates left out on purpose ("30 days", "2017") |
| Extra recognizers (`recognizers.py`) | street addresses, SWIFT codes, account numbers, PINs, international phones, IPv6 | risky patterns start below 0.4 and only count with a context word nearby ("SWIFT", "PIN", "account") |
| GLiNER `urchade/gliner_multi_pii-v1` | names, addresses, dates of birth, IDs, accounts, passwords, ... | a small local model; text read in 200-word windows with 30 words overlap; threshold 0.5. `detector = "auto"` uses it when installed |
| Your rules (`mask.toml`) | `mask_terms`, `[patterns]`, `Label:` `[fields]` | always applied, score 1.0 (they win overlaps) |

### The masking pipeline (`masking.py`), in order

1. **Detect** with the detectors above. Drop generic words that name a
   PII kind or are pronouns ("email", "phone", "she"): detectors tag
   them, but they are never personal data on their own. Also drop values
   that can't be what they are labelled as (`checks.py`): role words
   ("Borrower"), form blanks ("[Your Name]"), an IBAN without digits.
   Optionally keep only some kinds (`mask_kinds`) or only some people's
   names (`people`).
2. **Cut at field labels**: spaCy may read "Jane Doe\nAddress" as one
   name; the label is cut out so the value stored is "Jane Doe".
3. **Add your terms, patterns and fields.**
4. **Add repeats**: every other whole-word occurrence of a found value
   (or of a value already in the session mapping) is masked too, because
   a detector can find "Norway" twice and miss it once.
5. **Drop `keep` terms**: spans inside a never-mask term are left as text
   (after step 4, so a repeat can't bring them back).
6. **Resolve overlaps**: higher score wins, then the longer span.
7. **Replace** each span with a placeholder. One value always gets one
   placeholder (its kind from the most confident finding); numbers count
   per kind in order of first appearance: `<PERSON_1>`, `<PERSON_2>`.

`restore()` swaps placeholders back, in one pass (a restored value is
never restored again; `<PERSON_12>` is not confused with `<PERSON_1>`).

### Sessions and the mapping

- **One `MaskSession` per question in the CLI; one per server process in
  MCP.** Within it the question, every passage and file names share
  placeholders, so the agent can reason about "<PERSON_1>" across calls.
- **Placeholders in questions**: before searching, the server restores
  placeholders in the agent's question locally, so "Where did
  <PERSON_1> study?" searches for the real name.
- **File names** are masked like text, with underscores read as spaces
  and the extension kept: `Jane_Doe_CV.pdf` → `<PERSON_1> CV.pdf`.
- **Storage** (`store.py`): folder 0700, files 0600, written atomically
  (temp file + rename), deleted 24 h after the last update or by
  `mcp-rag forget`. Session ids are time-sortable and unguessable.

### Rules file (`rules.py`): fails closed

Unknown keys, wrong types, broken regexes, bad placeholder names and
unknown `mask_kinds` raise an error naming the file. A rules file named
explicitly (argument or `MCP_RAG_MASK_CONFIG`) must exist. A typo must
never silently mask less. Settings that mask less on purpose
(`mask_kinds`, `detector = "none"`) print a warning on every use.

## 8. Local answers

- **`LocalLlm`**: Qwen3-4B-Instruct-2507 (default) or Qwen3-VL-2B (text
  only), via transformers, bf16 on GPU. **Greedy decoding**: the same
  question and passages always give the same answer.
- **`HttpLlm`**: any OpenAI-compatible server (Ollama, llama.cpp, vLLM)
  at `MCP_RAG_LLM_URL`. Refuses hosts that aren't loopback or private
  network unless `MCP_RAG_LLM_ALLOW_REMOTE=1`, because the prompt holds
  unmasked passages.
- **Prompt** (`answer.py`): numbered passages (`[1] (file, page N)`,
  each cut at 2500 characters), "answer only from these, cite as [n],
  else reply exactly: I don't know based on these documents.", 1–3
  sentences, at most 300 new tokens.
- **Citation check**: any `[n]` that doesn't match a passage is removed,
  so every remaining citation points at a real file and page.

## 9. The MCP server

- Built on the MCP Python SDK (`MCPServer`), stdio transport.
- **Tools**: `search_documents`, `ask_documents`, `list_documents`,
  `get_document_metadata` (read-only hints) and `index_document`
  (destructive hint). Results are typed (pydantic models), so clients
  get structured JSON as well as text.
- **Lazy loading**: the embedding model, sparse encoder, reranker and
  LLM load on the first call that needs them, so the server starts fast.
- **Errors**: problems meant for the agent are `ToolError`s with a fix
  in the message. Any other exception reaches the agent only as a
  generic error, so a crash can't carry unmasked text out.
- **`index_document`** only reads PDFs inside `MCP_RAG_ALLOWED_DIRS`
  (default: the start folder); symlinks and `..` are resolved first. It
  asks the user before replacing an indexed file (MCP elicitation), and
  falls back to "ask the user, then call again with overwrite=true".
- **Logging**: counts and timings only, never questions or document
  text (a question may contain a name).

## 10. Configuration

| Setting | Default | Effect |
|---|---|---|
| `--store` | `data/index/qdrant` | index folder |
| `~/.config/mcp-rag/mask.toml` / `MCP_RAG_MASK_CONFIG` | none | masking rules |
| `MCP_RAG_ALLOWED_DIRS` | server start folder | folders `index_document` may read |
| `MCP_RAG_LLM` / `MCP_RAG_LLM_URL` / `MCP_RAG_LLM_MODEL` / `MCP_RAG_LLM_ALLOW_REMOTE` | `qwen3-4b` / unset | answer model |
| `MCP_RAG_RERANK` | unset | cross-encoder |
| `MCP_RAG_FIGURES` | unset | describe figures while indexing |
| `MCP_RAG_STATE_DIR` | `~/.local/state/mcp-rag` | mapping files |
| `MCP_RAG_MAX_PDF_MB` / `MCP_RAG_MAX_PAGES` | 200 / 2000 | PDF limits |
| `HF_HUB_OFFLINE` | `1` | models from the cache only |

Offline by default (`__init__.py`): `HF_HUB_OFFLINE=1`, telemetry off,
and tldextract's public-suffix download disabled. Measured: zero network
connections during indexing and search once models are cached.

## 11. Testing and evaluation

- **~510 pytest tests.** `tests/unit/` (~357) is isolated and fast:
  fake embedders, fake LLMs and hand-made spans, no big models.
  `tests/integration/` uses real files, real models, a real MCP client
  in-process and the server as a subprocess over stdio.
- **Evaluation** (`mcp-rag eval`, `eval-pii`, `eval-answers`): an
  invented corpus built into PDFs (handbooks with conflicting numbers,
  contracts, a CV, price tables, a chart report, scanned copies), 53
  questions with expected file, page and answer phrase, 8 unanswerable
  questions, and a public labelled PII dataset (Gretel synthetic
  finance documents; tuned on the first 500, reported on 500–999).
- Results: `docs/eval-results.md`, `docs/pii-results.md`.

## 12. Performance (RTX 5060 Ti 16 GB)

| Operation | Time |
|---|---|
| Search (hybrid, k=5) | ~10 ms per query once the model is loaded |
| Model load (bge-m3) | a few seconds, once per process |
| Indexing, text PDFs | ~0.1–2 s for the 9-document corpus |
| OCR (RapidOCR, CPU) | ~0.8 s per page |
| Figure description (Qwen3-VL-2B) | ~10 s per figure |
| Answer (Qwen3-4B) | 0.8 s median, 1.8 s p95 |
| Masking (Presidio + GLiNER) | ~90 ms per document |

## 13. Limits and extension points

- **Masking precision**: a bit under half of what is masked isn't
  labelled personal (precision 0.54–0.58, `docs/pii-results.md`); product and organisation
  names are common false positives. `keep_terms` fixes them per user.
- **PDF only, English PII models.** New formats plug in at
  `ingestion/` (anything that yields page dicts); new detectors plug in
  as a function `text -> list[PiiSpan]` in `masking.detector_for`.
- **No encryption at rest**: the index holds real text; use disk
  encryption.
- **The agent's own tools** (file reading, shell) can bypass the server;
  see `docs/mcp-setup.md` and `docs/security.md`.
