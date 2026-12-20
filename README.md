# HushDocs

**Private document search for coding agents.** Index your PDFs on your
own machine, then let Claude Code, Cursor or any MCP client search them
and ask questions about them. Personal data is masked before anything reaches
the agent's cloud model.

The command and Python package are called `mcp-rag`.

```
$ mcp-rag search "Where does Jane work and how can I contact her?" --masked -k 1
Question as sent: Where does <PERSON_1> work and how can I contact her?
1. [1.000] jane_doe_cv.pdf p.1: <PERSON_2> Date of birth: <DATE_OF_BIRTH_1> Address: <ADDRESS_1>
   Email address: <EMAIL_ADDRESS_1> Phone number: <PHONE_N...
```
(Real output on the invented test CV in `eval/corpus/`. This masked
text is what a coding agent receives; the real values stay on your machine.)

Everything heavy runs locally: reading and OCR, embeddings, the vector
index, PII detection, and (optionally) the answer model. Only masked
text is sent out.

## What it does

| Area | What you get | Measured (see `docs/eval-results.md`, `docs/pii-results.md`) |
|---|---|---|
| Search | Hybrid search (bge-m3 dense + BM25), 512-token chunks | recall@1 0.925, MRR 0.953 on 53 questions over 9 documents |
| Documents | Scanned pages via local OCR, tables kept as rows, charts described by a local vision model | scanned PDFs: recall@1 0 → 0.925; table rows intact 0/29 → 29/29; chart questions 0 → 1.0 |
| Privacy | Masking with stable placeholders (`<PERSON_1>`), your own rules, review before sending, restore locally | personal-value recall 0.93, documents with any leak 55% → 17% (held-out) |
| Answers | `ask` / `ask_documents`: a local Qwen3-4B answers with `[n]` citations or says "I don't know" | 96% correct, 94% cite the right page, 7 of 8 unanswerable questions refused |
| Agents | MCP server: `search_documents`, `ask_documents`, `list_documents`, `get_document_metadata`, `index_document` | tested through a real MCP client, in-process and over stdio |

## How it works

```mermaid
flowchart LR
    PDF[PDF files] --> R[Read pages<br/>tables, OCR, figures]
    R --> C[Chunk 512 tokens]
    C --> E[Embed: bge-m3 + BM25]
    E --> Q[(Qdrant index<br/>local folder)]
    A[Coding agent<br/>cloud LLM] -- question --> S[MCP server]
    S -- search --> Q
    Q -- passages --> M[Mask PII<br/>Presidio + GLiNER + your rules]
    S -. ask .-> L[Local LLM<br/>Qwen3-4B] -.-> M
    M -- masked text only --> A
```

- **Ingestion** (`src/mcp_rag/ingestion/`): PyMuPDF text with ruled
  tables written as Markdown rows; repeated watermark lines dropped;
  pages with almost no text are OCR'd (RapidOCR); charts are optionally
  described by Qwen3-VL.
- **Index** (`retrieval/`): embedded Qdrant (no server) with dense and
  sparse vectors, fused by relative score; unchanged files are skipped
  by content hash.
- **Privacy** (`privacy/`): detection (Presidio recognizers, form
  labels, GLiNER), then cleanup and numbered placeholders. One mapping
  per MCP session, stored owner-only, deleted after 24 h.
- **Answers** (`generation/`): the local model reads the *real*
  passages (it's local), and its answer is masked before it leaves.
- **Evaluation** (`evaluation/`, `eval/`): a generated test corpus with
  questions, scanned copies, tables, charts, unanswerable questions, and
  a public labelled PII dataset.

## Built with

| Part | Uses | Why |
|---|---|---|
| Language, framework | Python 3.11, LlamaIndex | Small RAG building blocks without a heavy agent layer |
| Reading PDFs | PyMuPDF | Fast text with positions, ruled-table detection, page images for OCR |
| OCR | RapidOCR (ONNX); Qwen3-VL-2B optional | Runs on CPU, no system install; the vision model reads harder scans |
| Figures | Qwen3-VL-2B-Instruct (Transformers) | Turns charts into text that search can find |
| Embeddings | BAAI/bge-m3 (1024-dim) | Strong open multilingual model, runs locally |
| Keyword search | BM25 via fastembed (`Qdrant/bm25`) | Catches exact names and numbers that embeddings miss |
| Vector index | Qdrant, embedded mode | Dense + sparse vectors in one local folder, no server |
| Reranker (optional, off) | BAAI/bge-reranker-v2-m3 | Measured; it didn't help on this data |
| PII detection | Presidio + spaCy `en_core_web_lg`, GLiNER `urchade/gliner_multi_pii-v1` | Rules for formats, a model for names and addresses |
| Local answers | Qwen3-4B-Instruct-2507 (Transformers) | Reads the unmasked passages without sending them anywhere |
| Agent interface | MCP Python SDK (stdio) | Works with Claude Code, Cursor and other MCP clients |
| Tests, lint | pytest, ruff | |

Step by step, what each command does inside: `docs/how-it-works.md`.
The parts, data model and design choices: `docs/architecture.md`.
Privacy model: `docs/privacy.md`. Security review: `docs/security.md`.

## Quick start

Needs Python 3.11 and about 4 GB of disk for the search and privacy
models (+8 GB for local answers, +4 GB for the vision model). A GPU is
optional: it speeds up embedding and is needed in practice for answers,
figures and vision OCR.

```bash
git clone https://github.com/hamoodsiddiqui/hushdocs.git && cd hushdocs
pip install torch                       # or the CUDA/CPU build for your machine
pip install -e .
python -m spacy download en_core_web_lg
# optional, better PII recall (see pyproject.toml for why --no-deps):
pip install --no-deps gliner==0.2.30 && pip install sentencepiece
```

The first command that needs a model downloads it once. Models are
loaded offline by default, so allow the download the first time:

```bash
HF_HUB_OFFLINE=0 mcp-rag index ~/papers/          # a folder or files; slow once, then cached
mcp-rag search "notice period after probation"    # top passages, file and page
mcp-rag search "Jane's employer" --masked          # exactly what an agent would see
HF_HUB_OFFLINE=0 mcp-rag ask "How many vacation days do I get?"   # local answer + sources
mcp-rag mask --pdf contract.pdf --page 2          # preview masking, nothing is sent
```

Or see everything at once on invented documents: `bash scripts/demo.sh`
(`ASK=1` adds local answers).

### Use it from Claude Code (or any MCP client)

```bash
claude mcp add mcp-rag -e MCP_RAG_ALLOWED_DIRS=$HOME/papers -- mcp-rag serve --store $PWD/data/index/qdrant
```

Full setup, the tools, and every setting: `docs/mcp-setup.md`.
Every command from install to cleanup, in order: `docs/running.md`.
Always-mask terms (your company, a project name) go in
`~/.config/mcp-rag/mask.toml` (see `mask.example.toml`), never in the
chat. Put real names back into an agent's answer on your machine with
`mcp-rag restore`.

## Commands

| Command | Does |
|---|---|
| `mcp-rag index PATH...` | Read, chunk, embed and store PDFs or folders (`--ocr`, `--figures`, `--overwrite`) |
| `mcp-rag search "q"` | Top passages (`--masked`, `--review`, `--rerank`, `-k`) |
| `mcp-rag ask "q"` | Local LLM answer with citations (`--llm`, `--show-passages`) |
| `mcp-rag mask TEXT` / `--pdf F` | Preview masking |
| `mcp-rag restore` / `forget` | Put real values back into a masked answer / delete saved mappings |
| `mcp-rag serve` | MCP server over stdio |
| `mcp-rag eval` / `eval-pii` / `eval-answers` | Reproduce the measurements |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/unit          # fast, no big models (about a minute)
pytest                     # everything; integration tests use the real models
```

About 490 tests. Lint with `ruff check --select F src tests`. There is
no hosted CI: the unit tests pass from an empty model cache, so anyone
can run them after cloning.

## Results

All measured with the commands in the last column; full tables and
method in `docs/eval-results.md` and `docs/pii-results.md`.

**Search** (invented documents built into PDFs; a hit counts only if
it's the right file and contains the answer phrase):

| Setup | Questions | recall@1 | MRR | Measured with |
|---|---|---|---|---|
| Dense only (bge-m3) | 43 | 0.698 | 0.833 | `mcp-rag eval --sparse none,bm25` |
| Hybrid, dense + BM25 | 43 | 0.907 | 0.950 | same run |
| Hybrid + cross-encoder reranker | 43 | 0.860 | 0.921 | `mcp-rag eval --rerankers none,bge-v2-m3` (worse here, so off) |
| **Hybrid, current default** | 53 | **0.925** | **0.953** | `mcp-rag eval` |
| Scanned copies, no OCR | 53 | 0.000 | 0.000 | `mcp-rag eval --scanned --ocr off,rapidocr` |
| **Scanned copies + RapidOCR (default)** | 53 | **0.925** | **0.954** | same run |
| Chart-only numbers, no figure descriptions | 5 | 0.000 | 0.000 | `mcp-rag eval --questions eval/figure_questions.jsonl --figures off,qwen3-vl-2b` |
| Chart-only numbers + Qwen3-VL-2B | 5 | 1.000 | 1.000 | same run |

Tables: 29 of 29 table rows kept together with the table reader (0 of 29
with plain text extraction).

**Masking** (Gretel synthetic finance documents, held out: tuned on
documents 0–499, reported on 500–999):

| Detector | Personal values caught | Precision (lower bound) | Documents leaking at least one value |
|---|---|---|---|
| Presidio (rules + spaCy) | 0.809 | 0.578 | 37.6% |
| **Presidio + GLiNER (default when installed)** | **0.934** | 0.539 | **17.0%** |

High recall costs precision: a bit under half of what is masked is not
labelled as personal in the dataset (cities, web addresses and some
product names, for example). Needlessly masked words make answers vaguer;
`keep_terms` fixes repeat cases.

**Local answers** (53 answerable + 8 unanswerable questions):

| Model | Correct | Cited the right page | Said "don't know" when it should | Seconds per answer (median / p95) |
|---|---|---|---|---|
| **Qwen3-4B-Instruct (default)** | **0.962** | **0.943** | **7 / 8** | 0.8 / 1.8 |
| Qwen3-VL-2B (text only) | 0.925 | 0.925 | 6 / 8 | 0.5 / 1.0 |

Every wrong answer took its value from a lookalike document (another
company's handbook with a different number).

**Tests:** about 490 pass (`pytest`), 342 of them unit tests that need
no large model.

## Limits (honest)

- **Masking is best-effort.** On held-out synthetic documents, 17% still
  leak at least one personal value (38% without GLiNER). English only.
- **PDF only.** Borderless tables stay plain text. OCR and figure
  descriptions can misread.
- **Small local answer model**: its errors come from lookalike documents
  (another company's handbook with a different number).
- **Evaluation is small** (61 questions, invented documents) and was
  built by the same author as the system.
- A document can try prompt injection on `ask_documents`; see
  `docs/security.md`.
- The `Dockerfile` has not been built (no Docker on the development machine).

## Status

**Done** (v1.0, December 2026):

| Milestone | What it added |
|---|---|
| v0.1 | PDF → chunks → bge-m3 embeddings → semantic search with file and page |
| v0.2 | Persistent local index (embedded Qdrant), stable chunk ids, re-index safely |
| v0.3 | PII masking with numbered placeholders, your own rules file, review before sending, restore locally |
| v0.4 | MCP server for coding agents; private session mappings; asks before replacing a file |
| v0.5 | Evaluation harness (recall@k, MRR); unreadable PDFs skipped with reasons; safe logging |
| v0.6 | Hybrid search (dense + BM25), optional reranker, 512-token chunks, unchanged files skipped |
| v0.7 | Watermark and scanned-page detection, local OCR, tables kept as rows, chart descriptions |
| v0.8 | Masking measured on held-out data; extra recognizers; GLiNER as a second detector |
| v0.9 | Local answers with page citations and "I don't know"; answer quality measured |
| v1.0 | Security review, packaging, folder indexing, demo script, this README |
| after 1.0 | Choose which kinds of personal data to mask (`mask_kinds`, `detector = "none"`); one placeholder per value; role words, form blanks and impossible values are no longer masked |

**Planned:**

- **More masking precision**: product names without digits are still
  sometimes read as people, and ordinary words as nationalities.
- **Mask chosen people only**: a `people = [...]` setting that masks
  those names and leaves other people's names readable.
- **Ready-made setup for Claude Code and Cursor**, including Windows
  with WSL.
- **Quieter, clearer output**: hide the offline-mode notices, show where
  the answer is in a long passage.
- **Later**: DOCX, HTML and Markdown files; multilingual PII models; a
  larger, independent evaluation set; an encrypted index; hosted CI with
  `pip-audit`.

## License

MIT, see `LICENSE`.
