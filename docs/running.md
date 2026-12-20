# Running HushDocs yourself: every command, in order

A start-to-finish command list. Paths below use three folders; change
them if you like, but keep them apart (the agent must not be able to
read the first two, see `docs/mcp-setup.md`):

| Folder | Holds |
|---|---|
| `~/rag-docs` | your PDFs |
| `~/rag-index` | the search index (real text: keep it private) |
| `~/rag-play` | where you start Claude Code or Cursor |

Always pass `--store ~/rag-index`: without it the index goes to
`data/index/qdrant` under whatever folder you are in.

## 1. One-time setup (about 15 minutes, mostly downloads)

```bash
git clone https://github.com/hamoodsiddiqui/hushdocs.git ~/work/hushdocs
cd ~/work/hushdocs
conda create -n hushdocs python=3.11 -y
conda activate hushdocs

pip install torch                              # CUDA build by default on Linux; CPU works too
pip install -e ".[dev]"                        # the mcp-rag command, plus pytest and ruff
python -m spacy download en_core_web_lg        # Presidio's language model (~600 MB)

# Recommended: stronger PII detection (recall 0.81 -> 0.94, docs/pii-results.md)
pip install --no-deps gliner==0.2.30 && pip install sentencepiece

mkdir -p ~/rag-docs ~/rag-index ~/rag-play
```

Check: `mcp-rag --help` lists the commands.

## 2. Download the models once

Everything runs offline by default (`HF_HUB_OFFLINE=1`), so the first
use of each model needs `HF_HUB_OFFLINE=0` in front:

```bash
cp /path/to/some.pdf ~/rag-docs/
HF_HUB_OFFLINE=0 mcp-rag index ~/rag-docs --store ~/rag-index      # bge-m3 (2.2 GB) + BM25
HF_HUB_OFFLINE=0 python -c "from mcp_rag.privacy.gliner_detector import get_gliner; get_gliner()"   # GLiNER (1.2 GB)
HF_HUB_OFFLINE=0 mcp-rag ask "test" --store ~/rag-index            # Qwen3-4B (8 GB, needs a GPU in practice)
```

Optional, only if you use them: OCR for scanned PDFs downloads small
RapidOCR files on first use; chart descriptions (`--figures
qwen3-vl-2b`) download 4 GB and need `pip install --no-deps torchvision`
matching your torch build.

After this, no command touches the network.

## 3. Your masking rules (optional, recommended)

```bash
mkdir -p ~/.config/mcp-rag
cp mask.example.toml ~/.config/mcp-rag/mask.toml
nano ~/.config/mcp-rag/mask.toml
```

- `mask_terms`: always mask these (your company, a project name).
- `keep_terms`: never mask these (a book's author, a product name).
- `[patterns]`: your own ID formats as regexes.
- `[fields]`: extra `Label:` fields.
- `people`: mask only these people's names, leave other names readable (warned).
- `mask_kinds` / `detector = "none"`: mask less, on purpose (warned).

This file is private: never paste it into a chat.

## 4. Check masking before anything leaves (do this for each new PDF)

```bash
mcp-rag mask --pdf ~/rag-docs/cv.pdf                 # what would be sent, and what was hidden
mcp-rag mask --pdf ~/rag-docs/cv.pdf --page 1        # one page
mcp-rag mask --pdf ~/rag-docs/cv.pdf --review        # pick values to send as is, or add terms
mcp-rag mask "Any text you want to try"
```

Something missed? Add it to `mask_terms`. Something masked that
shouldn't be? Add it to `keep_terms`. Then run the preview again.

## 5. Index

```bash
mcp-rag index ~/rag-docs --store ~/rag-index                     # a whole folder (all PDFs inside)
mcp-rag index ~/rag-docs/new.pdf --store ~/rag-index             # one file; unchanged files are skipped
mcp-rag index ~/rag-docs/cv.pdf --store ~/rag-index --overwrite  # replace a file you edited
mcp-rag index ~/rag-docs --store ~/rag-index --ocr off           # skip OCR for scanned pages (faster)
```

It prints chunks per file and any file it skipped, with the reason.

## 6. Search and ask (local, in your terminal)

```bash
mcp-rag search "What is my GPA?" --store ~/rag-index            # top 3 passages, file and page (preview)
mcp-rag search "What is my GPA?" --store ~/rag-index --full     # whole passages
mcp-rag search "What is my GPA?" --store ~/rag-index --masked   # exactly what an agent receives
mcp-rag search "What is my GPA?" --store ~/rag-index --masked --show-hidden   # ...and what was hidden

mcp-rag ask "What is my GPA?" --store ~/rag-index               # a local answer with [n] citations
mcp-rag ask "What is my GPA?" --store ~/rag-index --show-passages
```

`search` finds passages; `ask` answers. `ask` says "I don't know based
on these documents." when the passages don't contain the answer.

## 7. Use it from a coding agent

```bash
cd ~/rag-play
claude mcp add mcp-rag -e MCP_RAG_ALLOWED_DIRS=$HOME/rag-docs \
  -- $(which mcp-rag) serve --store $HOME/rag-index
claude mcp list                         # mcp-rag: connected
MCP_TOOL_TIMEOUT=180000 claude          # more time for the first ask (model load)
```

Cursor, permissions that keep the agent away from your files, and every
setting: `docs/mcp-setup.md`.

After a session, on your machine:

```bash
mcp-rag restore "<paste the agent's answer>"   # real values back in, locally only
mcp-rag forget                                 # delete saved placeholder mappings (they expire after 24 h anyway)
```

## 8. Tests, lint, demo, measurements

```bash
pytest tests/unit -q                     # ~357 tests, about a minute, no big models
pytest -q                                # everything (~500), ~3 minutes, uses the real models
ruff check --select F src tests          # lint
bash scripts/demo.sh                     # the whole flow on invented documents
ASK=1 bash scripts/demo.sh               # ...plus local answers

mcp-rag eval                             # search quality (recall@k, MRR) on the invented corpus
HF_HUB_OFFLINE=0 mcp-rag eval-pii        # PII masking on a public labelled dataset (downloads it once)
mcp-rag eval-answers                     # answer quality: correct, cited, "don't know"
```

Results and how they were measured: `docs/eval-results.md`,
`docs/pii-results.md`.

## 9. Where things live, and how to delete everything

| What | Where |
|---|---|
| Index (real text) | `~/rag-index` (whatever `--store` you used) |
| Masking rules | `~/.config/mcp-rag/mask.toml` |
| Placeholder mappings | `~/.local/state/mcp-rag/` (owner-only, 24 h) |
| Models | `~/.cache/llama_index/` and spaCy inside the conda env |

Delete everything: `rm -rf ~/rag-index ~/.local/state/mcp-rag`, then
`claude mcp remove mcp-rag` in `~/rag-play`.

## 10. When something goes wrong

| You see | Meaning / fix |
|---|---|
| `has no keyword search` | an older index: `rm -r ~/rag-index`, then index your PDFs again (section 5) |
| `Could not reach the Hub ... offline mode is enabled` | Harmless: models load from the cache on purpose. |
| `... is not downloaded yet, and offline mode is on` | Run that command once with `HF_HUB_OFFLINE=0` in front. |
| `PII detector: Presidio only (GLiNER ...)` | GLiNER isn't installed or downloaded: step 1 and step 2. |
| `The index at ... is in use by another mcp-rag process` | An MCP server or another command has it open; wait, or stop the agent. |
| `ask` is very slow or runs out of memory | The 4B model wants a GPU with ~10 GB; try `--llm qwen3-vl-2b` (smaller). |
| Agent says the tool timed out | Start the agent with `MCP_TOOL_TIMEOUT=180000`. |
| `No PDF files in ...` | Only `.pdf` files are read. |
