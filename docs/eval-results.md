# Evaluation results

How search quality is measured, and the numbers behind each decision.
Reproduce with `mcp-rag eval` (see `eval/`).

## v0.9: local LLM answers

2026-12-16, `mcp-rag eval-answers --llms qwen3-4b,qwen3-vl-2b`: the
eval corpus (9 documents) indexed with the defaults, top 5 passages per
question, greedy decoding, RTX 5060 Ti.

| model | correct | cited the right page | said "don't know" when it should | s per answer p50 / p95 |
|---|---|---|---|---|
| **qwen3-4b** (Qwen3-4B-Instruct-2507, default) | **0.962** | **0.943** | **7/8** | 0.8 / 1.8 |
| qwen3-vl-2b (Qwen3-VL-2B-Instruct, text only) | 0.925 | 0.925 | 6/8 | 0.5 / 1.0 |

- **Correct** = the answer holds the question's key facts
  (`eval/answer_keys.jsonl`: "fourth" for the sick-note question, "45"
  for the meal allowance, ...). A first scorer that needed 2/3 of the
  expected phrase's words marked right answers wrong ("law of Ireland" ≠
  "laws of Ireland": 0.849 for the 2B model); keys measure the fact.
- **Errors are real and of one kind:** the answer took a value from a
  *lookalike* document that was also retrieved (another company's
  handbook says "third day"; another contract says "99.9 percent"). The
  corpus has these distractors on purpose. 4B: 2 such errors, 2B: 4.
- **Unanswerable** (8 plausible questions the documents don't answer):
  4B answered 1 anyway, 2B 2 (e.g. converting a EUR price to USD by itself).
- Speed after loading (≈ 6 s for 4B); GPU memory ≈ 8 GB (4B, bf16) + embeddings.
- Real check: a private document (content not printed)
  gave a cited answer for "What was the GPA?" (page 1) and "I don't
  know" for an unrelated question.

## The test set

- **Corpus:** 6 invented documents, 18 pages (`eval/corpus/*.md`, built
  into PDFs by `mcp-rag eval`): two company handbooks with *conflicting*
  rules (Northwind vs Harbor), two supplier contracts (Bluepeak vs
  Cobalt), a CV, and a router FAQ. Pages are dense (several topics per
  page), like real documents.
- **Questions:** 43 in `eval/questions.jsonl`, each with the expected
  file, page and an **answer phrase**. A hit counts only if it's from the
  right file *and* contains the phrase, so it's fair across chunk sizes.
  A test checks every phrase really is on its page.
- **Metrics:** recall@k (share of questions with a correct hit in the
  top k) and MRR (mean of 1/rank of the first correct hit).

## v0.5: chunk size (dense search, bge-m3, k=5)

2026-12-16, RTX 5060 Ti, `mcp-rag eval --chunk-sizes 128,256,512,1024`:

| setting | chunks | recall@1 | recall@3 | recall@5 | MRR | index s | query ms p50 / p95 |
|---|---|---|---|---|---|---|---|
| dense, chunk 128/25 | 40 | **0.767** | 0.977 | 1.000 | **0.866** | 0.9 | 9 / 11 |
| dense, chunk 256/51 | 22 | 0.698 | 1.000 | 1.000 | 0.837 | 0.1 | 9 / 11 |
| dense, chunk 512/102 | 18 | 0.698 | 1.000 | 1.000 | 0.833 | 0.1 | 10 / 13 |
| dense, chunk 1024/200 | 18 | 0.698 | 1.000 | 1.000 | 0.833 | 0.1 | 10 / 11 |

**Reading it:**
- Small chunks put the right passage *first* more often (+7 points
  recall@1, +0.03 MRR): a dense page about five topics has one blurred
  vector, a small chunk has a sharp one. Same effect as the real document
  (GPA line buried in a 1024-token page).
- recall@3 and @5 are near 1.0 for all sizes: with 18–40 chunks, the
  top 5 covers a lot of the corpus. recall@1 and MRR are the numbers
  that separate settings here.
- 512 and 1024 give the same 18 chunks: no page is longer than 512
  tokens, so both are "one chunk per page".

Resources for the whole 4-setting run: peak RAM 4.6 GB, peak GPU 1.2 GB
(bge-m3 in fp16).

**Decision:** the default stays 1024 until v0.6 measures hybrid search
and a reranker on top (a reranker reads whole chunks, which changes the
trade-off). Chunk size is re-tested there.

## v0.6: hybrid search (dense + sparse, relative score fusion)

2026-12-16, `mcp-rag eval --chunk-sizes 256,1024 --sparse none,bge-m3,bm25 --alphas 0.3,0.5,0.7`
(alpha = weight of the dense side after both sides are scaled to 0..1):

| setting | chunks | recall@1 | recall@3 | recall@5 | MRR | query ms p50 |
|---|---|---|---|---|---|---|
| dense, chunk 256/51 | 22 | 0.698 | 1.000 | 1.000 | 0.837 | 9 |
| hybrid bge-m3 a=0.3, chunk 256/51 | 22 | 0.674 | 0.953 | 1.000 | 0.818 | 18 |
| hybrid bge-m3 a=0.5, chunk 256/51 | 22 | 0.744 | 0.977 | 1.000 | 0.859 | 18 |
| hybrid bge-m3 a=0.7, chunk 256/51 | 22 | 0.744 | 0.977 | 1.000 | 0.859 | 18 |
| hybrid bm25 a=0.3, chunk 256/51 | 22 | 0.860 | 1.000 | 1.000 | 0.930 | 10 |
| **hybrid bm25 a=0.5, chunk 256/51** | 22 | **0.907** | 1.000 | 1.000 | **0.950** | 10 |
| hybrid bm25 a=0.7, chunk 256/51 | 22 | 0.884 | 1.000 | 1.000 | 0.938 | 10 |
| dense, chunk 1024/200 | 18 | 0.698 | 1.000 | 1.000 | 0.833 | 9 |
| hybrid bge-m3 a=0.7, chunk 1024/200 | 18 | 0.721 | 0.977 | 1.000 | 0.847 | 18 |
| hybrid bm25 a=0.3, chunk 1024/200 | 18 | 0.884 | 1.000 | 1.000 | 0.942 | 10 |
| **hybrid bm25 a=0.5, chunk 1024/200** | 18 | **0.907** | 1.000 | 1.000 | **0.950** | 10 |
| hybrid bm25 a=0.7, chunk 1024/200 | 18 | 0.884 | 1.000 | 1.000 | 0.938 | 10 |

(bge-m3 a=0.3/0.5 at 1024: 0.698 / 0.698 recall@1.)

**Reading it:**
- **BM25 hybrid: +21 points recall@1** (0.698 → 0.907), MRR 0.833 → 0.950,
  for about +1 ms per query. Its IDF part rewards rare words: company
  names (Northwind vs Harbor), form codes (EXP-7 vs HX-2), contract
  numbers. Exactly what separates the confusable documents.
- bge-m3's learned sparse weights help much less (+5 points at best) and
  double query time (a second pass through the 568M-parameter model).
- alpha 0.5 (equal weight) is best for BM25 at both chunk sizes.

**Decision:** new indexes are **hybrid BM25, alpha 0.5** (`DEFAULT_SPARSE =
"bm25"`). `--sparse none` / `bge-m3` stay available. Indexes created
before v0.6 stay dense until rebuilt.

## v0.6: reranking and chunk size

2026-12-16, `mcp-rag eval --chunk-sizes 128,256,512,1024 --sparse none,bm25 --rerankers none,minilm,bge-v2-m3`.
The reranker reads the top 20 retrieved chunks and keeps 5.

| setting | recall@1 | recall@3 | recall@5 | MRR | query ms p50 |
|---|---|---|---|---|---|
| hybrid bm25, chunk 128 | 0.860 | 1.000 | 1.000 | 0.930 | 9 |
| hybrid bm25, chunk 256 | **0.907** | 1.000 | 1.000 | **0.950** | 9 |
| hybrid bm25, chunk 512 | **0.907** | 1.000 | 1.000 | **0.950** | 9 |
| hybrid bm25, chunk 1024 | **0.907** | 1.000 | 1.000 | **0.950** | 10 |
| hybrid bm25 + rerank minilm, chunk 512 | 0.791 | 0.930 | 0.930 | 0.857 | 25 |
| hybrid bm25 + rerank bge-v2-m3, chunk 128 | 0.698 | 1.000 | 1.000 | 0.841 | 60 |
| hybrid bm25 + rerank bge-v2-m3, chunk 256 | 0.791 | 0.977 | 1.000 | 0.882 | 96 |
| hybrid bm25 + rerank bge-v2-m3, chunk 512 | 0.860 | 0.977 | 1.000 | 0.921 | 159 |
| dense + rerank bge-v2-m3, chunk 512 | 0.860 | 0.977 | 1.000 | 0.921 | 158 |

Peak RAM 5.6 GB, peak GPU 2.4 GB (embedder + bge reranker).

**Reranking: measured, not kept as default.**
- Both cross-encoders *lowered* recall@1 (0.907 → 0.860 / 0.791) and
  added 15-150 ms per query.
- Why: this corpus has 18-40 chunks, so the 20 candidates are almost the
  whole index (dense and hybrid rows are identical with a reranker). The
  cross-encoder judges "does this passage answer a holiday question?",
  not "is this the *Northwind* handbook?", and undoes the company-name
  signal that BM25 found.
- A reranker usually helps on *large* indexes where retrieval's top 20
  contains many near-misses. Kept as an option (`search --rerank
  bge-v2-m3`, `MCP_RAG_RERANK=bge-v2-m3` for the server) so it can be
  re-measured on a bigger corpus.

**Chunk size: 512 (overlap 20% = 102).**
- With hybrid search, 256 / 512 / 1024 tie; 128 is worse.
- On a real two-page document (local check, ranks only), the chunk with the
  answer to "What is my GPA?" was rank 1 at 256 and 512 but rank 2 at
  1024 (one chunk held the whole page).
- 512 sends half as much text per passage to the agent as 1024: less
  data leaves the machine for the same quality.

## v0.7: figures (charts described by a local vision model)

2026-12-16, `mcp-rag eval --questions eval/figure_questions.jsonl --figures off,qwen3-vl-2b`.
The corpus gained a 2-page report whose numbers exist only inside bar
chart *pictures* (not in the text layer); 5 questions ask for them.

| setting | recall@1 | recall@5 | MRR | index s (whole corpus) |
|---|---|---|---|---|
| no figure descriptions | 0.000 | 0.000 | 0.000 | 1.3 |
| **figures by Qwen3-VL-2B** | **1.000** | 1.000 | **1.000** | 11.6 |

- The relevance rule needs the answer ("420", "Q2", "48") in the
  retrieved chunk, so this checks that the description *read the
  numbers correctly*, not only that the page was found.
- Only 5 questions on simple, clean charts: this shows the mechanism
  works, not how it does on messy real figures.
- Cost: ~5 s per figure on the RTX 5060 Ti (2 charts → +10 s), 5 GB GPU.
  Off by default; `index --figures qwen3-vl-2b` or
  `MCP_RAG_FIGURES=qwen3-vl-2b` for the server.
- Main eval unchanged with the report as an extra distractor (53
  questions, 9 documents: recall@1 0.925, MRR 0.953).
- Real check: the 63-page image-only guide now indexes as 97 chunks from
  63 OCR'd pages in 90 s (before v0.7: 63 copies of a watermark).

## v0.7: tables and text layout

2026-12-16, `mcp-rag eval --layouts plain,tables,markdown`. The corpus
gained two price lists with ruled tables (same plans and columns,
different vendors and numbers) and 10 table questions: 8 documents, 53
questions.

| layout | recall@1 | recall@3 | MRR | index s (corpus) | table rows kept together |
|---|---|---|---|---|---|
| plain (`get_text`) | 0.925 | 0.962 | 0.953 | 0.7 | 0/29 (0%) |
| **tables** (table finder + Markdown rows) | **0.925** | 0.962 | **0.953** | 2.3 | **29/29 (100%)** |
| markdown (pymupdf4llm) | 0.906 | 0.962 | 0.940 | 9.4 | 18/29 (62%) |

**Reading it:**
- Search can't tell them apart: a table's words are on the page either
  way, so the right page is found. The difference is what the agent
  *reads*: with plain text, "Team", "19 EUR" and "500 GB" land on
  separate lines (0 of 29 rows intact), so "what does the Team plan
  cost?" invites a wrong row. "Row kept" = all cells, in order, on one line.
- pymupdf4llm loses some rows, is 4x slower, and prints to stdout
  (which would break the MCP stdio protocol): rejected.
- Cost of `tables`: a grid pre-check skips the table finder on pages
  without ruling lines: 4.6 ms/page on a 300-page book (93 ms without
  the check).
- Also fixed: ligatures are expanded ("ﬁ" → "fi"), so "office" and
  "profit" match in keyword search.

**Decision:** `tables` is the default layout.

## v0.7: scanned documents (OCR)

2026-12-16, `mcp-rag eval --scanned --ocr off,rapidocr,qwen3-vl-2b`.
Every eval PDF is turned into an image-only copy (rendered at 150 DPI,
plus a text-layer watermark like the real 63-page guide), then indexed
with each OCR engine. CER = character error rate of the OCR text against
the true page text. Measured on the v0.7 corpus (8 documents, 53
questions, including the two price lists added with table support).

| setting | chunks | recall@1 | recall@3 | recall@5 | MRR | index s |
|---|---|---|---|---|---|---|
| scanned, no OCR | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 2.4 |
| scanned + **RapidOCR** | 22 | **0.925** | 0.981 | 1.000 | **0.954** | 20.9 |
| scanned + Qwen3-VL-2B | 22 | 0.925 | 0.962 | 1.000 | 0.953 | 120.2 |

| OCR engine | pages | CER (mean) | CER (worst page) | s / page |
|---|---|---|---|---|
| RapidOCR (PP-OCRv6 small, ONNX, CPU) | 22 | 0.068 | 0.124 | 0.84 |
| Qwen3-VL-2B (vision LLM, GPU) | 22 | 0.051 | 0.124 | 5.43 |

**Reading it:**
- Without OCR a scanned file is invisible (the 8 chunks are the
  watermark of the 2-page files, too short to detect repeats).
- Both engines bring search back to text-PDF level. The vision model
  reads slightly better (CER 5.1% vs 6.8%) but is 6.5x slower and needs
  a GPU (peak 6 GB).

**Decision:** RapidOCR is the default (`--ocr rapidocr`, runs on CPU,
only on pages flagged as low text that have images or drawings);
`--ocr qwen3-vl-2b` for hard scans on a GPU; `--ocr off` to skip.
Tesseract wasn't compared: it needs a system package (apt).

## Limits of this evaluation

- Small (43 questions): one question = 2.3 points. Differences under ~5
  points are noise.
- Invented documents, written by the same person as the questions.
- Measures retrieval only. Answer quality is measured in v0.9.
