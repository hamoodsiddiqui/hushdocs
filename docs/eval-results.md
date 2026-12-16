# Evaluation results

How search quality is measured, and the numbers behind each decision.
Reproduce with `mcp-rag eval` (see `eval/`).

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

## Limits of this evaluation

- Small (43 questions): one question = 2.3 points. Differences under ~5
  points are noise.
- Invented documents, written by the same person as the questions.
- Measures retrieval only. Answer quality is measured in v0.9.
