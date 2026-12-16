# Privacy model

MCP-RAG searches your private documents on your own machine. This page
says exactly what is protected, from whom, and what is not.

## What runs where

| Step | Where | Data that leaves the machine |
|---|---|---|
| Reading PDFs, chunking | local | none |
| Embedding (bge-m3) | local GPU/CPU | none (Hugging Face offline mode, tested with a socket block) |
| Vector index (Qdrant, embedded mode) | local folder | none |
| PII detection (Presidio + spaCy) | local | none |
| `search`, `mask` CLI output | your terminal | none |
| **MCP tool results** (v0.4) | sent to the coding agent's **cloud LLM** | masked text only |
| Local LLM answers (v0.9) | local | none |

## Threat model

**Protected against:** a cloud LLM provider (or anyone with access to
its logs) learning personal data from your documents through MCP tool
results.

**Assumptions:**
- Your own machine is trusted: the index, the rules file and the
  placeholder mapping are stored as normal local files.
- The coding agent only sees what MCP tools return.
- You don't paste document contents or secret terms into the prompt
  yourself. Anything typed into the prompt has already reached the LLM.

**Not protected against:** malware on your machine, a compromised
Python environment, or you copying real text into the chat.

## How masking works

1. Detect: Presidio (names, emails, phones, locations, nationalities,
   cards, IBANs, IPs, URLs), your always-mask terms, your regex
   patterns, and labelled fields ("Address:", "Date of birth:", ...).
2. Clean up: labels are never PII, every repeat of a detected value is
   masked too, your never-mask list is applied, overlaps are resolved.
3. Replace with numbered placeholders (`<PERSON_1>`). The same value
   gets the same placeholder in the question and in every result.
4. The **mapping** (placeholder → real value) never leaves the machine.
   `restore()` puts real values back, locally only.

## Where your rules live

Always-mask rules are secrets too ("mask Acme Corp" reveals "Acme Corp").
So they live only in a local file (`~/.config/mcp-rag/mask.toml`, see
`mask.example.toml`), never in a prompt or an MCP parameter. The MCP
tool accepts only `keep` (never-mask) values, which are not secret.

## The mapping

- **Scope:** one MCP server session, so `<PERSON_1>` means the same
  person across several tool calls.
- **Storage:** the server keeps it in memory and in a private local file
  (owner-only permissions) so `mcp-rag restore` can put names back into
  an answer on your machine.
- **Lifetime:** deleted when it expires (24 hours by default) or with
  `mcp-rag forget`.

## Known limits (honest)

- **Best-effort, never guaranteed.** NER misses some names, especially
  unusual ones or names in lists without sentence context. Numbers per
  entity type are measured in v0.8 (`docs/pii-results.md`).
- **Unlabelled street addresses** are not detected (Presidio has no
  address recognizer). Labelled ones ("Address: ...") are.
- **Dates** are not masked unless labelled as a date of birth
  ("DATE_TIME" flags "30 days", "Monday").
- **Paraphrases and topics** are not caught: masking "Acme Corp" does not
  hide "the company we acquired in March".
- **Meaning leaks through context:** "<PERSON_1>, CEO of <CUSTOM_1>" can
  still identify someone famous.
- Source file names and page numbers are sent readable (for citations).
  Don't put secrets in file names.

Safety nets: `mask` / `search --masked` previews, `--review` before
sending, your own rules file, and a fully local mode (v0.9) where
nothing leaves the machine.
