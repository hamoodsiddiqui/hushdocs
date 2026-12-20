# Privacy model

HushDocs searches your private documents on your own machine. This page
says exactly what is protected, from whom, and what is not.

## What runs where

| Step | Where | Data that leaves the machine |
|---|---|---|
| Reading PDFs, chunking, OCR, figure descriptions | local | none |
| Embedding (bge-m3) | local GPU/CPU | none (Hugging Face offline mode, tested with a socket block) |
| Vector index (Qdrant, embedded mode) | local folder | none |
| PII detection (Presidio + spaCy, GLiNER) | local | none |
| `search`, `mask` CLI output | your terminal | none |
| **MCP tool results** (v0.4) | sent to the coding agent's **cloud LLM** | masked text only |
| Local LLM answers: `mcp-rag ask` (v0.9) | local, your terminal | none |
| `ask_documents` MCP tool (v0.9) | local model reads real text; **its answer** goes to the cloud LLM | masked answer + file/page citations only |
| `MCP_RAG_LLM_URL` server | must be this machine or your private network | none (a public host is refused unless `MCP_RAG_LLM_ALLOW_REMOTE=1`) |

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
   cards, IBANs, IPs, URLs, street addresses, bank codes, account
   numbers and PINs near their keywords, US/UK IDs), the GLiNER PII model
   when installed (`detector = "auto"`), your always-mask terms, your
   regex patterns, and labelled fields ("Address:", "Last name:",
   "Account number:", ...).
2. Clean up: labels are never PII, every repeat of a detected value is
   masked too, your never-mask list is applied, overlaps are resolved.
3. Replace with numbered placeholders (`<PERSON_1>`). The same value
   gets the same placeholder in the question and in every result, even
   when two detectors give it different kinds (the most confident kind
   names it).
4. File names in results are masked the same way ("Jane_Doe_CV.pdf" →
   "<PERSON_1> CV.pdf"); underscores count as spaces for detection.
5. The **mapping** (placeholder → real value) never leaves the machine.
   `restore()` puts real values back, locally only.

## Where your rules live

Always-mask rules are secrets too ("mask Acme Corp" reveals "Acme Corp").
So they live only in a local file (`~/.config/mcp-rag/mask.toml`, see
`mask.example.toml`), never in a prompt or an MCP parameter. The MCP
tool accepts only `keep` (never-mask) values, which are not secret.

## Masking less, on purpose

Everything detected is masked by default. Three settings in `mask.toml`
narrow that, for when you want the agent to see, say, place names:

- `mask_kinds = ["PERSON", "EMAIL_ADDRESS"]`: only these detected kinds
  are masked; the rest is sent as is.
- `people = ["Jane Doe"]`: only these people's names are masked ("Jane"
  and "Doe" on their own too); other names stay readable. A name that
  shares a word ("John Doe") stays masked. Emails, phones and addresses
  are still masked for everyone, because the text rarely says whose they
  are. Names go in this file, not in the chat: a prompt saying "hide Jane
  Doe" would already have sent the name.
- `detector = "none"`: no PII model; only your own terms, patterns and
  fields are masked.

Your own terms, patterns and fields always apply. A misspelled kind is
an error (it would otherwise silently stop masking), and all three
print a warning on every CLI command and in the MCP server's log. Check
the result with `mcp-rag mask --pdf file.pdf` before connecting an agent.

## The mapping

- **Scope:** one MCP server session, so `<PERSON_1>` means the same
  person across several tool calls.
- **Storage:** the server keeps it in memory and in a private local file
  (owner-only permissions) so `mcp-rag restore` can put names back into
  an answer on your machine.
- **Lifetime:** deleted when it expires (24 hours by default) or with
  `mcp-rag forget`.

## Known limits (honest)

- **Best-effort, never guaranteed. Measured** (`docs/pii-results.md`,
  held-out synthetic finance documents): Presidio + GLiNER catches 93%
  of personal values, and **17.0% of documents still leak at least
  one**; Presidio alone catches 81% (37.6% of documents leak). Without
  GLiNER installed, `auto` falls back to Presidio and warns.
- **Street addresses** in other formats than "12 Main Street" rely on
  labels ("Address: ...") or GLiNER.
- **English only:** the language model and recognizers are English.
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
