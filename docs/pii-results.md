# PII masking: measured (v0.8)

How much personal data does the masking really catch before text leaves
the machine? Measured, not guessed. Rerun with:

    mcp-rag eval-pii --docs 500 --skip 500 --detectors v0.3,presidio,gliner,presidio+gliner

## Data and scoring

- **Data:** `gretelai/synthetic_pii_finance_multilingual` (Apache-2.0),
  English test split: synthetic invoices, contracts, emails, EDI
  messages, ~1,400 characters each, every PII value labelled by span.
  Downloaded once to `~/.cache/mcp-rag/eval/`, never committed.
  (ai4privacy was considered and rejected: its licence is academic /
  non-commercial only.)
- **Tuning vs reporting:** recognizers were developed on documents
  0-499. **All numbers below are on documents 500-999**, which tuning
  never saw. GLiNER was not tuned at all (default threshold 0.5).
- **Caught** = masked spans cover at least half of the value's
  characters. A miss is a leak.
- **Personal** labels: names, contact data, addresses, IDs, account and
  card numbers, PINs, passwords (see `PERSONAL` in
  `src/mcp_rag/evaluation/pii.py`). Company names, dates and times are
  labelled but not personal; we don't mask them by default because
  questions need them ("when is the invoice due?").
- **Precision** is a lower bound: the labels don't mark everything a
  detector may rightly mask. Lower precision = more over-masking =
  answers lose detail, not privacy.
- **Leaky docs** = documents with at least one personal value missed.

## Results (held-out, 500 documents, RTX 5060 Ti)

| detector | recall (personal) | recall (all) | precision (lower bound) | leaky docs | ms / doc |
|---|---|---|---|---|---|
| v0.3 | 0.685 | 0.358 | 0.542 | 54.6% | 41 |
| presidio | 0.809 | 0.421 | 0.545 | 37.6% | 40 |
| gliner | 0.836 | 0.440 | 0.498 | 30.8% | 55 |
| presidio+gliner | 0.941 | 0.503 | 0.408 | 15.8% | 87 |

| label | values | v0.3 | presidio | gliner | presidio+gliner |
|---|---|---|---|---|---|
| date | 923 | 0.01 | 0.01 | 0.01 | 0.02 |
| name (personal) | 714 | 0.83 | 0.83 | 0.93 | 0.98 |
| company | 629 | 0.07 | 0.07 | 0.10 | 0.14 |
| street_address (personal) | 417 | 0.54 | 0.84 | 0.91 | 0.96 |
| email (personal) | 148 | 0.99 | 0.99 | 0.61 | 1.00 |
| time | 114 | 0.01 | 0.01 | 0.00 | 0.01 |
| phone_number (personal) | 91 | 0.90 | 0.90 | 0.95 | 1.00 |
| first_name (personal) | 26 | 0.85 | 0.85 | 0.92 | 0.92 |
| date_of_birth (personal) | 24 | 0.79 | 0.79 | 0.96 | 0.96 |
| credit_card_security_code (personal) | 24 | 0.00 | 0.00 | 0.58 | 0.58 |
| employee_id (personal) | 20 | 0.15 | 0.20 | 0.30 | 0.45 |

(Labels with at least 20 values. Measured 2026-12-16.)

**Update, generic words (same day):** detectors also flagged words like
"email", "address" and "she" on their own (GLiNER) and the label
"Email:" as a person (spaCy), which garbled questions such as "What
email does she use?". Those findings are now dropped (`NOT_PII` in
`masking.py`). Re-measured: recall unchanged (0.809 / 0.941), precision
0.545 → 0.548 (presidio) and 0.408 → 0.425 (presidio+gliner).

**Update, false alarms (2026-12-21):** findings that can't be what they
are labelled as are now dropped (`privacy/checks.py`): role words
("Borrower", "the Insured"), form blanks ("[Your Name]", "____"), an
IBAN, account, card or phone number without a digit, an email without
"@", product codes as people ("GPT-4"). Same held-out documents:

| detector | | recall (personal) | precision (lower bound) | leaky docs | masked values |
|---|---|---|---|---|---|
| presidio | before | 0.809 | 0.548 | 37.6% | |
| presidio | after | 0.809 | 0.578 | 37.6% | |
| presidio+gliner | before | 0.941 | 0.425 | 15.8% | 4071 |
| **presidio+gliner** | **after** | **0.934** | **0.539** | **17.0%** | **3180** |

- The recall drop is 12 labelled values. All 12 were read by hand: each
  is a blank or a role the dataset labels as personal ("[Phone Number]",
  "[Address A]", "the Insurer"), none is a real value. The table still
  counts them as misses.
- The rules were chosen on documents 0-499. The held-out run then showed
  one rule dropping two employee/customer IDs (like "Zh-71984"), so codes
  with 4 or more digits in a row stay masked. That one change was made
  after seeing held-out data; it can only mask more, not less.
- Tried and left out: extra GLiNER labels ("job title", "software",
  "company") to draw wrong guesses away from "person". Precision moved by
  less than 0.01.

## What changed and why

| setup | what it is |
|---|---|
| v0.3 | Presidio + spaCy `en_core_web_lg`, 9 entity types, 4 form labels |
| presidio | v0.8 default without GLiNER: + street-address, SWIFT, UK BBAN, account, PIN, international phone and validated IPv6 recognizers (`privacy/recognizers.py`), + US/UK ID types, + 17 form labels (`Last name:`, `Phone:`, `Account number:`, `Password:` ...) |
| gliner | `urchade/gliner_multi_pii-v1` (Apache-2.0) alone, 200-word windows |
| presidio+gliner | both, findings merged: **the default (`detector = "auto"`) when GLiNER is installed** |

- **Presidio v0.8 vs v0.3:** personal recall 0.685 → 0.809, leaky docs
  54.6% → 37.6%, same precision and speed. Street addresses 0.54 → 0.84
  (Presidio has no address recognizer at all).
- **GLiNER** is better at names (0.93 vs 0.83), addresses and dates of
  birth, worse at emails, bank codes and PINs. The two miss *different*
  things, so together: **personal recall 0.941, leaky documents 15.8%**.
- Cost of the combination: precision 0.545 → 0.408 (more over-masking,
  e.g. company names that look like people) and 40 → 87 ms per
  document. For a privacy tool the trade is worth it: a leaked name
  can't be taken back, an over-masked company name only makes an
  answer vaguer (and `keep_terms` fixes repeat cases).

## Limits (read these)

- **Synthetic, English, finance.** Real documents are messier; other
  languages are not covered (spaCy model and recognizers are English).
- **17.0% of documents still leak something** (15.8% before the
  false-alarm checks; the difference is form blanks, see above). Masking lowers risk; it
  does not remove it. Don't index documents whose leak you couldn't
  accept, and use `mask_terms` for names you know matter.
- Dataset labels are imperfect (e.g. strings of `:00:00` labelled as
  IPv6), which lowers measured recall slightly for every detector.
- The street-address regex covers the English "number + name + street
  type" format; other formats rely on form labels or GLiNER.
- GLiNER 0.2.30 pins `transformers<5.23`; installed with `--no-deps`,
  it works with 5.23 (tested). Watch this when upgrading.
