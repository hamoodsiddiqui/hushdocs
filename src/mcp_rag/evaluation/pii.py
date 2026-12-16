"""Measure how much PII the masking really catches (v0.8).

Data: gretelai/synthetic_pii_finance_multilingual (Apache-2.0), English
test split: synthetic financial documents (invoices, contracts, emails,
EDI messages) with every PII value labelled by character span. It is
downloaded once from the Hugging Face datasets server and cached in
~/.cache/mcp-rag/eval/ (never committed; it's someone else's data).

Scoring, from the privacy point of view:
- A labelled value is **caught** if masked spans cover at least half of
  its characters (a half-masked IBAN no longer identifies anyone; a
  1-character overlap doesn't count).
- **Recall** per label = caught / labelled. A miss is a leak.
- **Precision** = masked spans that overlap a labelled value / all masked
  spans. The labels don't cover everything (company names, dates aren't
  always labelled), so this is a lower bound: over-masking costs answer
  quality, not privacy.
- **Leaky documents** = share of documents with at least one missed
  *personal* value (names, contact data, IDs, accounts).
"""

import json
import os
import time
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

DATASET = "gretelai/synthetic_pii_finance_multilingual"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # rows per request (the server's maximum)

# Gretel labels that identify a person or their accounts. Recall on these
# is what privacy depends on; other labels (company, date) are reported too.
PERSONAL = {
    "name", "first_name", "last_name", "email", "phone_number", "street_address", "address",
    "date_of_birth", "ssn", "national_id", "passport_number", "driver_license_number",
    "iban", "bban", "account_number", "credit_card_number", "credit_card_security_code",
    "customer_id", "employee_id", "user_name", "password", "ipv4", "ipv6", "local_latlng",
    "bank_routing_number", "swift_bic_code", "tax_id", "medical_record_number", "health_plan_beneficiary_number",
    "account_pin", "api_key",
}


@dataclass
class Doc:
    text: str
    spans: list[tuple[int, int, str]]  # (start, end, label)


@dataclass
class PiiScore:
    detector: str
    docs: int = 0
    caught: Counter = field(default_factory=Counter)  # label -> caught values
    total: Counter = field(default_factory=Counter)  # label -> labelled values
    masked: int = 0  # masked spans
    masked_on_pii: int = 0  # masked spans overlapping a labelled value
    leaky_docs: int = 0
    seconds: float = 0.0

    def recall(self, labels: set[str] | None = None) -> float:
        keys = [k for k in self.total if labels is None or k in labels]
        total = sum(self.total[k] for k in keys)
        return sum(self.caught[k] for k in keys) / total if total else 1.0

    @property
    def precision(self) -> float:
        return self.masked_on_pii / self.masked if self.masked else 1.0

    @property
    def leak_rate(self) -> float:
        return self.leaky_docs / self.docs if self.docs else 0.0


def cache_dir() -> Path:
    return Path(os.environ.get("MCP_RAG_EVAL_CACHE", Path.home() / ".cache" / "mcp-rag" / "eval"))


def load_gretel(limit: int = 500, skip: int = 0, fetch: Callable[[str], dict] | None = None) -> list[Doc]:
    """`limit` English test documents after the first `skip` (downloaded once, then cached).

    The recognizers were tuned on the first 500 (skip=0); results are
    reported on documents 500-999 (skip=500), which tuning never saw.
    """
    file = cache_dir() / f"gretel_en_test_{skip}_{limit}.json"
    if file.is_file():
        rows = json.loads(file.read_text(encoding="utf-8"))
    else:
        fetch = fetch or _get_json
        rows, offset = [], 0
        while len(rows) < skip + limit:  # the split mixes 7 languages: keep English
            query = urllib.parse.urlencode(
                {"dataset": DATASET, "config": "default", "split": "test", "offset": offset, "length": PAGE}
            )
            page = [r["row"] for r in fetch(f"{ROWS_URL}?{query}")["rows"]]
            if not page:
                break
            offset += len(page)
            rows += [{"text": r["generated_text"], "spans": r["pii_spans"]} for r in page if r["language"] == "English"]
        rows = rows[skip : skip + limit]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(rows), encoding="utf-8")
    docs = []
    for r in rows:
        spans = json.loads(r["spans"]) if isinstance(r["spans"], str) else r["spans"]
        docs.append(Doc(r["text"], [(s["start"], s["end"], s["label"]) for s in spans]))
    return docs


def is_caught(start: int, end: int, masked: list[tuple[int, int]]) -> bool:
    """At least half of text[start:end] lies inside masked spans."""
    covered = sum(max(0, min(end, m_end) - max(start, m_start)) for m_start, m_end in masked)
    return end > start and covered * 2 >= end - start


def score(docs: list[Doc], spans_for: Callable[[str], list[tuple[int, int]]], name: str) -> PiiScore:
    """Run a detector (text -> masked (start, end) spans) over the documents."""
    result = PiiScore(detector=name)
    start = time.perf_counter()
    for doc in docs:
        masked = sorted(spans_for(doc.text))
        result.docs += 1
        leaked = False
        for s, e, label in doc.spans:
            result.total[label] += 1
            if is_caught(s, e, masked):
                result.caught[label] += 1
            elif label in PERSONAL:
                leaked = True
        result.leaky_docs += leaked
        result.masked += len(masked)
        result.masked_on_pii += sum(1 for ms, me in masked if any(ms < e and s < me for s, e, _ in doc.spans))
    result.seconds = time.perf_counter() - start
    return result


def markdown_report(scores: list[PiiScore], min_count: int = 20) -> str:
    """Overall table plus recall per label (labels with >= min_count values)."""
    lines = [
        "| detector | recall (personal) | recall (all) | precision (lower bound) | leaky docs | ms / doc |",
        "|---|---|---|---|---|---|",
    ]
    for s in scores:
        lines.append(
            f"| {s.detector} | {s.recall(PERSONAL):.3f} | {s.recall():.3f} | {s.precision:.3f} | "
            f"{s.leak_rate:.1%} | {1000 * s.seconds / max(s.docs, 1):.0f} |"
        )
    labels = sorted({k for s in scores for k, n in s.total.items() if n >= min_count}, key=lambda k: -scores[0].total[k])
    lines += ["", "| label | values | " + " | ".join(s.detector for s in scores) + " |", "|---|---|" + "---|" * len(scores)]
    for label in labels:
        cells = [f"{s.caught[label] / s.total[label]:.2f}" if s.total[label] else "-" for s in scores]
        mark = " (personal)" if label in PERSONAL else ""
        lines.append(f"| {label}{mark} | {scores[0].total[label]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# The v0.3 setup, kept to measure against: its entity list and its four labels.
V03_ENTITIES = ("PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION", "NRP", "CREDIT_CARD", "IBAN_CODE", "IP_ADDRESS", "URL")
V03_FIELDS = {"Address": "ADDRESS", "Date of birth": "DATE_OF_BIRTH", "DOB": "DATE_OF_BIRTH", "Born": "DATE_OF_BIRTH"}
DETECTORS = ["v0.3", "presidio", "gliner", "presidio+gliner"]


def detector(name: str) -> Callable[[str], list[tuple[int, int]]]:
    """text -> masked (start, end) spans, through the real masking pipeline."""
    from mcp_rag.privacy.masking import final_spans, find_spans
    from mcp_rag.privacy.pii import detect_pii

    if name == "v0.3":
        found, fields = (lambda t: detect_pii(t, entities=V03_ENTITIES)), V03_FIELDS
    elif name == "presidio":
        found, fields = detect_pii, None
    elif name in ("gliner", "presidio+gliner"):
        from mcp_rag.privacy.gliner_detector import detect_gliner

        found = detect_gliner if name == "gliner" else (lambda t: detect_pii(t) + detect_gliner(t))
        fields = None
    else:
        raise ValueError(f"unknown detector {name!r} (choose {', '.join(DETECTORS)})")
    return lambda text: [(sp.start, sp.end) for sp in final_spans(text, find_spans(text, fields=fields, detector=found))]


def _get_json(url: str) -> dict:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")
