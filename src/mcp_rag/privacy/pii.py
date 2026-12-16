"""Find personal information (PII) in text with Microsoft Presidio (v0.3).

Presidio combines a spaCy language model (names, places, nationalities)
with pattern recognizers (emails, phone numbers, card numbers, ...).
Everything runs locally: no text leaves the machine.

This piece only *finds* PII. Masking and restoring come next.
"""

from dataclasses import dataclass
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

from mcp_rag.privacy.recognizers import EXTRA_ENTITIES, extra_recognizers

SPACY_MODEL = "en_core_web_lg"

# The entity types we look for. Presidio knows more (mostly US/UK IDs
# like US_SSN); these are the ones that matter for documents like a CV.
# DATE_TIME is left out on purpose: it flags "30 days", "2017", "Monday",
# and masking those breaks ordinary questions. A date of birth needs its
# own rule (date + "born"/"date of birth" nearby), planned with custom
# masking. Pass entities=(..., "DATE_TIME") to include it anyway.
DEFAULT_ENTITIES = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "LOCATION",
    "NRP",  # nationality, religious or political group
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "URL",
) + EXTRA_ENTITIES  # v0.8: addresses, bank codes, accounts, PINs, US/UK IDs (docs/pii-results.md)

# Findings below this confidence are dropped.
MIN_SCORE = 0.4


@dataclass(frozen=True)
class PiiSpan:
    """One finding: `text[start:end]` is a `kind` (e.g. PERSON)."""

    kind: str
    start: int
    end: int
    score: float
    text: str


@lru_cache(maxsize=1)
def get_analyzer() -> AnalyzerEngine:
    """Build Presidio's analyzer once (loading spaCy takes ~1-2 s)."""
    nlp_engine = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
        }
    ).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    for recognizer in extra_recognizers():  # v0.8: addresses, SWIFT, accounts, PINs, IPv6
        analyzer.registry.add_recognizer(recognizer)
    return analyzer


def detect_pii(
    text: str,
    entities: tuple[str, ...] = DEFAULT_ENTITIES,
    min_score: float = MIN_SCORE,
) -> list[PiiSpan]:
    """All PII found in `text`, in reading order.

    Overlapping findings are all returned (e.g. a URL inside an email);
    deciding which one wins is the masking step's job.
    """
    if not text.strip():
        return []
    results = get_analyzer().analyze(text=text, entities=list(entities), language="en")
    spans = [
        PiiSpan(r.entity_type, r.start, r.end, round(r.score, 2), text[r.start : r.end])
        for r in results
        if r.score >= min_score
    ]
    return sorted(spans, key=lambda s: (s.start, -s.end))
