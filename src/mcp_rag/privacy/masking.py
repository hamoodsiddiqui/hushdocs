"""Replace PII with placeholders like <PERSON_1>, keeping a mapping (v0.3).

    masked, mapping = mask("Jane Doe emailed jane@example.com. Jane Doe called.")
    # masked  == "<PERSON_1> emailed <EMAIL_ADDRESS_1>. <PERSON_1> called."
    # mapping == {"<PERSON_1>": "Jane Doe", "<EMAIL_ADDRESS_1>": "jane@example.com"}

    restore("<PERSON_1> was emailed.", mapping)  # -> "Jane Doe was emailed."

The mapping is the secret: it must never be sent to the LLM. Restore
only in one controlled place, after the LLM has answered.
"""

import re

from mcp_rag.privacy.pii import PiiSpan, detect_pii

Mapping = dict[str, str]  # placeholder -> original value

# Values shorter than this are not searched for elsewhere in the text
# (masking every "Al" or "Li" would wreck ordinary words).
MIN_REPEAT_LENGTH = 3


# Placeholder kind for the user's own terms: <CUSTOM_1>, <CUSTOM_2>.
CUSTOM = "CUSTOM"


def term_spans(text: str, terms: list[str]) -> list[PiiSpan]:
    """Spans for every occurrence of the user's always-mask `terms`.

    - Case-insensitive and whole words only ("Acme" matches "ACME", not
      "Acmes").
    - Any whitespace between words matches, because PDFs often break a
      name over two lines ("Acme\nCorp").
    - Each span's `text` is the term as the user wrote it, so all case
      variants share one placeholder (restore gives back that spelling).
    - Score 1.0: the user's choice beats any detector in an overlap.
    """
    spans = []
    for term in terms:
        words = term.split()
        if not words:
            continue
        pattern = r"\s+".join(re.escape(w) for w in words)
        for m in re.finditer(rf"(?<!\w){pattern}(?!\w)", text, flags=re.IGNORECASE):
            spans.append(PiiSpan(CUSTOM, m.start(), m.end(), 1.0, " ".join(words)))
    return spans


def add_repeats(text: str, spans: list[PiiSpan], mapping: Mapping | None = None) -> list[PiiSpan]:
    """`spans` plus every other whole-word occurrence of a detected value.

    NER decides per sentence: on a real document "Norway" was found twice
    and missed once. Once a value is known to be PII (found in this text,
    or already in `mapping` from earlier text), all its occurrences are.
    Exact case only.
    """
    known = {(s.kind, s.text): s.score for s in spans}
    for placeholder, value in (mapping or {}).items():
        known.setdefault((_kind(placeholder), value), 1.0)

    covered = {(s.start, s.end) for s in spans}
    extra = []
    for (kind, value), score in known.items():
        if len(value) < MIN_REPEAT_LENGTH:
            continue
        for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text):
            if (m.start(), m.end()) not in covered:
                extra.append(PiiSpan(kind, m.start(), m.end(), score, value))
    return spans + extra


def resolve_overlaps(spans: list[PiiSpan]) -> list[PiiSpan]:
    """Keep non-overlapping spans: higher score wins, then the longer one.

    Example: the URL recognizer also flags "jane.do" inside the email
    "jane.doe@example.com"; the email (score 1.0) beats the URL (0.5).
    Returned in reading order.
    """
    kept: list[PiiSpan] = []
    for span in sorted(spans, key=lambda s: (-s.score, -(s.end - s.start), s.start)):
        if all(span.end <= k.start or span.start >= k.end for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)


def mask_spans(text: str, spans: list[PiiSpan], mapping: Mapping | None = None) -> tuple[str, Mapping]:
    """Replace each span with a placeholder; return (masked text, mapping).

    - The same kind + value always gets the same placeholder, also across
      calls when the previous `mapping` is passed in (so a question and its
      chunks share placeholders).
    - Numbers count per kind in order of first appearance: <PERSON_1>, <PERSON_2>.
    - Every whole-word repeat of a known value is masked too (`add_repeats`).
    - The input mapping is not modified; an extended copy is returned.
    """
    mapping = dict(mapping or {})
    placeholder_for = {(_kind(p), value): p for p, value in mapping.items()}

    parts, pos = [], 0
    for span in resolve_overlaps(add_repeats(text, spans, mapping)):
        key = (span.kind, span.text)
        if key not in placeholder_for:
            number = sum(1 for p in mapping if _kind(p) == span.kind) + 1
            placeholder = f"<{span.kind}_{number}>"
            placeholder_for[key] = placeholder
            mapping[placeholder] = key[1]
        parts += [text[pos : span.start], placeholder_for[key]]
        pos = span.end
    parts.append(text[pos:])
    return "".join(parts), mapping


def mask(text: str, mapping: Mapping | None = None, terms: list[str] = ()) -> tuple[str, Mapping]:
    """Detect PII in `text` (default entity kinds) and mask it, together
    with the user's always-mask `terms`."""
    return mask_spans(text, detect_pii(text) + term_spans(text, list(terms)), mapping)


# What a placeholder looks like: <PERSON_1>, <EMAIL_ADDRESS_12>.
PLACEHOLDER = re.compile(r"<[A-Z][A-Z_]*_\d+>")


def restore(text: str, mapping: Mapping) -> str:
    """Put the real values back: every placeholder found in `mapping` is
    replaced by its original value.

    - One pass over the text, so a restored value is never itself
      restored again (even if it looks like a placeholder).
    - A placeholder that is not in `mapping` (e.g. invented by the LLM)
      is left as it is: guessing a value could show the wrong person.
    """
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def _kind(placeholder: str) -> str:
    """"<EMAIL_ADDRESS_2>" -> "EMAIL_ADDRESS"."""
    return placeholder[1:-1].rsplit("_", 1)[0]
