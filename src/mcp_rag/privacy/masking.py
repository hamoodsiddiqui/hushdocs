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


# A pattern's name becomes the placeholder kind, so it must look like
# one: capital letters, digits and underscores, starting with a letter.
PATTERN_NAME = re.compile(r"[A-Z][A-Z0-9_]*")


def pattern_spans(text: str, patterns: dict[str, str]) -> list[PiiSpan]:
    r"""Spans for every match of the user's named regex `patterns`.

        pattern_spans(text, {"EMPLOYEE_ID": r"EMP-\d{6}"})  # -> <EMPLOYEE_ID_1>

    - The name becomes the placeholder kind, so the LLM still knows what
      kind of thing was hidden.
    - A bad name or a broken regex raises ValueError right away, instead
      of silently masking nothing.
    - Case-sensitive unless the pattern says otherwise, e.g. "(?i)emp-\d+".
    - Empty matches are skipped. Score 1.0: the user's choice wins overlaps.
    """
    spans = []
    for name, regex in patterns.items():
        if not PATTERN_NAME.fullmatch(name):
            raise ValueError(
                f"pattern name {name!r} must be capital letters, digits or _ (e.g. EMPLOYEE_ID)"
            )
        try:
            compiled = re.compile(regex)
        except re.error as err:
            raise ValueError(f"pattern {name} is not a valid regex: {err}") from err
        for m in compiled.finditer(text):
            if m.end() > m.start():
                spans.append(PiiSpan(name, m.start(), m.end(), 1.0, m.group(0)))
    return spans


# Labels whose value is personal on CVs and forms, and the placeholder
# kind for that value. Presidio has no street-address recognizer, and
# DATE_TIME is off (too noisy), so these fill both gaps. A general
# address regex was rejected: formats differ by country, labels don't.
DEFAULT_FIELDS = {
    "Address": "ADDRESS",
    "Date of birth": "DATE_OF_BIRTH",
    "DOB": "DATE_OF_BIRTH",
    "Born": "DATE_OF_BIRTH",
}


def field_spans(text: str, fields: dict[str, str]) -> list[PiiSpan]:
    """Spans for the value after each labelled field, e.g. "DOB: 12/03/1990".

        field_spans(text, {"Address": "ADDRESS"})  # "Address: <ADDRESS_1>"

    - The label must be followed by ":", so "Born in Lisbon" in a sentence
      is left alone; only form-style "Born: 1990" counts.
    - Only the value is masked; the label stays, so the LLM still knows
      what was there.
    - The value runs to the end of its line. If nothing follows the colon
      on that line (PDFs often put the value below), the next non-empty
      line is taken instead.
    - Labels are case-insensitive, whole words, any whitespace between
      words. Trailing ".,;" is not part of the value.
    - A bad kind raises ValueError. Score 1.0: the user's choice wins.
    """
    spans = []
    for label, kind in fields.items():
        if not PATTERN_NAME.fullmatch(kind):
            raise ValueError(f"field kind {kind!r} must be capital letters, digits or _ (e.g. ADDRESS)")
        words = label.split()
        if not words:
            continue
        name = r"\s+".join(re.escape(w) for w in words)
        # \s* after the colon may cross a newline; [^\n]* then stays on one line.
        regex = rf"(?<!\w){name}[ \t]*:\s*([^\n]*\S)"
        for m in re.finditer(regex, text, flags=re.IGNORECASE):
            value = m.group(1).rstrip(".,;").rstrip()
            if value:
                start = m.start(1)
                spans.append(PiiSpan(kind, start, start + len(value), 1.0, value))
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


def mask(
    text: str,
    mapping: Mapping | None = None,
    terms: list[str] = (),
    patterns: dict[str, str] | None = None,
    fields: dict[str, str] | None = None,
) -> tuple[str, Mapping]:
    """Detect PII in `text` (default entity kinds) and mask it, together
    with the user's always-mask `terms`, named regex `patterns` and
    labelled `fields` (None means DEFAULT_FIELDS; {} turns them off)."""
    spans = (
        detect_pii(text)
        + term_spans(text, list(terms))
        + pattern_spans(text, patterns or {})
        + field_spans(text, DEFAULT_FIELDS if fields is None else fields)
    )
    return mask_spans(text, spans, mapping)


# What a placeholder looks like: <PERSON_1>, <EMAIL_ADDRESS_12>.
PLACEHOLDER = re.compile(r"<[A-Z][A-Z0-9_]*_\d+>")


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
