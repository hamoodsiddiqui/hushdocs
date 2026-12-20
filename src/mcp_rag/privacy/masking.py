"""Replace PII with placeholders like <PERSON_1>, keeping a mapping (v0.3).

    masked, mapping = mask("Jane Doe emailed jane@example.com. Jane Doe called.")
    # masked  == "<PERSON_1> emailed <EMAIL_ADDRESS_1>. <PERSON_1> called."
    # mapping == {"<PERSON_1>": "Jane Doe", "<EMAIL_ADDRESS_1>": "jane@example.com"}

    restore("<PERSON_1> was emailed.", mapping)  # -> "Jane Doe was emailed."

The mapping is the secret: it must never be sent to the LLM. Restore
only in one controlled place, after the LLM has answered.
"""

import re
from dataclasses import replace

from mcp_rag.privacy.checks import is_false_alarm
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
# kind for that value. DATE_TIME detection is off (too noisy), so a date
# of birth is found by its label. Addresses: labels work in any country;
# v0.8 added a street-address regex for the English "12 Main Street"
# format on top (privacy/recognizers.py, measured in docs/pii-results.md).
# v0.8 also added name, phone, ID and account labels: on a form, the
# value after "Last name:" or "Account number:" is personal even when no
# model recognizes it (an unusual surname, a made-up looking number).
# Plain "Name:" is not a default: "Company name:" would match it.
DEFAULT_FIELDS = {
    "Address": "ADDRESS",
    "Date of birth": "DATE_OF_BIRTH",
    "DOB": "DATE_OF_BIRTH",
    "Born": "DATE_OF_BIRTH",
    "First name": "PERSON",
    "Last name": "PERSON",
    "Surname": "PERSON",
    "Given name": "PERSON",
    "Full name": "PERSON",
    "Phone": "PHONE_NUMBER",
    "Telephone": "PHONE_NUMBER",
    "Mobile": "PHONE_NUMBER",
    "SSN": "ID",
    "Social security number": "ID",
    "Passport number": "ID",
    "Driver's license number": "ID",
    "Account number": "ACCOUNT_NUMBER",
    "Routing number": "ACCOUNT_NUMBER",
    "IBAN": "IBAN_CODE",
    "PIN": "PIN",
    "Password": "PASSWORD",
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
    for kind, m in _field_matches(text, fields):
        value = m.group(1).rstrip(".,;").rstrip()
        if value:
            start = m.start(1)
            spans.append(PiiSpan(kind, start, start + len(value), 1.0, value))
    return spans


def label_ranges(text: str, fields: dict[str, str]) -> list[tuple[int, int]]:
    """(start, end) of each field label in `text`: the label, its colon and
    the whitespace up to the value."""
    return [(m.start(), m.start(1)) for _, m in _field_matches(text, fields)]


def cut_at_labels(text: str, spans: list[PiiSpan], labels: list[tuple[int, int]]) -> list[PiiSpan]:
    """`spans` with any field label cut out: a label is never PII.

    spaCy read "Jane Doe\nAddress" as one PERSON (PDF form lines have no
    punctuation between them), which hid the label and stored the wrong
    name. Cut, it becomes "Jane Doe".
    - The part before the label is kept; if there is none, the part after.
    - Surrounding whitespace is trimmed; a span left empty is dropped.
    """
    kept = []
    for span in spans:
        start, end = span.start, span.end
        for label_start, label_end in labels:
            if start < label_end and label_start < end:  # overlaps the label
                if start < label_start:
                    end = label_start
                else:
                    start = label_end
        piece = text[start:end] if start < end else ""
        if piece.strip():
            start += len(piece) - len(piece.lstrip())
            end -= len(piece) - len(piece.rstrip())
            kept.append(replace(span, start=start, end=end, text=text[start:end]))
    return kept


def _field_matches(text: str, fields: dict[str, str]):
    """(kind, match) for every labelled field; group 1 is the raw value."""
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
            yield kind, m


def name_parts(people: list[str]) -> list[str]:
    """The words of each name that identify someone on their own: "Ana de
    Silva" -> ["Ana", "Silva"]. Initials and lower-case words are left out."""
    words = [w.strip(".,") for name in people for w in name.split()]
    return list(dict.fromkeys(w for w in words if len(w) >= 2 and w[0].isupper()))


# A lone "Doe" gives way to any longer finding around it: "John Doe" is
# one name, not "John <PERSON_1>". (Detector findings score 0.4 or more.)
PART_SCORE = 0.3


def people_spans(text: str, people: list[str]) -> list[PiiSpan]:
    """PERSON spans for the chosen `people`, without any model.

    - The full name in any case, also broken over two lines.
    - Each part on its own ("Jane", "Doe"), but only capitalised or in
      capitals: a lower-case "will" is a word, not Will. Scored low, so a
      longer finding around it wins.
    """
    spans = [replace(s, kind="PERSON") for s in term_spans(text, people)]
    for part in name_parts(people):
        for m in re.finditer(rf"(?<!\w)(?:{re.escape(part)}|{re.escape(part.upper())})(?!\w)", text):
            spans.append(PiiSpan("PERSON", m.start(), m.end(), PART_SCORE, m.group(0)))
    return spans


def is_one_of(span: PiiSpan, people: list[str]) -> bool:
    """The detected name shares a word with a chosen person. "John Doe" does
    with "Jane Doe": possibly the same family, so it stays masked."""
    parts = {p.lower() for p in name_parts(people)}
    return any(w.lower() in parts for w in re.findall(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", span.text))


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


def drop_never(text: str, spans: list[PiiSpan], never: list[str]) -> list[PiiSpan]:
    """`spans` minus those lying inside an occurrence of a never-mask term.

        drop_never(text, spans, ["Chris Voss"])  # a book's author stays readable

    - Occurrences are found like always-mask terms (`term_spans`):
      case-insensitive, whole words, any whitespace between words.
    - Only spans *inside* an occurrence are dropped: "Voss" inside
      "Chris Voss" is kept as text, but a bigger span ("Chris Voss Jr")
      stays masked, and so does a lone "Voss" elsewhere.
    """
    allowed = [(s.start, s.end) for s in term_spans(text, list(never))]
    return [s for s in spans if not any(a <= s.start and s.end <= b for a, b in allowed)]


def mask_spans(
    text: str, spans: list[PiiSpan], mapping: Mapping | None = None, never: list[str] = ()
) -> tuple[str, Mapping]:
    """Replace each span with a placeholder; return (masked text, mapping).

    - The same value always gets the same placeholder, also across calls
      when the previous `mapping` is passed in (so a question and its
      chunks share placeholders). This holds even when detectors disagree
      on the kind ("X1234567" as ID and as PASSPORT): the text says it is
      one value, so the agent must see one placeholder. Its kind comes from
      the most confident finding (a user rule, score 1.0, beats a model).
    - Numbers count per kind in order of first appearance: <PERSON_1>, <PERSON_2>.
    - Every whole-word repeat of a known value is masked too (`add_repeats`).
    - Spans inside a `never` term are left as text (`drop_never`), checked
      after the repeats so a repeat can't bring them back.
    - The input mapping is not modified; an extended copy is returned.
    """
    mapping = dict(mapping or {})
    placeholder_for: dict[str, str] = {}
    for placeholder, value in mapping.items():
        placeholder_for.setdefault(value, placeholder)

    chosen = final_spans(text, spans, mapping, never)
    best_kind: dict[str, str] = {}
    for span in sorted(chosen, key=lambda s: -s.score):  # stable: ties keep reading order
        best_kind.setdefault(span.text, span.kind)

    parts, pos = [], 0
    for span in chosen:
        if span.text not in placeholder_for:
            kind = best_kind[span.text]
            number = sum(1 for p in mapping if _kind(p) == kind) + 1
            placeholder = f"<{kind}_{number}>"
            placeholder_for[span.text] = placeholder
            mapping[placeholder] = span.text
        parts += [text[pos : span.start], placeholder_for[span.text]]
        pos = span.end
    parts.append(text[pos:])
    return "".join(parts), mapping


def final_spans(
    text: str, spans: list[PiiSpan], mapping: Mapping | None = None, never: list[str] = ()
) -> list[PiiSpan]:
    """The spans that will really be masked: repeats added, `never` terms
    dropped, overlaps resolved. Used by mask_spans and the PII evaluation."""
    return resolve_overlaps(drop_never(text, add_repeats(text, spans, mapping or {}), list(never)))


# Words detectors flag that are never personal data on their own: the
# names of PII kinds ("What email does she use?": GLiNER tags "email" as
# an email address) and pronouns ("she" as a person; spaCy tags the
# label "Email:" as a person). Only detector findings are filtered: the
# user's own terms, patterns and fields are kept as written.
NOT_PII = frozenset(
    """email e-mail mail phone telephone mobile number address name names first last surname
    password pin iban swift account card date birth ssn passport id
    i me my you your he him his she her hers they them their we us our it""".split()
)


def is_generic_word(span: PiiSpan) -> bool:
    return span.text.strip(" .,:;").lower() in NOT_PII


def find_spans(
    text: str,
    terms: list[str] = (),
    patterns: dict[str, str] | None = None,
    fields: dict[str, str] | None = None,
    detector=None,
    kinds=None,
    people: list[str] = (),
) -> list[PiiSpan]:
    """Everything that should be masked, before cleanup: the detector's
    findings (default: Presidio's detect_pii) minus values that can't be
    what they are labelled as (privacy/checks.py), cut at field labels, plus
    the user's terms, patterns and labelled fields (None = DEFAULT_FIELDS).

    `kinds` (e.g. {"PERSON", "EMAIL_ADDRESS"}) keeps only detector findings
    of those kinds; None keeps all. The user's own terms, patterns and
    fields are always applied: they are explicit choices.

    `people` (e.g. ["Jane Doe"]) masks the names of those people only:
    other names found by a detector or a built-in label ("Last name:") are
    left readable. Every other kind (emails, phones, addresses) is still
    masked for everyone, because the text rarely says whose it is."""
    fields = DEFAULT_FIELDS if fields is None else fields
    people = list(people)
    found = [
        sp
        for sp in (detector or detect_pii)(text)
        if not is_generic_word(sp) and not is_false_alarm(sp) and (kinds is None or sp.kind in kinds)
    ]
    labelled = field_spans(text, fields)
    if people:
        built_in = {k: v for k, v in fields.items() if v == "PERSON" and DEFAULT_FIELDS.get(k) == v}
        own = {k: v for k, v in fields.items() if k not in built_in}
        found = [sp for sp in found if sp.kind != "PERSON" or is_one_of(sp, people)]
        labelled = field_spans(text, own) + [sp for sp in field_spans(text, built_in) if is_one_of(sp, people)]
    return (
        cut_at_labels(text, found, label_ranges(text, fields))
        + term_spans(text, list(terms))
        + pattern_spans(text, patterns or {})
        + labelled
        + people_spans(text, people)
    )


DETECTORS = ("auto", "presidio", "presidio+gliner", "none")


def no_detector(text: str) -> list[PiiSpan]:
    """The "none" detector: finds nothing, so only the user's rules mask."""
    return []


def detector_for(name: str | None):
    """text -> PiiSpans for a detector name; None (or "presidio") = detect_pii.

    - "none": no PII model at all; only mask_terms, patterns and fields.

    - "presidio+gliner": adds the GLiNER model (personal-value recall 0.81
      -> 0.94 on held-out data, docs/pii-results.md); fails clearly if
      GLiNER isn't installed.
    - "auto" (the default in mask.toml): presidio+gliner when GLiNER and
      its model are available, else presidio with a warning.
    """
    if name == "auto":
        from mcp_rag.privacy.gliner_detector import gliner_available

        name = "presidio+gliner" if gliner_available() else "presidio"
    if name == "none":
        return no_detector
    if name in (None, "presidio"):
        return None  # find_spans' default: detect_pii
    if name == "presidio+gliner":
        from mcp_rag.privacy.gliner_detector import detect_gliner

        return lambda text: detect_pii(text) + detect_gliner(text)
    raise ValueError(f"unknown PII detector {name!r} (choose {', '.join(DETECTORS)})")


def mask(
    text: str,
    mapping: Mapping | None = None,
    terms: list[str] = (),
    patterns: dict[str, str] | None = None,
    fields: dict[str, str] | None = None,
    never: list[str] = (),
    detector: str | None = None,
    kinds: list[str] | None = None,
    people: list[str] = (),
) -> tuple[str, Mapping]:
    """Detect PII in `text` (default entity kinds) and mask it, together
    with the user's always-mask `terms`, named regex `patterns` and
    labelled `fields` (None means DEFAULT_FIELDS; {} turns them off).
    Anything inside a `never` term stays as it is. `detector` picks the
    PII model(s) by name (see DETECTORS); `kinds` limits which detector
    kinds are masked (None = all); `people` limits which names are
    masked (empty = everyone's)."""
    kinds = None if kinds is None else set(kinds)
    spans = find_spans(text, terms, patterns, fields, detector=detector_for(detector), kinds=kinds, people=people)
    return mask_spans(text, spans, mapping, never)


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
