"""Masking with hand-made spans: no Presidio model needed."""

from mcp_rag.privacy.masking import mask_spans, resolve_overlaps
from mcp_rag.privacy.pii import PiiSpan


def span(text, value, kind, score=0.85, nth=0):
    """PiiSpan for the nth occurrence of `value` in `text`."""
    start = -1
    for _ in range(nth + 1):
        start = text.index(value, start + 1)
    return PiiSpan(kind, start, start + len(value), score, value)


TEXT = "Jane Doe emailed jane@example.com. Jane Doe called Bob."
SPANS = [
    span(TEXT, "Jane Doe", "PERSON"),
    span(TEXT, "jane@example.com", "EMAIL_ADDRESS", 1.0),
    span(TEXT, "Jane Doe", "PERSON", nth=1),
    span(TEXT, "Bob", "PERSON"),
]


def test_replaces_spans_with_numbered_placeholders():
    masked, mapping = mask_spans(TEXT, SPANS)

    assert masked == "<PERSON_1> emailed <EMAIL_ADDRESS_1>. <PERSON_1> called <PERSON_2>."
    assert mapping == {"<PERSON_1>": "Jane Doe", "<EMAIL_ADDRESS_1>": "jane@example.com", "<PERSON_2>": "Bob"}


def test_no_original_value_is_left_in_masked_text():
    masked, mapping = mask_spans(TEXT, SPANS)

    assert all(value not in masked for value in mapping.values())


def test_no_spans_leaves_text_unchanged():
    assert mask_spans("Nothing here.", []) == ("Nothing here.", {})


def test_spans_given_out_of_order_still_work():
    masked, _ = mask_spans(TEXT, list(reversed(SPANS)))

    assert masked.startswith("<PERSON_1> emailed")


def test_existing_mapping_is_reused_and_extended():
    """A question and its chunks must share placeholders."""
    _, mapping = mask_spans(TEXT, SPANS)
    question = "Where does Bob work, and who is Alice?"

    masked, new_mapping = mask_spans(
        question, [span(question, "Bob", "PERSON"), span(question, "Alice", "PERSON")], mapping
    )

    assert masked == "Where does <PERSON_2> work, and who is <PERSON_3>?"
    assert new_mapping["<PERSON_3>"] == "Alice"


def test_input_mapping_is_not_modified():
    _, mapping = mask_spans(TEXT, SPANS)
    before = dict(mapping)

    mask_spans("Alice", [PiiSpan("PERSON", 0, 5, 0.85, "Alice")], mapping)

    assert mapping == before


def test_same_text_different_kind_gets_different_placeholders():
    text = "Paris met Paris"
    spans = [PiiSpan("PERSON", 0, 5, 0.85, "Paris"), PiiSpan("LOCATION", 10, 15, 0.85, "Paris")]

    masked, _ = mask_spans(text, spans)

    assert masked == "<PERSON_1> met <LOCATION_1>"


# --- resolve_overlaps ---

def test_higher_score_wins_an_overlap():
    email = PiiSpan("EMAIL_ADDRESS", 0, 20, 1.0, "jane.doe@example.com")
    url_inside = PiiSpan("URL", 0, 7, 0.5, "jane.do")

    assert resolve_overlaps([url_inside, email]) == [email]


def test_equal_score_longer_span_wins():
    long = PiiSpan("LOCATION", 0, 13, 0.85, "New York City")
    short = PiiSpan("LOCATION", 4, 8, 0.85, "York")

    assert resolve_overlaps([short, long]) == [long]


def test_touching_spans_are_not_overlaps():
    a = PiiSpan("PERSON", 0, 4, 0.85, "Jane")
    b = PiiSpan("PERSON", 4, 7, 0.85, "Doe")

    assert resolve_overlaps([b, a]) == [a, b]


# --- repeats of a detected value ---

def test_repeat_missed_by_detection_is_masked_too():
    """Real document: 'Norway' detected twice, missed once."""
    text = "Born in Norway. Lives in Norway."
    only_first = [span(text, "Norway", "LOCATION")]

    masked, _ = mask_spans(text, only_first)

    assert masked == "Born in <LOCATION_1>. Lives in <LOCATION_1>."


def test_value_from_earlier_mapping_is_masked_without_detection():
    """The question names a person found in the chunks; NER missed it here."""
    _, mapping = mask_spans(TEXT, SPANS)

    masked, _ = mask_spans("What did Bob say?", [], mapping)

    assert masked == "What did <PERSON_2> say?"


def test_repeats_match_whole_words_only():
    text = "Bob met Bobby."
    masked, _ = mask_spans(text, [span(text, "Bob", "PERSON")])

    assert masked == "<PERSON_1> met Bobby."


def test_very_short_values_are_not_repeated():
    text = "Al said: All good, Al."
    masked, _ = mask_spans(text, [span(text, "Al", "PERSON")])

    assert masked == "<PERSON_1> said: All good, Al."
