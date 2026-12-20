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


def test_same_text_different_kind_shares_one_placeholder():
    # The text has one value twice; two placeholders would tell the agent
    # they differ. Equal scores: the first finding's kind is used.
    text = "Paris met Paris"
    spans = [PiiSpan("PERSON", 0, 5, 0.85, "Paris"), PiiSpan("LOCATION", 10, 15, 0.85, "Paris")]

    masked, mapping = mask_spans(text, spans)

    assert masked == "<PERSON_1> met <PERSON_1>"
    assert mapping == {"<PERSON_1>": "Paris"}


def test_shared_placeholder_takes_the_most_confident_kind():
    # Found on its own line by a model (ID, 0.6) and after "Passport no:"
    # by a user field (PASSPORT, 1.0): the user's kind names it.
    text = "Passport no\nX1234567\nPassport no: X1234567"
    spans = [span(text, "X1234567", "ID", 0.6), span(text, "X1234567", "PASSPORT", 1.0, nth=1)]

    masked, mapping = mask_spans(text, spans)

    assert masked == "Passport no\n<PASSPORT_1>\nPassport no: <PASSPORT_1>"
    assert mapping == {"<PASSPORT_1>": "X1234567"}


def test_value_already_in_mapping_keeps_its_placeholder_under_another_kind():
    text = "Contact Jordan"
    masked, _ = mask_spans(text, [span(text, "Jordan", "LOCATION")], {"<PERSON_1>": "Jordan"})

    assert masked == "Contact <PERSON_1>"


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


# --- restore ---

from mcp_rag.privacy.masking import restore  # noqa: E402


def test_restore_undoes_mask():
    masked, mapping = mask_spans(TEXT, SPANS)

    assert restore(masked, mapping) == TEXT


def test_restore_works_on_new_text_like_an_answer():
    _, mapping = mask_spans(TEXT, SPANS)

    answer = "<PERSON_2> was called by <PERSON_1>, who wrote from <EMAIL_ADDRESS_1>."
    assert restore(answer, mapping) == "Bob was called by Jane Doe, who wrote from jane@example.com."


def test_unknown_placeholder_is_left_as_is():
    _, mapping = mask_spans(TEXT, SPANS)

    assert restore("<PERSON_9> and <PERSON_1>", mapping) == "<PERSON_9> and Jane Doe"


def test_double_digit_placeholders_are_not_confused():
    mapping = {"<PERSON_1>": "Ann", "<PERSON_10>": "Ben"}

    assert restore("<PERSON_10> met <PERSON_1>", mapping) == "Ben met Ann"


def test_restored_value_is_not_restored_again():
    mapping = {"<PERSON_1>": "<PERSON_2>", "<PERSON_2>": "Ben"}

    assert restore("<PERSON_1>", mapping) == "<PERSON_2>"


def test_text_without_placeholders_is_unchanged():
    assert restore("Nothing to do <here>.", {"<PERSON_1>": "Ann"}) == "Nothing to do <here>."


def test_restore_is_deterministic():
    _, mapping = mask_spans(TEXT, SPANS)
    answer = "<PERSON_1> and <PERSON_2>"

    assert restore(answer, mapping) == restore(answer, mapping)


# --- always-mask terms (term_spans) ---

from mcp_rag.privacy.masking import CUSTOM, term_spans  # noqa: E402


def test_term_is_found_case_insensitively():
    text = "Acme Corp signed. ACME CORP paid. acme corp left."

    spans = term_spans(text, ["Acme Corp"])

    assert [text[s.start : s.end] for s in spans] == ["Acme Corp", "ACME CORP", "acme corp"]
    assert all(s.kind == CUSTOM and s.score == 1.0 and s.text == "Acme Corp" for s in spans)


def test_term_matches_whole_words_only():
    text = "Acmes and NotAcme and Acme."

    spans = term_spans(text, ["Acme"])

    assert [(s.start, text[s.start : s.end]) for s in spans] == [(22, "Acme")]


def test_term_split_over_a_line_break_still_matches():
    text = "contract with Acme\nCorp in 2024"

    spans = term_spans(text, ["Acme Corp"])

    assert len(spans) == 1
    assert text[spans[0].start : spans[0].end] == "Acme\nCorp"


def test_blank_terms_are_ignored():
    assert term_spans("anything", ["", "   "]) == []


def test_terms_with_regex_characters_are_literal():
    text = "Budget is $2.4M, not $2x4M."

    spans = term_spans(text, ["$2.4M"])

    assert [text[s.start : s.end] for s in spans] == ["$2.4M"]


def test_case_variants_share_one_placeholder():
    text = "Acme Corp signed. ACME CORP paid."

    masked, mapping = mask_spans(text, term_spans(text, ["Acme Corp"]))

    assert masked == "<CUSTOM_1> signed. <CUSTOM_1> paid."
    assert mapping == {"<CUSTOM_1>": "Acme Corp"}


def test_term_wins_overlap_with_detected_person():
    text = "Paid by Jane Doe Consulting."
    person = span(text, "Jane Doe", "PERSON")
    spans = [person] + term_spans(text, ["Jane Doe Consulting"])

    masked, _ = mask_spans(text, spans)

    assert masked == "Paid by <CUSTOM_1>."


def test_terms_and_detected_pii_mask_together():
    text = "Jane Doe leads Project Falcon."
    spans = [span(text, "Jane Doe", "PERSON")] + term_spans(text, ["Project Falcon"])

    masked, mapping = mask_spans(text, spans)

    assert masked == "<PERSON_1> leads <CUSTOM_1>."
    assert restore(masked, mapping) == text


# --- named patterns (pattern_spans) ---

import pytest  # noqa: E402

from mcp_rag.privacy.masking import pattern_spans  # noqa: E402


def test_pattern_matches_become_named_placeholders():
    text = "EMP-123456 reported to EMP-654321. EMP-123456 again."

    masked, mapping = mask_spans(text, pattern_spans(text, {"EMPLOYEE_ID": r"EMP-\d{6}"}))

    assert masked == "<EMPLOYEE_ID_1> reported to <EMPLOYEE_ID_2>. <EMPLOYEE_ID_1> again."
    assert mapping == {"<EMPLOYEE_ID_1>": "EMP-123456", "<EMPLOYEE_ID_2>": "EMP-654321"}


def test_several_patterns_at_once():
    text = "Invoice INV-77 for case C2024/15."
    spans = pattern_spans(text, {"INVOICE": r"INV-\d+", "CASE": r"C\d{4}/\d+"})

    masked, _ = mask_spans(text, spans)

    assert masked == "Invoice <INVOICE_1> for case <CASE_1>."


def test_patterns_are_case_sensitive_unless_asked():
    text = "EMP-1 and emp-2"

    assert len(pattern_spans(text, {"EMP": r"EMP-\d"})) == 1
    assert len(pattern_spans(text, {"EMP": r"(?i)emp-\d"})) == 2


def test_name_with_digits_restores_correctly():
    text = "Code AB12 here."
    masked, mapping = mask_spans(text, pattern_spans(text, {"CODE2": r"AB\d\d"}))

    assert masked == "Code <CODE2_1> here."
    assert restore(masked, mapping) == text


@pytest.mark.parametrize("name", ["employee_id", "1ID", "EMP-ID", ""])
def test_bad_pattern_name_raises(name):
    with pytest.raises(ValueError, match="pattern name"):
        pattern_spans("x", {name: r"x"})


def test_broken_regex_raises_clear_error():
    with pytest.raises(ValueError, match="EMP is not a valid regex"):
        pattern_spans("x", {"EMP": r"EMP-(\d"})


def test_empty_matches_are_skipped():
    assert pattern_spans("abc", {"NOTHING": r"\d*"}) == []


def test_pattern_wins_overlap_with_detected_pii():
    text = "Ticket JANE-42 opened."
    spans = [span(text, "JANE", "PERSON")] + pattern_spans(text, {"TICKET": r"[A-Z]+-\d+"})

    masked, _ = mask_spans(text, spans)

    assert masked == "Ticket <TICKET_1> opened."


# --- labelled fields (field_spans) ---

from mcp_rag.privacy.masking import DEFAULT_FIELDS, field_spans  # noqa: E402


def test_field_value_is_masked_and_label_kept():
    text = "Name: Jane\nAddress: 12 Baker Street, London\nNotes: none"

    masked, mapping = mask_spans(text, field_spans(text, DEFAULT_FIELDS))

    assert masked == "Name: Jane\nAddress: <ADDRESS_1>\nNotes: none"
    assert mapping == {"<ADDRESS_1>": "12 Baker Street, London"}


@pytest.mark.parametrize(
    "line",
    ["Date of birth: 12/03/1990", "DATE OF BIRTH: 12/03/1990", "DOB: 12/03/1990", "dob : 12/03/1990", "Born: 12/03/1990"],
)
def test_birth_labels_give_date_of_birth(line):
    spans = field_spans(line, DEFAULT_FIELDS)

    assert [(s.kind, s.text) for s in spans] == [("DATE_OF_BIRTH", "12/03/1990")]


def test_label_without_colon_is_ignored():
    assert field_spans("Born in Lisbon. Her address is secret.", DEFAULT_FIELDS) == []


def test_label_must_be_a_whole_word():
    assert field_spans("Reborn: yes\nIPaddress: 10.0.0.1", DEFAULT_FIELDS) == []


def test_value_on_next_line_is_taken():
    text = "Address:\n  12 Baker Street\nNotes: none"

    spans = field_spans(text, DEFAULT_FIELDS)

    assert [s.text for s in spans] == ["12 Baker Street"]


def test_trailing_punctuation_and_spaces_stay_out():
    text = "DOB: 12 March 1990.   \nok"

    assert [s.text for s in field_spans(text, DEFAULT_FIELDS)] == ["12 March 1990"]


def test_label_words_may_be_split_over_lines():
    text = "Date of\nbirth: 1 May 2001"

    assert [s.text for s in field_spans(text, DEFAULT_FIELDS)] == ["1 May 2001"]


def test_empty_label_is_skipped_and_nothing_after_colon_gives_nothing():
    assert field_spans("Address:", {"": "X", "Address": "ADDRESS"}) == []


def test_bad_field_kind_raises():
    with pytest.raises(ValueError, match="field kind"):
        field_spans("x", {"Address": "address"})


def test_field_wins_overlap_with_detected_location():
    text = "Address: 5 Main Road, Oslo"
    spans = [span(text, "Oslo", "LOCATION")] + field_spans(text, DEFAULT_FIELDS)

    masked, _ = mask_spans(text, spans)

    assert masked == "Address: <ADDRESS_1>"


# --- cutting labels out of detected spans (label_ranges, cut_at_labels) ---

from mcp_rag.privacy.masking import cut_at_labels, label_ranges  # noqa: E402


def test_label_ranges_cover_label_colon_and_spaces():
    text = "Name: Jane\nAddress:  12 Baker Street"

    (start, end), = label_ranges(text, DEFAULT_FIELDS)

    assert text[start:end] == "Address:  "


def test_label_ranges_need_a_value():
    assert label_ranges("Address:", DEFAULT_FIELDS) == []


def test_name_that_swallowed_the_next_label_is_cut():
    text = "Jane Doe\nAddress: 12 Baker Street"
    glued = span(text, "Jane Doe\nAddress", "PERSON")

    (cut,) = cut_at_labels(text, [glued], label_ranges(text, DEFAULT_FIELDS))

    assert (cut.kind, cut.text, cut.score) == ("PERSON", "Jane Doe", glued.score)
    assert text[cut.start : cut.end] == "Jane Doe"


def test_span_starting_at_label_keeps_part_after_it():
    text = "Address: Lisbon"
    found = span(text, "Address: Lisbon", "LOCATION")

    (cut,) = cut_at_labels(text, [found], label_ranges(text, DEFAULT_FIELDS))

    assert cut.text == "Lisbon"


def test_span_inside_label_is_dropped():
    text = "Date of birth: 1 May 2001"

    assert cut_at_labels(text, [span(text, "Date of birth", "DATE_TIME")], label_ranges(text, DEFAULT_FIELDS)) == []


def test_spans_away_from_labels_are_unchanged():
    text = "Jane Doe lives here.\nDOB: 1 May 2001"
    spans = [span(text, "Jane Doe", "PERSON")]

    assert cut_at_labels(text, spans, label_ranges(text, DEFAULT_FIELDS)) == spans


def test_cut_then_mask_keeps_label_and_real_name():
    text = "Jane Doe\nAddress: 12 Baker Street\nJane Doe signed."
    detected = [span(text, "Jane Doe\nAddress", "PERSON")]
    spans = cut_at_labels(text, detected, label_ranges(text, DEFAULT_FIELDS)) + field_spans(text, DEFAULT_FIELDS)

    masked, mapping = mask_spans(text, spans)

    assert masked == "<PERSON_1>\nAddress: <ADDRESS_1>\n<PERSON_1> signed."
    assert mapping["<PERSON_1>"] == "Jane Doe"


# --- never-mask list (drop_never, mask_spans(never=)) ---

from mcp_rag.privacy.masking import drop_never  # noqa: E402

BOOK = "Never Split the Difference by Chris Voss. Jane Doe liked it."
BOOK_SPANS = [span(BOOK, "Chris Voss", "PERSON"), span(BOOK, "Jane Doe", "PERSON")]


def test_never_term_stays_readable_others_masked():
    masked, mapping = mask_spans(BOOK, BOOK_SPANS, never=["Chris Voss"])

    assert masked == "Never Split the Difference by Chris Voss. <PERSON_1> liked it."
    assert mapping == {"<PERSON_1>": "Jane Doe"}


def test_never_is_case_insensitive_and_spans_line_breaks():
    text = "by Chris\nVoss today"

    assert drop_never(text, [span(text, "Chris\nVoss", "PERSON")], ["chris voss"]) == []


def test_part_of_a_never_term_is_kept_but_lone_repeat_is_masked():
    text = "Chris Voss wrote it. Voss agreed."
    lone = span(text, "Voss", "PERSON", nth=1)

    masked, _ = mask_spans(text, [lone], never=["Chris Voss"])

    # add_repeats finds "Voss" inside "Chris Voss" too; never removes only that one
    assert masked == "Chris Voss wrote it. <PERSON_1> agreed."


def test_span_bigger_than_never_term_stays_masked():
    text = "Chris Voss Jr called."
    bigger = span(text, "Chris Voss Jr", "PERSON")

    assert drop_never(text, [bigger], ["Chris Voss"]) == [bigger]


def test_never_beats_an_always_mask_term():
    text = "Acme Corp and Acme Labs."
    spans = term_spans(text, ["Acme Corp", "Acme Labs"])

    masked, _ = mask_spans(text, spans, never=["Acme Labs"])

    assert masked == "<CUSTOM_1> and Acme Labs."


def test_never_value_from_earlier_mapping_is_not_masked():
    masked, mapping = mask_spans("Chris Voss again.", [], {"<PERSON_1>": "Chris Voss"}, never=["Chris Voss"])

    assert masked == "Chris Voss again."
    assert mapping == {"<PERSON_1>": "Chris Voss"}


def test_empty_never_list_changes_nothing():
    assert drop_never(BOOK, BOOK_SPANS, []) == BOOK_SPANS


def test_unknown_detector_name_is_refused():
    from mcp_rag.privacy.masking import detector_for

    assert detector_for(None) is None and detector_for("presidio") is None
    with pytest.raises(ValueError, match="unknown PII detector"):
        detector_for("regex")


def test_none_detector_finds_nothing():
    from mcp_rag.privacy.masking import detector_for, no_detector

    assert detector_for("none") is no_detector
    assert no_detector("Jane Doe, jane@example.com") == []


def test_none_detector_masks_only_user_rules():
    from mcp_rag.privacy.masking import mask

    masked, _ = mask("Jane Doe is STU-48213", detector="none", fields={}, patterns={"STUDENT_ID": r"STU-\d{5}"})

    assert masked == "Jane Doe is <STUDENT_ID_1>"


def test_kinds_keep_only_those_detector_findings():
    from mcp_rag.privacy.masking import find_spans

    text = "Jane Doe, jane@example.com, Acme"

    def detector(t):
        return [span(t, "Jane Doe", "PERSON"), span(t, "jane@example.com", "EMAIL_ADDRESS", 1.0)]

    found = find_spans(text, terms=["Acme"], fields={}, detector=detector, kinds={"EMAIL_ADDRESS"})

    assert sorted(s.kind for s in found) == ["CUSTOM", "EMAIL_ADDRESS"]  # the user's term always stays


def test_kinds_none_keeps_every_finding():
    from mcp_rag.privacy.masking import find_spans

    text = "Jane Doe, jane@example.com"

    def detector(t):
        return [span(t, "Jane Doe", "PERSON"), span(t, "jane@example.com", "EMAIL_ADDRESS", 1.0)]

    assert len(find_spans(text, fields={}, detector=detector, kinds=None)) == 2


def test_mask_passes_kinds_through(monkeypatch):
    from mcp_rag.privacy import masking

    text = "Jane Doe, jane@example.com"
    monkeypatch.setattr(
        masking,
        "detector_for",
        lambda name: lambda t: [span(t, "Jane Doe", "PERSON"), span(t, "jane@example.com", "EMAIL_ADDRESS", 1.0)],
    )

    masked, _ = masking.mask(text, fields={}, kinds=["PERSON"])

    assert masked == "<PERSON_1>, jane@example.com"


def test_auto_detector_falls_back_without_gliner(monkeypatch):
    from mcp_rag.privacy import gliner_detector
    from mcp_rag.privacy.masking import detector_for

    monkeypatch.setattr(gliner_detector, "gliner_available", lambda: False)
    assert detector_for("auto") is None  # Presidio only
    monkeypatch.setattr(gliner_detector, "gliner_available", lambda: True)
    assert callable(detector_for("auto"))


def test_generic_words_found_by_a_detector_are_not_masked():
    from mcp_rag.privacy.masking import find_spans
    from mcp_rag.privacy.pii import PiiSpan

    def fake_detector(text):
        def span(kind, word):
            return PiiSpan(kind, text.index(word), text.index(word) + len(word), 0.8, word)

        return [span("EMAIL_ADDRESS", "email"), span("PERSON", "she"), span("PERSON", "Jane Doe")]

    spans = find_spans("What email does she or Jane Doe use?", detector=fake_detector)

    assert [s.text for s in spans] == ["Jane Doe"]


def test_users_own_terms_are_kept_even_if_generic():
    from mcp_rag.privacy.masking import find_spans

    spans = find_spans("Reset the password now.", terms=["password"], detector=lambda text: [])

    assert [s.text for s in spans] == ["password"]


def test_file_names_are_masked_like_text():
    from mcp_rag.privacy.session import MaskSession

    s = MaskSession()
    first = s.mask("Jane Doe wrote this.")
    name = s.mask_name("Jane_Doe_CV.pdf")

    assert first == "<PERSON_1> wrote this." and name == "<PERSON_1> CV.pdf"  # same person, same placeholder
    assert s.mask_name("northwind_handbook.pdf") == "northwind_handbook.pdf"  # nothing to mask: unchanged


def test_file_name_extension_is_never_masked():
    from mcp_rag.privacy.rules import MaskRules
    from mcp_rag.privacy.session import MaskSession

    s = MaskSession(MaskRules(terms=("Acme",)))

    assert s.mask_name("Acme_report.pdf") == "<CUSTOM_1> report.pdf"
    assert s.mask_name("README") == "README"


from mcp_rag.privacy.masking import find_spans, is_one_of, name_parts, people_spans  # noqa: E402


def names(text, *found):
    return lambda t: [span(text, w, "PERSON") for w in found]


def masked_for(text, people, *found, **kw):
    spans = find_spans(text, people=people, detector=names(text, *found), **kw)
    return mask_spans(text, spans)[0]


def test_people_masks_only_the_chosen_names():
    text = "Jane Doe met Omar Hill."
    assert masked_for(text, ["Jane Doe"], "Jane Doe", "Omar Hill") == "<PERSON_1> met Omar Hill."
    assert masked_for(text, [], "Jane Doe", "Omar Hill") == "<PERSON_1> met <PERSON_2>."


def test_people_are_masked_even_when_the_detector_misses_them():
    text = "JANE DOE\nJane called. Ms Doe left. Jane\nDoe signed."
    out = masked_for(text, ["Jane Doe"])
    assert "jane" not in out.lower() and "doe" not in out.lower()


def test_people_parts_need_a_capital():
    assert masked_for("Will said he will go.", ["Will Hunt"]) == "<PERSON_1> said he will go."


def test_people_keeps_names_that_share_a_word_masked():
    assert masked_for("John Doe called.", ["Jane Doe"], "John Doe") == "<PERSON_1> called."


def test_people_leaves_other_kinds_masked_for_everyone():
    text = "Omar Hill, omar@example.com"
    found = lambda t: [span(text, "Omar Hill", "PERSON"), span(text, "omar@example.com", "EMAIL_ADDRESS")]  # noqa: E731
    out, _ = mask_spans(text, find_spans(text, people=["Jane Doe"], detector=found))
    assert out == "Omar Hill, <EMAIL_ADDRESS_1>"


def test_people_applies_to_built_in_name_labels_but_not_your_own():
    text = "Last name: Hill\nWitness: Hill"
    assert masked_for(text, ["Jane Doe"]) == text
    own = {**DEFAULT_FIELDS, "Witness": "PERSON"}
    assert masked_for("Witness: Omar", ["Jane Doe"], fields=own) == "Witness: <PERSON_1>"


def test_name_parts_skip_initials_and_small_words():
    assert name_parts(["Ana M. de Silva", "Jane Silva"]) == ["Ana", "Silva", "Jane"]


def test_is_one_of_compares_whole_words():
    text = "Janet Doering"
    assert not is_one_of(span(text, text, "PERSON"), ["Jane Doe"])


def test_people_spans_empty_list_finds_nothing():
    assert people_spans("Jane Doe", []) == []
