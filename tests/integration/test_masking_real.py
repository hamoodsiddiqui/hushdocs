"""mask() end to end with the real Presidio + spaCy model. Invented data."""

from mcp_rag.privacy.masking import mask


def test_mask_cv_like_text_end_to_end():
    text = "Jane Doe (jane.doe@example.com) lives in Lisbon. Contact Jane Doe by phone: +44 20 7946 0958."

    masked, mapping = mask(text)

    for value in ("Jane Doe", "jane.doe@example.com", "Lisbon", "7946 0958"):
        assert value not in masked
    assert masked.count("<PERSON_1>") == 2
    assert "<EMAIL_ADDRESS_1>" in masked
    assert "jane.do>" not in masked and "<URL_" not in masked  # URL inside the email lost the overlap
    assert mapping["<PERSON_1>"] == "Jane Doe"


def test_mask_with_always_mask_terms_end_to_end():
    text = "Jane Doe from Acme Corp leads Project Falcon in Lisbon."

    masked, mapping = mask(text, terms=["Acme Corp", "project falcon"])

    assert "Acme Corp" not in masked and "Project Falcon" not in masked
    assert "<CUSTOM_1>" in masked and "<CUSTOM_2>" in masked
    assert "<PERSON_1>" in masked


def test_mask_with_patterns_end_to_end():
    text = "Jane Doe (EMP-123456) works on invoice INV-2024-0042."

    masked, mapping = mask(text, patterns={"EMPLOYEE_ID": r"EMP-\d{6}", "INVOICE": r"INV-\d{4}-\d{4}"})

    assert masked.startswith("<PERSON_1> (<EMPLOYEE_ID_1>) works on invoice <INVOICE_1>")
    assert mapping["<EMPLOYEE_ID_1>"] == "EMP-123456"


CV_FORM = "Jane Doe\nAddress: 12 Baker Street, London NW1 6XE\nDate of birth: 12/03/1990\nBorn in Lisbon."


def test_mask_labelled_fields_on_by_default():
    masked, mapping = mask(CV_FORM)

    # spaCy reads "Jane Doe\nAddress" as one PERSON; the label is cut back out.
    assert masked.startswith("<PERSON_1>\nAddress: <ADDRESS_1>\n")
    assert mapping["<PERSON_1>"] == "Jane Doe"
    assert "Date of birth: <DATE_OF_BIRTH_1>\n" in masked
    assert mapping["<ADDRESS_1>"] == "12 Baker Street, London NW1 6XE"
    assert "Baker Street" not in masked and "12/03/1990" not in masked
    assert "Born in <LOCATION_1>." in masked  # prose "Born in" is not a field


def test_mask_labelled_fields_can_be_turned_off():
    masked, _ = mask(CV_FORM, fields={})

    assert "<ADDRESS_" not in masked and "12/03/1990" in masked


def test_mask_never_list_end_to_end():
    text = "Never Split the Difference was written by Chris Voss. Jane Doe from Lisbon recommended it."

    assert "Chris Voss" not in mask(text)[0]  # Presidio does flag the author

    masked, mapping = mask(text, never=["Chris Voss"])

    assert "Chris Voss" in masked
    assert "Jane Doe" not in masked and "Lisbon" not in masked
    assert "Chris Voss" not in mapping.values()


def test_no_hidden_value_survives_in_masked_text():
    text = (
        "Jane Doe (jane.doe@example.com, +44 20 7946 0958) lives in Lisbon.\n"
        "Address: 12 Baker Street, London\nDate of birth: 12/03/1990\n"
        "Her manager John Smith from Acme Corp approved EMP-123456."
    )

    masked, mapping = mask(text, terms=["Acme Corp"], patterns={"EMPLOYEE_ID": r"EMP-\d{6}"})

    assert len(mapping) >= 7
    for value in mapping.values():
        assert value not in masked, value
