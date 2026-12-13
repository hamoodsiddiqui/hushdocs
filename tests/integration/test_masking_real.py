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
