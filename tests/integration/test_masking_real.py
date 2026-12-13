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
