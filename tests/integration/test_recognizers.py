"""v0.8 Presidio recognizers and form labels, with the real analyzer."""

import pytest

from mcp_rag.privacy.masking import final_spans, find_spans, mask
from mcp_rag.privacy.pii import DEFAULT_ENTITIES, detect_pii

ALL = DEFAULT_ENTITIES


def kinds(text):
    return {(s.kind, s.text) for s in detect_pii(text)}


@pytest.mark.parametrize(
    "text, value",
    [
        ("Ship to 64781 Hess Villages, Apt. 487 today.", "64781 Hess Villages, Apt. 487"),
        ("Office: 12 Baker Street, London.", "12 Baker Street"),
        ("Send it to PO Box 1234 please.", "PO Box 1234"),
    ],
)
def test_street_addresses(text, value):
    assert ("STREET_ADDRESS", value) in kinds(text)


def test_bank_codes_with_and_without_context():
    assert ("SWIFT_CODE", "BBKOGB2LXXX") in kinds("Ref BBKOGB2LXXX attached.")
    assert ("SWIFT_CODE", "DEUTDEFF") in kinds("Our SWIFT code is DEUTDEFF.")
    assert not any(k == "SWIFT_CODE" for k, _ in kinds("We bill ANNUALLY for SERVICES."))
    assert ("ACCOUNT_NUMBER", "GPTZ91601562274667") in kinds("Policy GPTZ91601562274667 is active.")


def test_pin_only_with_context():
    assert ("PIN", "4821") in kinds("Your PIN is 4821.")
    assert not any(k == "PIN" for k, _ in kinds("We sold 4821 units in 2025."))


def test_international_phone_and_ipv6_but_not_times():
    assert any(k == "PHONE_NUMBER" for k, _ in kinds("Call +1-800-123-4567 now."))
    assert ("IP_ADDRESS", "2001:db8::8a2e:370:7334") in kinds("Host 2001:db8::8a2e:370:7334 is up.")
    assert not any(k == "IP_ADDRESS" for k, _ in kinds("The call starts at 12:30:45 sharp."))


def test_new_form_labels_mask_their_values():
    masked, mapping = mask("Last Name: Lefort\nAccount Number: 0012-3344\nPassword: hunter2")
    assert set(mapping.values()) == {"Lefort", "0012-3344", "hunter2"}
    assert masked.startswith("Last Name: <PERSON_")


def test_company_name_label_is_not_a_person():
    assert "Acme Widgets" in mask("Company name: Acme Widgets")[0]


def test_find_and_final_spans_match_mask():
    text = "Jane Doe wrote. Jane Doe signed."
    spans = final_spans(text, find_spans(text))
    assert [s.text for s in spans] == ["Jane Doe", "Jane Doe"]
    assert mask(text)[0] == "<PERSON_1> wrote. <PERSON_1> signed."
