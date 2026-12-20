"""Findings that can't be what they are labelled as are dropped; anything
that could be personal stays masked."""

import pytest

from mcp_rag.privacy.checks import is_blank, is_code_name, is_false_alarm, is_role
from mcp_rag.privacy.masking import find_spans, mask_spans
from mcp_rag.privacy.pii import PiiSpan


def finding(kind, text):
    return PiiSpan(kind, 0, len(text), 0.9, text)


@pytest.mark.parametrize("text", ["Borrower", "the Insured", "Service Provider", "CUSTOMERS", "employee"])
def test_role_words_are_roles(text):
    assert is_role(text)


@pytest.mark.parametrize("text", ["Jane Doe", "Agent Smith", "Holder", "Sellers", "Banks", "user42", "the", ""])
def test_names_and_surnames_are_not_roles(text):
    assert not is_role(text)


@pytest.mark.parametrize("text", ["________", "\\_\\_", "[Your Name]", "[City, State, Zip Code]", "[Your Phone"])
def test_form_blanks(text):
    assert is_blank(text)


@pytest.mark.parametrize("text", ["[jane@example.com]", "[Jane Doe]", "[phone 555 0100]", "Your Name", "Jane"])
def test_real_values_are_not_blanks(text):
    assert not is_blank(text)


@pytest.mark.parametrize("text", ["Qwen3-VL-8B", "GPT-4", "LIN+1++:555", 'xsi="http://example.org/2001'])
def test_code_names(text):
    assert is_code_name(text)


@pytest.mark.parametrize("text", ["katelyn22", "Jonathan_565", "Zh-71984", "john.doe", "Jane Doe", "Jane Doe 3rd-B"])
def test_possible_usernames_ids_and_names_are_not_code_names(text):
    assert not is_code_name(text)


@pytest.mark.parametrize(
    "kind, text",
    [
        ("IBAN_CODE", "ACME"),
        ("CREDIT_CARD", "credit card information"),
        ("CREDIT_CARD", "$10,000"),
        ("ACCOUNT_NUMBER", "Checking Account"),
        ("PHONE_NUMBER", "phone line"),
        ("ID", "driver's license"),
        ("DATE_OF_BIRTH", "MM/DD/YYYY"),
        ("IP_ADDRESS", "IPsec"),
        ("EMAIL_ADDRESS", "registered email address"),
        ("SWIFT_CODE", "information"),
        ("USERNAME", "user"),
        ("PERSON", "Borrower"),
        ("PERSON", "Qwen3-VL-8B"),
        ("PERSON", "[Your Name]"),
        ("NRP", "USD500000"),
        ("NRP", "D."),
        ("PASSWORD", "strong, unique passwords"),
    ],
)
def test_false_alarms(kind, text):
    assert is_false_alarm(finding(kind, text))


@pytest.mark.parametrize(
    "kind, text",
    [
        ("IBAN_CODE", "GB82WEST12345698765432"),
        ("CREDIT_CARD", "4111 1111 1111 1111"),
        ("CREDIT_CARD", "123"),  # a security code
        ("ACCOUNT_NUMBER", "12345678"),
        ("PHONE_NUMBER", "+44 20 7946 0958"),
        ("ID", "X1234567"),
        ("DATE_OF_BIRTH", "12 March 1990"),
        ("IP_ADDRESS", "10.0.0.1"),
        ("EMAIL_ADDRESS", "jane@example.com"),
        ("SWIFT_CODE", "DEUTDEFF"),
        ("USERNAME", "jdoe"),
        ("PERSON", "Jane Doe"),
        ("PERSON", "katelyn22"),
        ("NRP", "Norwegian"),
        ("PASSWORD", "hunter2!"),
        ("LOCATION", "Oslo"),  # kinds without a check are kept
    ],
)
def test_real_values_are_kept(kind, text):
    assert not is_false_alarm(finding(kind, text))


def test_find_spans_drops_false_alarms_but_keeps_the_users_own_rules():
    text = "Borrower: Jane Doe. Project Agent."

    def fake(t):
        return [PiiSpan("PERSON", t.index(w), t.index(w) + len(w), 0.9, w) for w in ("Borrower", "Jane Doe", "Agent")]

    masked, _ = mask_spans(text, find_spans(text, fields={}, detector=fake))
    assert masked == "Borrower: <PERSON_1>. Project Agent."
    masked, _ = mask_spans(text, find_spans(text, terms=["Agent"], fields={}, detector=fake))
    assert masked == "Borrower: <PERSON_1>. Project <CUSTOM_1>."
