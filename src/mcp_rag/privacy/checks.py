"""Drop detector findings that can't be what they are labelled as.

GLiNER and spaCy guess from context, so they also tag "Borrower" as a
person, "[Your Name]" as a name, and a short name in capitals as an
IBAN. Every needless mask makes the agent's answer vaguer. Each check
here is about the value itself, and is written to err on the side of
masking: when a value could be personal, it stays masked.

Measured in docs/pii-results.md. Only detector findings are checked; the
user's own terms, patterns and labelled fields are kept as written.
"""

import re

from mcp_rag.privacy.pii import PiiSpan

# Roles in contracts, forms and support texts, which detectors tag as
# people. Lone words that are also common surnames ("Holder", "Sellers",
# "Banks") are left out on purpose: those stay masked.
ROLES = frozenset(
    """agent agents applicant applicants author beneficiary borrower borrowers buyer buyers candidate candidates
    carrier client clients company consignee consignor consultant contractor contractors counterparty customer
    customers director employee employees employer guarantor insured insurer investor investors issuer landlord
    lender lenders lessee lessor manager mediator member members officer owner participant participants partner
    partners party parties policyholder provider providers recipient seller sender shareholder shareholders
    shipper supplier suppliers tenant tenants trustee user users vendor vendors""".split()
)
ROLE_EXTRAS = frozenset("the a an of and or service support".split())  # "the Insured", "Service Provider"

# These kinds are numbers (or contain one): no digit means a wrong guess.
NEEDS_DIGIT = frozenset(
    "ACCOUNT_NUMBER CREDIT_CARD DATE_OF_BIRTH IBAN_CODE ID IP_ADDRESS PHONE_NUMBER".split()
)

# Words that show a [bracketed] text is a blank to fill in.
BLANK_WORDS = re.compile(
    r"\b(your|name|address|insert|phone|telephone|email|contact|company|number|date|dob|signature|title|city)\b",
    re.IGNORECASE,
)


def is_role(text: str) -> bool:
    """Only role words: "Borrower", "the Insured", "Service Provider".
    "Agent Smith" is not (one word isn't a role)."""
    words = [w for w in re.findall(r"[^\W\d_]+", text.lower()) if w not in ROLE_EXTRAS]
    return bool(words) and not _has_digit(text) and all(w in ROLES for w in words)


def is_blank(text: str) -> bool:
    """A form blank: "______" or "[Your Name]". A bracketed real value
    ("[jane@example.com]", "[Jane Doe]") is not."""
    if not any(c.isalnum() for c in text):
        return True
    return (
        text.lstrip().startswith("[")
        and "@" not in text
        and not _has_digit(text)
        and bool(BLANK_WORDS.search(text))
    )


def is_code_name(text: str) -> bool:
    """One token that mixes letters, digits and symbols, like "Qwen3-VL-8B"
    or a web address: not a person. What could still be personal isn't one:
    letters then digits ("katelyn22", "Jonathan_565") may be a username, and
    4 or more digits in a row ("Zh-71984") may be an employee or customer ID."""
    if "://" in text:
        return True
    if len(text.split()) != 1 or not _has_digit(text):
        return False
    return not re.fullmatch(r"[^\W\d_]+[._]?\d+", text) and not re.search(r"\d{4}", text)


def is_false_alarm(span: PiiSpan) -> bool:
    """The value can't be a `span.kind`, so it should not be masked as one."""
    kind, text = span.kind, span.text
    if is_blank(text):
        return True
    if kind in NEEDS_DIGIT and not _has_digit(text):
        return True
    if kind in ("ACCOUNT_NUMBER", "CREDIT_CARD") and re.search(r"[£$€]", text):
        return True  # an amount of money
    if kind == "EMAIL_ADDRESS":
        return "@" not in text
    if kind == "SWIFT_CODE":  # Presidio ignores case: "information" has the right length
        return not text.isupper()
    if kind == "USERNAME":
        return is_role(text)
    if kind == "PERSON":
        return is_role(text) or is_code_name(text)
    if kind == "NRP":  # nationality or group: a word, not a code
        return _has_digit(text) or sum(c.isalpha() for c in text) < 3
    if kind == "PASSWORD":
        return bool(re.search(r"\bpasswords?\b", text, re.IGNORECASE))  # "new password"
    return False


def _has_digit(text: str) -> bool:
    return any(c.isdigit() for c in text)
