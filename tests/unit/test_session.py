"""MaskSession with Presidio switched off (only the user's rules), so it's fast."""

import pytest

from mcp_rag.privacy import masking
from mcp_rag.privacy.rules import MaskRules
from mcp_rag.privacy.session import MaskSession, mapping_table


@pytest.fixture(autouse=True)
def no_presidio(monkeypatch):
    monkeypatch.setattr(masking, "detect_pii", lambda text: [])


RULES = MaskRules(terms=("Acme Corp", "Project Falcon"), never=("Chris Voss",))


def test_texts_in_one_session_share_placeholders():
    session = MaskSession(RULES)

    q = session.mask("What did Acme Corp decide?")
    hit = session.mask("Project Falcon was approved by Acme Corp.")

    assert q == "What did <CUSTOM_1> decide?"
    assert hit == "<CUSTOM_2> was approved by <CUSTOM_1>."
    assert session.mapping == {"<CUSTOM_1>": "Acme Corp", "<CUSTOM_2>": "Project Falcon"}


def test_restore_uses_the_session_mapping():
    session = MaskSession(RULES)
    session.mask("Acme Corp")

    assert session.restore("<CUSTOM_1> said yes, <CUSTOM_9> unknown.") == "Acme Corp said yes, <CUSTOM_9> unknown."


def test_mapping_property_is_a_copy():
    session = MaskSession(RULES)
    session.mask("Acme Corp")

    session.mapping["<CUSTOM_1>"] = "changed"

    assert session.mapping["<CUSTOM_1>"] == "Acme Corp"


def test_session_can_continue_an_earlier_mapping():
    session = MaskSession(RULES, mapping={"<CUSTOM_1>": "Project Falcon"})

    assert session.mask("Acme Corp and Project Falcon") == "<CUSTOM_2> and <CUSTOM_1>"


def test_default_session_has_builtin_rules_only():
    assert MaskSession().mask("Acme Corp") == "Acme Corp"


def test_mapping_table_lines_and_empty_case():
    assert mapping_table({}) == "(nothing was masked)"
    table = mapping_table({"<PERSON_1>": "Jane", "<EMAIL_ADDRESS_1>": "j@x.io"})
    assert table.splitlines() == ["<PERSON_1>         'Jane'", "<EMAIL_ADDRESS_1>  'j@x.io'"]
