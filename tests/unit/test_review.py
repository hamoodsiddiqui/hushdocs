"""The review step, with scripted answers instead of a real terminal."""

from mcp_rag.privacy import masking
from mcp_rag.privacy.review import _parts, review
from mcp_rag.search import main

MAPPING = {"<PERSON_1>": "Jane Doe", "<LOCATION_1>": "Oslo", "<CUSTOM_1>": "Acme"}


def answers(*replies):
    it = iter(replies)
    return lambda prompt: next(it)


def test_numbers_unmask_and_plus_adds_terms(capsys):
    keep, add = review(MAPPING, ask=answers("2 +Project Falcon"), interactive=True)

    assert keep == ["Oslo"] and add == ["Project Falcon"]
    assert "2. <LOCATION_1>  'Oslo'" in capsys.readouterr().out


def test_enter_accepts_everything():
    assert review(MAPPING, ask=answers(""), interactive=True) == ([], [])


def test_not_a_terminal_asks_nothing_and_keeps_all_masked():
    def boom(prompt):
        raise AssertionError("must not ask")

    assert review(MAPPING, ask=boom, interactive=False) == ([], [])


def test_nothing_masked_asks_nothing():
    assert review({}, ask=answers(), interactive=True) == ([], [])


def test_unknown_numbers_are_ignored_with_a_note(capsys):
    keep, _ = review(MAPPING, ask=answers("9 x 1"), interactive=True)

    assert keep == ["Jane Doe"]
    out = capsys.readouterr().out
    assert "ignored '9'" in out and "ignored 'x'" in out


def test_parts_split_numbers_and_multiword_terms():
    assert _parts("1, 3 +Acme Corp +Falcon") == ["1", "3", "+Acme Corp", "+Falcon"]
    assert _parts("2 4") == ["2", "4"]


def test_mask_review_redoes_masking_with_choices(monkeypatch, capsys):
    monkeypatch.setattr(masking, "detect_pii", lambda text: [])
    replies = iter(["1 +Falcon", ""])
    monkeypatch.setattr("mcp_rag.privacy.review.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))

    main(["mask", "Acme met Falcon.", "--mask", "Acme", "--review"])
    out = capsys.readouterr().out.split("=== What would be sent ===")[1]

    assert "Acme met <CUSTOM_1>." in out
