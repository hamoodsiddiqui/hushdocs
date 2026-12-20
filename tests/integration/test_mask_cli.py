"""`python -m mcp_rag mask` with the real Presidio model. Invented data."""

import pymupdf

from mcp_rag.search import main


def run(capsys, *argv):
    code = main(["mask", *argv])
    return code, capsys.readouterr().out


def test_mask_text_shows_sent_and_hidden_parts(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))  # no personal rules file
    code, out = run(capsys, "Jane Doe from Acme Corp met Chris Voss.", "--mask", "Acme Corp", "--keep", "Chris Voss")

    sent, hidden = out.split("=== What was hidden (stays on this machine) ===")
    assert code == 0
    assert "<PERSON_1> from <CUSTOM_1> met Chris Voss." in sent
    assert "Jane Doe" not in sent and "Acme Corp" not in sent
    assert "'Jane Doe'" in hidden and "'Acme Corp'" in hidden


def test_mask_uses_rules_file(capsys, tmp_path):
    rules = tmp_path / "mask.toml"
    rules.write_text('[patterns]\nEMPLOYEE_ID = \'EMP-\\d{6}\'\n')

    _, out = run(capsys, "Badge EMP-123456 issued.", "--config", str(rules))

    assert "Badge <EMPLOYEE_ID_1> issued." in out


def test_mask_pdf_page(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    pdf = tmp_path / "cv.pdf"
    doc = pymupdf.open()
    for text in ["Cover page", "Name: Jane Doe\nAddress: 12 Baker Street"]:
        doc.new_page().insert_text((72, 72), text)
    doc.save(pdf)

    code, out = run(capsys, "--pdf", str(pdf), "--page", "2")

    assert code == 0
    assert "--- cv.pdf p.2 ---" in out and "Cover page" not in out
    assert "Address: <ADDRESS_1>" in out and "Baker Street" not in out.split("=== What was hidden")[0]

    code, out = run(capsys, "--pdf", str(pdf), "--page", "7")
    assert code == 1 and "has no page 7" in out


def test_mask_kinds_mask_only_those_kinds_and_warn(capsys, tmp_path):
    rules = tmp_path / "mask.toml"
    rules.write_text('mask_kinds = ["EMAIL_ADDRESS"]\n')

    code = main(["mask", "Jane Doe wrote from jane.doe@example.com.", "--config", str(rules)])
    out, err = capsys.readouterr()

    sent = out.split("=== What was hidden")[0]
    assert code == 0
    assert "Jane Doe wrote from <EMAIL_ADDRESS_1>." in sent  # the name is left as asked
    assert "only these detected kinds are masked: EMAIL_ADDRESS" in err


def test_none_detector_masks_only_own_rules_and_warns(capsys, tmp_path):
    rules = tmp_path / "mask.toml"
    rules.write_text('detector = "none"\nmask_terms = ["Acme Corp"]\n')

    main(["mask", "Jane Doe works at Acme Corp.", "--config", str(rules)])
    out, err = capsys.readouterr()

    assert "Jane Doe works at <CUSTOM_1>." in out.split("=== What was hidden")[0]
    assert "no PII detector" in err


def test_one_value_gets_one_placeholder_whatever_found_it(capsys, tmp_path):
    rules = tmp_path / "mask.toml"
    rules.write_text('[fields]\n"Passport no" = "PASSPORT"\n')

    main(["mask", "Passport no\nX1234567\nPassport no: X1234567", "--config", str(rules)])
    sent = capsys.readouterr().out.split("=== What was hidden")[0]

    assert "X1234567" not in sent
    assert sent.count("<PASSPORT_1>") == 2


def test_people_masks_only_chosen_names_and_warns(capsys, tmp_path):
    rules = tmp_path / "mask.toml"
    rules.write_text('people = ["Jane Doe"]', encoding="utf-8")
    text = "Jane Doe met John Smith in the office. Write to john.smith@example.com."
    assert main(["mask", text, "--config", str(rules)]) == 0
    out, err = capsys.readouterr()
    sent = out.split("=== What was hidden")[0]
    assert "<PERSON_1> met John Smith" in sent and "<EMAIL_ADDRESS_1>" in sent
    assert "chosen people" in err
