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
