"""Real PDF + real bge-m3: the CLI points at the right file and page."""

import pymupdf

from mcp_rag.search import main


def test_cli_finds_right_page(tmp_path, capsys):
    pdf = tmp_path / "handbook.pdf"
    doc = pymupdf.open()
    for text in [
        "Our cat sleeps on the sofa all afternoon.",
        "Invoices must be paid by bank transfer within 30 days.",
        "The office is closed on public holidays.",
    ]:
        doc.new_page().insert_text((72, 72), text)
    doc.save(pdf)
    doc.close()

    code = main(["When do I have to pay?", str(pdf), "-k", "1"])

    out = capsys.readouterr().out
    assert code == 0
    assert "handbook.pdf p.2" in out
