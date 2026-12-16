"""PII evaluation: catching rule, scores, cached loading, report."""

import json

from mcp_rag.evaluation.pii import Doc, PiiScore, is_caught, load_gretel, markdown_report, score
from mcp_rag.privacy.gliner_detector import windows


def test_caught_needs_half_the_characters():
    assert is_caught(0, 10, [(0, 5)])
    assert not is_caught(0, 10, [(0, 4)])
    assert is_caught(0, 10, [(0, 3), (3, 6)])  # pieces add up
    assert not is_caught(5, 5, [(0, 10)])  # empty label never counts


def test_score_counts_recall_precision_and_leaks():
    docs = [
        Doc("Jane Doe paid", [(0, 8, "name")]),
        Doc("Call 555 or ACME", [(5, 8, "phone_number"), (12, 16, "company")]),
    ]
    masked = {"Jane Doe paid": [(0, 8), (9, 13)], "Call 555 or ACME": []}

    s = score(docs, lambda t: masked[t], "fake")

    assert s.recall() == 1 / 3 and s.recall({"name"}) == 1.0
    assert s.precision == 0.5  # "paid" is masked but not PII
    assert s.leaky_docs == 1 and s.leak_rate == 0.5  # the phone leaked; a company is not personal


def test_empty_score_is_safe():
    s = PiiScore("x")
    assert s.recall() == 1.0 and s.precision == 1.0 and s.leak_rate == 0.0


def test_load_gretel_keeps_english_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_RAG_EVAL_CACHE", str(tmp_path))
    rows = [
        {"row": {"generated_text": "Hi Ann", "pii_spans": json.dumps([{"start": 3, "end": 6, "label": "name"}]), "language": "English"}},
        {"row": {"generated_text": "Hallo", "pii_spans": "[]", "language": "German"}},
        {"row": {"generated_text": "Hi Bo", "pii_spans": [{"start": 3, "end": 5, "label": "name"}], "language": "English"}},
    ]
    calls = []

    def fetch(url):
        calls.append(url)
        return {"rows": rows if len(calls) == 1 else []}

    docs = load_gretel(limit=1, skip=1, fetch=fetch)
    again = load_gretel(limit=1, skip=1, fetch=lambda url: 1 / 0)  # cached: no fetch

    assert [d.text for d in docs] == ["Hi Bo"] and docs[0].spans == [(3, 5, "name")]
    assert [d.text for d in again] == ["Hi Bo"] and len(calls) == 1


def test_report_lists_overall_and_per_label():
    s = score([Doc("Jane", [(0, 4, "name")])] * 20, lambda t: [(0, 4)], "fake")
    report = markdown_report([s])
    assert "| fake | 1.000 |" in report and "| name (personal) | 20 | 1.00 |" in report


def test_windows_cover_text_with_overlap():
    text = " ".join(f"w{i}" for i in range(10))
    spans = windows(text, size=4, overlap=1)
    assert [text[s:e].split()[0] for s, e in spans] == ["w0", "w3", "w6"]
    assert text[spans[-1][0] : spans[-1][1]].split()[-1] == "w9"
    assert windows("   ") == []
