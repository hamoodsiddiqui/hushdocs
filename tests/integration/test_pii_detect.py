"""PII detection with the real Presidio + spaCy en_core_web_lg model.

All people and numbers here are invented.
"""

import os
import subprocess
import sys
from pathlib import Path

from mcp_rag.privacy.pii import DEFAULT_ENTITIES, PiiSpan, detect_pii

CV_LIKE = (
    "Jane Doe was born in Lisbon, Portugal on 12/03/1999. "
    "Email: jane.doe@example.com, phone +44 20 7946 0958. "
    "She is Portuguese."
)


def kinds(spans):
    return {s.kind for s in spans}


def found(spans, kind):
    return [s.text for s in spans if s.kind == kind]


def test_finds_the_usual_cv_details():
    spans = detect_pii(CV_LIKE)

    assert "Jane Doe" in found(spans, "PERSON")
    assert "jane.doe@example.com" in found(spans, "EMAIL_ADDRESS")
    assert any("7946 0958" in t for t in found(spans, "PHONE_NUMBER"))
    assert {"Lisbon", "Portugal"} <= set(found(spans, "LOCATION"))
    assert "Portuguese" in found(spans, "NRP")


def test_dates_are_not_pii_by_default():
    """'30 days', '2017', 'Monday' were flagged as DATE_TIME and would be masked."""
    text = "Invoices must be paid within 30 days. The fee started in 2017, on a Monday."

    assert detect_pii(text) == []


def test_dates_can_be_requested_explicitly():
    spans = detect_pii(CV_LIKE, entities=("DATE_TIME",))

    assert any("1999" in s.text for s in spans)


def test_span_positions_point_at_the_text():
    for s in detect_pii(CV_LIKE):
        assert isinstance(s, PiiSpan)
        assert CV_LIKE[s.start : s.end] == s.text


def test_results_are_in_reading_order():
    starts = [s.start for s in detect_pii(CV_LIKE)]

    assert starts == sorted(starts)


def test_text_without_pii_gives_nothing():
    assert detect_pii("The cat sleeps on the sofa because it is warm.") == []


def test_empty_text_gives_nothing():
    assert detect_pii("") == []
    assert detect_pii("   \n") == []


def test_entities_argument_limits_what_is_found():
    spans = detect_pii(CV_LIKE, entities=("EMAIL_ADDRESS",))

    assert kinds(spans) == {"EMAIL_ADDRESS"}


def test_min_score_drops_weak_findings():
    assert detect_pii(CV_LIKE, min_score=1.01) == []


def test_only_default_entity_kinds_are_returned():
    assert kinds(detect_pii(CV_LIKE)) <= set(DEFAULT_ENTITIES)


SRC = str(Path(__file__).resolve().parents[2] / "src")

NO_NETWORK = """
import socket
attempts = []
def refuse(self, address):
    attempts.append(address)
    raise OSError("network blocked by test")
socket.socket.connect = refuse

from mcp_rag.privacy.pii import detect_pii
spans = detect_pii("Visit https://example.org or mail jane.doe@example.com, Jane Doe.")
print(sorted({s.kind for s in spans}), len(attempts))
"""


def test_detection_makes_no_network_calls(tmp_path):
    """tldextract (emails, URLs) downloads a domain list online by default.

    An empty cache folder is used: with a warm cache the download is
    skipped, and a leak would hide (that happened while building this).
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("TLDEXTRACT_")}
    env.update(PYTHONPATH=SRC, TLDEXTRACT_CACHE=str(tmp_path / "tld-cache"))
    result = subprocess.run(
        [sys.executable, "-c", NO_NETWORK], env=env, capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr[-2000:]
    found_kinds, attempts = result.stdout.strip().rsplit(" ", 1)
    assert "URL" in found_kinds and "EMAIL_ADDRESS" in found_kinds
    assert attempts == "0"
