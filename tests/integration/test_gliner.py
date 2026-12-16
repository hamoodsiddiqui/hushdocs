"""GLiNER PII detector (optional extra): real model, local only."""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("gliner") is None, reason="gliner not installed (optional)")


def test_gliner_finds_name_and_address_with_offsets():
    from mcp_rag.privacy.gliner_detector import detect_gliner

    text = "Please send the contract to Margaret Okafor at 64781 Hess Villages, Apt. 487."
    spans = detect_gliner(text)

    assert any(s.kind == "PERSON" and "Okafor" in s.text for s in spans)
    assert all(text[s.start : s.end] == s.text for s in spans)


def test_long_text_is_read_past_the_model_window():
    from mcp_rag.privacy.gliner_detector import detect_gliner

    text = "The weather report was long and uneventful. " * 120 + "The payment was approved by Margaret Okafor."
    assert any("Okafor" in s.text for s in detect_gliner(text))


def test_presidio_plus_gliner_detector_masks():
    from mcp_rag.privacy.masking import mask

    masked, mapping = mask("Signed by Margaret Okafor.", detector="presidio+gliner")
    assert "Okafor" not in masked and "Margaret Okafor" in mapping.values()
