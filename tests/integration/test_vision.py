"""The real local vision model (Qwen3-VL-2B) reads a chart picture."""

import pytest
from huggingface_hub import try_to_load_from_cache
from llama_index.core.utils import get_cache_dir

from mcp_rag.evaluation.charts import bar_chart_png
from mcp_rag.ingestion.figures import FIGURE_PROMPT

pytestmark = pytest.mark.skipif(
    not isinstance(try_to_load_from_cache("Qwen/Qwen3-VL-2B-Instruct", "config.json", cache_dir=get_cache_dir()), str),
    reason="vision model not downloaded",
)


def test_vision_model_reads_chart_values():
    from mcp_rag.vision import LocalVlm

    png = bar_chart_png("Northwind support tickets 2025", [("Q1", 310), ("Q2", 275), ("Q3", 420), ("Q4", 388)])
    text = LocalVlm("qwen3-vl-2b").ask(png, FIGURE_PROMPT, max_new_tokens=200)

    assert "420" in text and "Q3" in text


def test_unknown_vision_model_is_refused():
    from mcp_rag.vision import LocalVlm

    with pytest.raises(ValueError, match="unknown vision model"):
        LocalVlm("gpt-4o")
