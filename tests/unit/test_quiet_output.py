"""Being offline is the default, so it shouldn't print warnings or bars."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mcp_rag.search import not_offline_notice, setup_logging

SRC = str(Path(__file__).resolve().parents[2] / "src")
HUB = logging.getLogger("huggingface_hub.hf_api")
OFFLINE = "Could not reach the Hub (Cannot reach https://x: offline mode is enabled.). Using cached commit hash for 'a/b'."


def record(text):
    return logging.LogRecord("hub", logging.WARNING, "f", 1, text, None, None)


@pytest.fixture(autouse=True)
def clean_filter():
    yield
    HUB.removeFilter(not_offline_notice)


def test_only_the_offline_notice_is_dropped():
    assert not not_offline_notice(record(OFFLINE))
    assert not_offline_notice(record("Could not reach the Hub (connection timed out). Using cached commit hash."))
    assert not_offline_notice(record("Repository not found"))


def test_verbose_keeps_the_notice():
    setup_logging(verbose=False)
    setup_logging(verbose=False)  # added once, not twice
    assert HUB.filters.count(not_offline_notice) == 1
    setup_logging(verbose=True)
    assert not_offline_notice not in HUB.filters


@pytest.mark.parametrize(
    "env, bars_off",
    [({}, "1"), ({"HF_HUB_OFFLINE": "0"}, None), ({"HF_HUB_DISABLE_PROGRESS_BARS": "0"}, "0")],
)
def test_progress_bars_are_hidden_only_while_offline(env, bars_off):
    base = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_")}
    code = "import os, mcp_rag; print(os.environ.get('HF_HUB_DISABLE_PROGRESS_BARS'))"
    out = subprocess.run(
        [sys.executable, "-c", code], env={**base, "PYTHONPATH": SRC, **env}, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(bars_off)


def test_turning_the_bars_back_on_prints_nothing():
    base = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_") and k != "PYTHONWARNINGS"}
    code = "import mcp_rag; from huggingface_hub.utils import enable_progress_bars; enable_progress_bars()"
    out = subprocess.run([sys.executable, "-c", code], env={**base, "PYTHONPATH": SRC}, capture_output=True, text=True, check=True)
    assert out.stderr == ""
