"""mcp_rag/__init__.py must switch Hugging Face to offline mode.

Each test runs a fresh Python process: the settings only matter at import
time, and in this pytest process huggingface_hub is already imported.
"""

import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[2] / "src")


def run_python(code: str, **env_overrides: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_")}
    env["PYTHONPATH"] = SRC
    env.update(env_overrides)
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_importing_package_turns_on_offline_mode():
    out = run_python("import mcp_rag, os; print(os.environ['HF_HUB_OFFLINE'])")

    assert out == "1"


def test_importing_package_disables_telemetry():
    out = run_python("import mcp_rag, os; print(os.environ['HF_HUB_DISABLE_TELEMETRY'])")

    assert out == "1"


def test_huggingface_hub_sees_offline_mode():
    out = run_python("import mcp_rag, huggingface_hub; print(huggingface_hub.is_offline_mode())")

    assert out == "True"


def test_user_can_override_to_download():
    out = run_python(
        "import mcp_rag, huggingface_hub; print(huggingface_hub.is_offline_mode())",
        HF_HUB_OFFLINE="0",
    )

    assert out == "False"
