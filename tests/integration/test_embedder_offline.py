"""The real bge-m3 model loads and embeds with zero network connections.

Runs in a fresh process with socket.connect replaced by a function that
counts the attempt and refuses it. Before the offline default, loading
the cached model still tried to reach huggingface.co (288 attempts with
retries; 24 even with local_files_only=True).

Needs the model in the local cache (download once with HF_HUB_OFFLINE=0).
"""

import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[2] / "src")

SCRIPT = """
import socket
attempts = []
def refuse(self, address):
    attempts.append(address)
    raise OSError("network blocked by test")
socket.socket.connect = refuse

from mcp_rag.embeddings.embedder import get_embed_model
vector = get_embed_model().get_query_embedding("What is my GPA?")
print(len(vector), len(attempts))
"""


def test_model_loads_and_embeds_without_network():
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_")}
    env["PYTHONPATH"] = SRC

    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr[-2000:]
    dim, attempts = result.stdout.split()[-2:]
    assert dim == "1024"
    assert attempts == "0"
