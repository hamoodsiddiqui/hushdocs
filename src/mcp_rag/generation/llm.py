"""Language models that write answers, locally (v0.9).

Two kinds, one interface (`chat(messages) -> str`):
- `LocalLlm`: a model from the Hugging Face cache, run with transformers
  on this machine's GPU (or CPU, slowly). Candidates, compared in
  docs/eval-results.md:
    "qwen3-4b"    Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0, 8 GB)
    "qwen3-vl-2b" Qwen/Qwen3-VL-2B-Instruct (Apache-2.0, 4.3 GB; the
                  vision model already used for OCR/figures, text-only here)
- `HttpLlm`: any OpenAI-compatible server (Ollama, llama.cpp, vLLM, LM
  Studio) at MCP_RAG_LLM_URL. Refuses non-local addresses unless
  MCP_RAG_LLM_ALLOW_REMOTE=1: unmasked document text goes into the prompt.
"""

import ipaddress
import json
import os
import socket
import urllib.request
from typing import Protocol
from urllib.parse import urlparse

import torch
from huggingface_hub import is_offline_mode

LLMS = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
    "qwen3-vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
}
DEFAULT_LLM = "qwen3-4b"

Messages = list[dict[str, str]]  # [{"role": "system"|"user"|"assistant", "content": ...}]


class Llm(Protocol):
    name: str

    def chat(self, messages: Messages, max_new_tokens: int = 512) -> str: ...


class LocalLlm:
    def __init__(self, name: str = DEFAULT_LLM):
        if name not in LLMS:
            raise ValueError(f"unknown model {name!r} (choose {', '.join(LLMS)}, or set MCP_RAG_LLM_URL)")
        from llama_index.core.utils import get_cache_dir
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

        self.name = name
        repo, cache = LLMS[name], get_cache_dir()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            if "vl" in name:  # vision-language model, used for text only
                self.tokenizer = AutoProcessor.from_pretrained(repo, cache_dir=cache)
                model = AutoModelForImageTextToText.from_pretrained(repo, cache_dir=cache, dtype=dtype)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(repo, cache_dir=cache)
                model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache, dtype=dtype)
        except OSError as err:
            if not is_offline_mode():
                raise
            raise OSError(
                f"Model {repo!r} is not downloaded yet, and offline mode is on. "
                "Run your command once with HF_HUB_OFFLINE=0 in front of it to download it."
            ) from err
        self.model = model.to(device).eval()

    @torch.no_grad()
    def chat(self, messages: Messages, max_new_tokens: int = 512) -> str:
        """Greedy decoding: the same question and passages give the same answer."""
        if "vl" in self.name:
            messages = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


class HttpLlm:
    """An OpenAI-compatible /v1/chat/completions server, local by default."""

    def __init__(self, url: str, model: str = "default", allow_remote: bool | None = None):
        if allow_remote is None:
            allow_remote = os.environ.get("MCP_RAG_LLM_ALLOW_REMOTE") == "1"
        host = urlparse(url).hostname or ""
        if not allow_remote and not is_local_host(host):
            raise ValueError(
                f"{host} is not this machine: document text would leave it unmasked. "
                "Use a local server, or set MCP_RAG_LLM_ALLOW_REMOTE=1 if you accept that."
            )
        self.url = url.rstrip("/")
        self.name = f"http:{model}"
        self.model = model

    def chat(self, messages: Messages, max_new_tokens: int = 512) -> str:
        body = json.dumps(
            {"model": self.model, "messages": messages, "max_tokens": max_new_tokens, "temperature": 0}
        ).encode()
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"].strip()


def is_local_host(host: str) -> bool:
    """localhost, loopback or a private-network address (a machine you control)."""
    if host in ("localhost", ""):
        return host == "localhost"
    try:
        address = ipaddress.ip_address(socket.gethostbyname(host))
    except (OSError, ValueError):
        return False
    return address.is_loopback or address.is_private


def make_llm(name: str | None = None) -> Llm:
    """MCP_RAG_LLM_URL (+ MCP_RAG_LLM_MODEL) wins; else a local model by name."""
    url = os.environ.get("MCP_RAG_LLM_URL")
    if url:
        return HttpLlm(url, os.environ.get("MCP_RAG_LLM_MODEL", "default"))
    return LocalLlm(name or os.environ.get("MCP_RAG_LLM", DEFAULT_LLM))
