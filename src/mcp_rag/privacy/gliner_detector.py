"""PII detection with GLiNER, a small local NER model (v0.8 candidate).

GLiNER finds entities for labels given as plain words ("person",
"street address"), so one model covers names, addresses, IDs and
accounts. urchade/gliner_multi_pii-v1 (Apache-2.0, 1.2 GB) was trained
for PII. Runs locally on GPU or CPU; text never leaves the machine.

Optional: `pip install --no-deps gliner sentencepiece` (gliner 0.2.30
pins transformers<5.23, but works with this project's 5.23; tested in
tests/integration/test_gliner.py). Compared with Presidio in
docs/pii-results.md.
"""

import logging
import re
import warnings
from functools import lru_cache

from huggingface_hub import is_offline_mode

from mcp_rag.privacy.pii import PiiSpan

GLINER_MODEL = "urchade/gliner_multi_pii-v1"
log = logging.getLogger(__name__)
# GLiNER label (what the model is asked for) -> our placeholder kind
LABELS = {
    "person": "PERSON",
    "email": "EMAIL_ADDRESS",
    "phone number": "PHONE_NUMBER",
    "address": "ADDRESS",
    "date of birth": "DATE_OF_BIRTH",
    "bank account number": "ACCOUNT_NUMBER",
    "iban": "IBAN_CODE",
    "credit card number": "CREDIT_CARD",
    "social security number": "ID",
    "passport number": "ID",
    "driver's license number": "ID",
    "ip address": "IP_ADDRESS",
    "username": "USERNAME",
    "password": "PASSWORD",
}
THRESHOLD = 0.5
WINDOW_WORDS = 200  # the model reads at most ~384 word pieces
OVERLAP_WORDS = 30


@lru_cache(maxsize=1)
def gliner_available() -> bool:
    """GLiNER is installed and its model is downloaded (checked once).

    False logs a warning with the fix: "auto" then masks with Presidio
    alone, which misses more (docs/pii-results.md).
    """
    import importlib.util

    from huggingface_hub import try_to_load_from_cache
    from llama_index.core.utils import get_cache_dir

    installed = importlib.util.find_spec("gliner") is not None
    cached = isinstance(try_to_load_from_cache(GLINER_MODEL, "gliner_config.json", cache_dir=get_cache_dir()), str)
    if not (installed and cached):
        log.warning(
            "PII detector: Presidio only (GLiNER %s). For stronger masking: "
            "pip install --no-deps gliner sentencepiece, then run once with HF_HUB_OFFLINE=0.",
            "not installed" if not installed else "model not downloaded",
        )
    return installed and cached


@lru_cache(maxsize=1)
def get_gliner():
    try:
        from gliner import GLiNER
    except ImportError as err:
        raise ImportError("The GLiNER detector needs: pip install --no-deps gliner sentencepiece") from err
    import torch
    from llama_index.core.utils import get_cache_dir

    try:
        with warnings.catch_warnings():  # deprecated-argument noise from gliner's loader
            warnings.simplefilter("ignore")
            model = GLiNER.from_pretrained(GLINER_MODEL, cache_dir=get_cache_dir())
    except OSError as err:
        if not is_offline_mode():
            raise
        raise OSError(
            f"{GLINER_MODEL!r} is not downloaded yet, and offline mode is on. "
            "Run once with HF_HUB_OFFLINE=0 in front of the command to download it."
        ) from err
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()


def windows(text: str, size: int = WINDOW_WORDS, overlap: int = OVERLAP_WORDS) -> list[tuple[int, int]]:
    """(start, end) character ranges of overlapping word windows covering `text`."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    if not words:
        return []
    out, i = [], 0
    while True:
        last = min(i + size, len(words)) - 1
        out.append((words[i][0], words[last][1]))
        if last == len(words) - 1:
            return out
        i = last + 1 - overlap


def detect_gliner(text: str, threshold: float = THRESHOLD) -> list[PiiSpan]:
    """PII spans found by GLiNER, in reading order (duplicates from window overlaps removed)."""
    if not text.strip():
        return []
    model, found = get_gliner(), {}
    for start, end in windows(text):
        with warnings.catch_warnings():  # gliner warns about its own internals on every call
            warnings.simplefilter("ignore")
            entities = model.predict_entities(text[start:end], list(LABELS), threshold=threshold)
        for ent in entities:
            s, e = start + ent["start"], start + ent["end"]
            key = (s, e)
            if key not in found or found[key].score < ent["score"]:
                found[key] = PiiSpan(LABELS[ent["label"]], s, e, round(float(ent["score"]), 2), text[s:e])
    return sorted(found.values(), key=lambda sp: (sp.start, -sp.end))
