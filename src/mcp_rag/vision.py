"""A local vision-language model (VLM): looks at an image, answers in text (v0.7).

Used for OCR of scanned pages (`ingestion/ocr.py`) and for describing
figures (`ingestion/figures.py`). Runs on this machine only; images are
never sent anywhere. Weights come from the Hugging Face cache, like the
embedding model (download once with HF_HUB_OFFLINE=0).

Candidates (Apache-2.0): Qwen3-VL-2B-Instruct (4.3 GB) and
Qwen3-VL-4B-Instruct (8.9 GB); measured in docs/eval-results.md.
"""

import io
import logging

import torch
from huggingface_hub import is_offline_mode

VLMS = {
    "qwen3-vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
}

log = logging.getLogger(__name__)


class LocalVlm:
    def __init__(self, name: str = "qwen3-vl-2b"):
        if name not in VLMS:
            raise ValueError(f"unknown vision model {name!r} (choose {', '.join(VLMS)})")
        if not torch.cuda.is_available():
            log.warning("no GPU: the vision model will be very slow on CPU")
        from llama_index.core.utils import get_cache_dir
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.name = name
        repo, cache = VLMS[name], get_cache_dir()
        try:
            self.processor = AutoProcessor.from_pretrained(repo, cache_dir=cache)
            self.model = (
                AutoModelForImageTextToText.from_pretrained(
                    repo, cache_dir=cache, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
                )
                .to("cuda" if torch.cuda.is_available() else "cpu")  # no device_map: avoids needing accelerate
                .eval()
            )
        except OSError as err:
            if not is_offline_mode():
                raise
            raise OSError(
                f"Vision model {repo!r} is not downloaded yet, and offline mode is on. "
                "Run your command once with HF_HUB_OFFLINE=0 in front of it to download it."
            ) from err

    @torch.no_grad()
    def ask(self, image_png: bytes, prompt: str, max_new_tokens: int = 1024) -> str:
        """The model's answer about one image (greedy decoding: same input, same output)."""
        from PIL import Image

        image = Image.open(io.BytesIO(image_png)).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
