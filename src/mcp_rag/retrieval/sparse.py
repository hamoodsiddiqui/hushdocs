"""Sparse (keyword-like) vectors for hybrid search (v0.6).

Dense vectors capture meaning but blur exact tokens: "EXP-7", "AR7-4.2.1",
"MSA-2026-114", names. A sparse vector has one weight per vocabulary
token that appears in the text, so exact terms match exactly. Hybrid
search runs both and fuses the scores.

Two encoders, compared on the eval set (docs/eval-results.md):
- "bm25" (default for new indexes): classic BM25 term weights
  (fastembed's "Qdrant/bm25"); Qdrant applies the IDF part. Won clearly:
  recall@1 0.907 vs 0.744 for bge-m3 sparse and 0.698 dense. IDF rewards
  rare words (company names, form codes) that separate similar documents.
- "bge-m3": the embedding model's own sparse head (learned token
  weights). Reuses the already-loaded model; one extra 4 KB weight file.

Both return (indices, values) lists in the format LlamaIndex's Qdrant
store expects for `sparse_doc_fn` / `sparse_query_fn`.
"""

from pathlib import Path
from typing import Protocol

import torch
from huggingface_hub import hf_hub_download, is_offline_mode
from llama_index.core.base.embeddings.base import BaseEmbedding

SparseVectors = tuple[list[list[int]], list[list[float]]]


class SparseEncoder(Protocol):
    name: str
    needs_idf: bool  # Qdrant must apply IDF (BM25) or not (learned weights)

    def encode_documents(self, texts: list[str]) -> SparseVectors: ...

    def encode_queries(self, texts: list[str]) -> SparseVectors: ...


class BgeM3Sparse:
    """bge-m3 lexical weights: relu(linear(token hidden state)), max per token.

    Same computation as BGE's reference code (FlagEmbedding), on top of the
    SentenceTransformer that `get_embed_model()` already loaded, so no
    second copy of the 2 GB model is needed.
    """

    name = "bge-m3"
    needs_idf = False

    def __init__(self, embed_model: BaseEmbedding, batch_size: int = 16):
        self.st = embed_model._model  # the SentenceTransformer inside HuggingFaceEmbedding
        self.batch_size = batch_size
        self.special_ids = set(self.st.tokenizer.all_special_ids)
        weights = torch.load(_sparse_head_file(embed_model.model_name), map_location="cpu", weights_only=True)
        self.linear = torch.nn.Linear(weights["weight"].shape[1], 1)
        self.linear.load_state_dict(weights)
        self.linear.to(self.st.device).eval()

    @torch.no_grad()
    def _encode(self, texts: list[str]) -> SparseVectors:
        indices, values = [], []
        for start in range(0, len(texts), self.batch_size):
            feats = self.st.preprocess(texts[start : start + self.batch_size])
            feats = {k: (v.to(self.st.device) if hasattr(v, "to") else v) for k, v in feats.items()}
            out = self.st(feats)
            weights = torch.relu(self.linear(out["token_embeddings"].float())).squeeze(-1)
            for ids, mask, w in zip(feats["input_ids"], feats["attention_mask"], weights):
                best: dict[int, float] = {}
                for token, keep, weight in zip(ids.tolist(), mask.tolist(), w.tolist()):
                    if keep and token not in self.special_ids and weight > 0:
                        best[token] = max(best.get(token, 0.0), weight)
                indices.append(list(best))
                values.append(list(best.values()))
        return indices, values

    def encode_documents(self, texts: list[str]) -> SparseVectors:
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> SparseVectors:
        return self._encode(texts)


class Bm25Sparse:
    """BM25 term-frequency weights from fastembed; Qdrant applies IDF."""

    name = "bm25"
    needs_idf = True

    def __init__(self):
        try:
            from fastembed import SparseTextEmbedding
        except ImportError as err:  # optional dependency
            raise ImportError("BM25 needs fastembed: pip install fastembed") from err
        from llama_index.core.utils import get_cache_dir

        # Next to the embedding model, not fastembed's default (a temp
        # folder that is wiped on reboot, which would break offline use).
        cache = str(Path(get_cache_dir()) / "fastembed")
        try:
            self.model = SparseTextEmbedding("Qdrant/bm25", cache_dir=cache)
        except Exception as err:
            if not is_offline_mode():
                raise
            raise OSError(
                "The BM25 tables (Qdrant/bm25) are not downloaded yet, and offline mode is on. "
                "Run your command once with HF_HUB_OFFLINE=0 in front of it to download them."
            ) from err

    @staticmethod
    def _unpack(embeddings) -> SparseVectors:
        embeddings = list(embeddings)
        return [e.indices.tolist() for e in embeddings], [e.values.tolist() for e in embeddings]

    def encode_documents(self, texts: list[str]) -> SparseVectors:
        return self._unpack(self.model.embed(texts))

    def encode_queries(self, texts: list[str]) -> SparseVectors:
        return self._unpack(self.model.query_embed(texts))


def make_sparse(kind: str | None, embed_model: BaseEmbedding | None) -> SparseEncoder | None:
    """The encoder for an index's `sparse` setting (None = dense only)."""
    if kind is None:
        return None
    if kind == "bge-m3":
        if embed_model is None:
            raise ValueError("bge-m3 sparse vectors need the embedding model")
        return BgeM3Sparse(embed_model)
    if kind == "bm25":
        return Bm25Sparse()
    raise ValueError(f"unknown sparse encoder {kind!r} (choose bge-m3 or bm25)")


def _sparse_head_file(model_name: str) -> str:
    """Path of bge-m3's sparse head weights, downloaded once like the model."""
    from llama_index.core.utils import get_cache_dir

    try:
        return hf_hub_download(model_name, "sparse_linear.pt", cache_dir=get_cache_dir())
    except Exception as err:
        if not is_offline_mode():
            raise
        raise OSError(
            f"The sparse weights of {model_name!r} are not downloaded yet, and offline mode is on. "
            "Run your command once with HF_HUB_OFFLINE=0 in front of it to download them (4 KB)."
        ) from err
