"""Rerank search candidates with a cross-encoder (v0.6).

Retrieval compares a question vector with chunk vectors that were made
separately. A cross-encoder reads the question and one passage *together*
and scores how well the passage answers it: more accurate, but too slow
for a whole index. So retrieval picks ~20 candidates and the reranker
orders them.

Two candidates, compared on the eval set (docs/eval-results.md):
- "bge-v2-m3": BAAI/bge-reranker-v2-m3 (568M parameters, multilingual).
- "minilm": cross-encoder/ms-marco-MiniLM-L-6-v2 (22M, English only).
"""

import torch
from huggingface_hub import is_offline_mode
from llama_index.core.schema import NodeWithScore

RERANKERS = {
    "bge-v2-m3": "BAAI/bge-reranker-v2-m3",
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}
RERANK_CANDIDATES = 20  # how many retrieved chunks the reranker reads


class Reranker:
    def __init__(self, name: str = "bge-v2-m3", batch_size: int = 16):
        if name not in RERANKERS:
            raise ValueError(f"unknown reranker {name!r} (choose {', '.join(RERANKERS)})")
        from llama_index.core.utils import get_cache_dir
        from sentence_transformers import CrossEncoder

        self.name = name
        self.batch_size = batch_size
        cuda = torch.cuda.is_available()
        try:
            self.model = CrossEncoder(
                RERANKERS[name],
                device="cuda" if cuda else "cpu",
                cache_folder=get_cache_dir(),
                model_kwargs={"torch_dtype": torch.float16} if cuda else {},  # same fp16 speed-up as the embedder
            )
        except OSError as err:
            if not is_offline_mode():
                raise
            raise OSError(
                f"Reranker {RERANKERS[name]!r} is not downloaded yet, and offline mode is on. "
                "Run your command once with HF_HUB_OFFLINE=0 in front of it to download it."
            ) from err

    def rerank(self, question: str, hits: list[NodeWithScore], k: int) -> list[NodeWithScore]:
        """The `k` best of `hits` by cross-encoder score, best first.

        The score replaces the retrieval score (higher = better; its scale
        depends on the model). Ties keep retrieval order.
        """
        if not hits:
            return []
        pairs = [(question, h.node.get_content()) for h in hits]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))
        return [NodeWithScore(node=hits[i].node, score=float(scores[i])) for i in order[:k]]
