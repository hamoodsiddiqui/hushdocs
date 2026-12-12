"""Turn chunks into embedding vectors with a local model.

Offline by default: see mcp_rag/__init__.py (HF_HUB_OFFLINE). Document
text never leaves the machine; embedding runs locally.
"""

import torch
from huggingface_hub import is_offline_mode
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# bge-m3 reads up to 8192 tokens, so our 1024-token chunks are embedded in
# full. (bge-small-en-v1.5 stops at 512 and silently ignored the rest.)
EMBED_MODEL_NAME = "BAAI/bge-m3"
EMBED_DIM = 1024  # vector length of bge-m3; Qdrant needs this in v0.2


def model_kwargs(cuda_available: bool | None = None) -> dict:
    """Extra arguments for loading the model: fp16 on a CUDA GPU, else none.

    Half precision (16-bit floats) uses the GPU's tensor cores: measured
    3.4x faster embedding on an RTX 5060 Ti, with vectors almost identical
    to fp32 (cosine >= 0.9999). On CPU fp16 is slow or unsupported, so
    the default fp32 is kept there.
    """
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    return {"torch_dtype": torch.float16} if cuda_available else {}


def get_embed_model(model_name: str = EMBED_MODEL_NAME) -> BaseEmbedding:
    """Load the local embedding model from the cache.

    In offline mode (the default) a model that was never downloaded gives
    a clear error saying how to download it, instead of the library's
    misleading "check your internet connection".

    bge-m3 needs no query instruction prefix; LlamaIndex adds one only
    for the older English/Chinese BGE models.

    On a CUDA GPU the model is loaded in fp16 (see `model_kwargs`).
    """
    try:
        return HuggingFaceEmbedding(model_name=model_name, model_kwargs=model_kwargs())
    except OSError as err:
        if not is_offline_mode():
            raise
        raise OSError(
            f"Embedding model {model_name!r} is not downloaded yet, and offline "
            "mode is on (HF_HUB_OFFLINE=1). Run your command once with "
            "HF_HUB_OFFLINE=0 in front of it to download the model."
        ) from err


def embed_chunks(chunks: list[TextNode], embed_model: BaseEmbedding) -> list[TextNode]:
    """Set `.embedding` on each chunk (in place) and return the chunks.

    Embeds metadata + text (LlamaIndex's default, MetadataMode.EMBED), the
    same thing VectorStoreIndex would embed, so vectors stay consistent.
    """
    texts = [c.get_content(metadata_mode=MetadataMode.EMBED) for c in chunks]
    vectors = embed_model.get_text_embedding_batch(texts)
    for chunk, vector in zip(chunks, vectors):
        chunk.embedding = vector
    return chunks
