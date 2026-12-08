"""Turn chunks into embedding vectors with a local model."""

import os

# Must be set before huggingface_hub is imported. We only download the
# model; no usage pings. (Document text never leaves the machine anyway:
# embedding runs locally.)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from llama_index.core.base.embeddings.base import BaseEmbedding  # noqa: E402
from llama_index.core.schema import MetadataMode, TextNode  # noqa: E402
from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # noqa: E402

# bge-m3 reads up to 8192 tokens, so our 1024-token chunks are embedded in
# full. (bge-small-en-v1.5 stops at 512 and silently ignored the rest.)
EMBED_MODEL_NAME = "BAAI/bge-m3"
EMBED_DIM = 1024  # vector length of bge-m3; Qdrant needs this in v0.2


def get_embed_model(model_name: str = EMBED_MODEL_NAME) -> BaseEmbedding:
    """Load the local embedding model (downloads once, then cached).

    bge-m3 needs no query instruction prefix; LlamaIndex adds one only
    for the older English/Chinese BGE models.
    """
    return HuggingFaceEmbedding(model_name=model_name)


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
