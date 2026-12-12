"""Uses the real bge-m3 model (downloaded once, then cached)."""

import numpy as np
import torch
import pytest
from llama_index.core.schema import TextNode

from mcp_rag.embeddings.embedder import EMBED_DIM, EMBED_MODEL_NAME, embed_chunks, get_embed_model


@pytest.fixture(scope="module")
def model():
    return get_embed_model()


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_vectors_have_expected_dimension(model):
    chunks = embed_chunks([TextNode(text="Some text.")], model)

    assert len(chunks[0].embedding) == EMBED_DIM
    assert len(model.get_query_embedding("a question")) == EMBED_DIM


def test_same_text_gives_same_vector(model):
    a = model.get_text_embedding("The invoice is due in 30 days.")
    b = model.get_text_embedding("The invoice is due in 30 days.")

    assert np.allclose(a, b)


def test_full_chunk_is_embedded_without_truncation(model):
    # ~1000 tokens, like a full 1024-token chunk. If the model truncated,
    # a different ending would not change the vector.
    base = "The invoice is due within 30 days. " * 130
    a = model.get_text_embedding(base)
    b = model.get_text_embedding(base + " A different ending about cats.")

    assert not np.allclose(a, b)


def test_related_chunk_scores_higher_than_unrelated(model):
    pay, cat = embed_chunks(
        [
            TextNode(text="The invoice is due within 30 days of delivery."),
            TextNode(text="Our cat sleeps on the windowsill every afternoon."),
        ],
        model,
    )
    q = model.get_query_embedding("When do I have to pay?")

    assert cosine(q, pay.embedding) > cosine(q, cat.embedding)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 is only used on a CUDA GPU")
def test_gpu_model_is_fp16_and_matches_fp32(model):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    assert next(model._model.parameters()).dtype == torch.float16
    fp32 = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)  # library default precision
    texts = ["Invoices must be paid within 30 days.", "Cats sleep most of the day.", "x " * 900]
    for text in texts:
        assert cosine(model.get_text_embedding(text), fp32.get_text_embedding(text)) > 0.999
