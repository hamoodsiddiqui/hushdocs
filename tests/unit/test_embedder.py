import pytest
from llama_index.core import MockEmbedding
from llama_index.core.schema import TextNode

from mcp_rag.embeddings import embedder
from mcp_rag.embeddings.embedder import embed_chunks


class RecordingEmbedding(MockEmbedding):
    """Fake model that remembers which texts it was asked to embed."""

    seen: list = []

    def _get_text_embeddings(self, texts):
        self.seen.extend(texts)
        return super()._get_text_embeddings(texts)


def chunk(text, page=1):
    return TextNode(text=text, metadata={"source": "a.pdf", "page": page})


def test_each_chunk_gets_a_vector_of_model_dim():
    chunks = embed_chunks([chunk("one"), chunk("two")], MockEmbedding(embed_dim=8))

    assert len(chunks) == 2
    assert all(len(c.embedding) == 8 for c in chunks)


def test_returns_same_chunk_objects_in_order():
    original = [chunk("one"), chunk("two")]

    result = embed_chunks(original, MockEmbedding(embed_dim=8))

    assert result[0] is original[0]
    assert result[1] is original[1]


def test_metadata_is_embedded_with_text():
    model = RecordingEmbedding(embed_dim=8)
    model.seen = []

    embed_chunks([chunk("hello", page=3)], model)

    assert "hello" in model.seen[0]
    assert "a.pdf" in model.seen[0]
    assert "page: 3" in model.seen[0]


def test_empty_input_gives_empty_list():
    assert embed_chunks([], MockEmbedding(embed_dim=8)) == []


# --- get_embed_model: missing model in offline mode ---

def raise_oserror(**kwargs):
    raise OSError("couldn't connect to 'https://huggingface.co'")


def test_missing_model_offline_gives_download_hint(monkeypatch):
    monkeypatch.setattr(embedder, "HuggingFaceEmbedding", raise_oserror)
    monkeypatch.setattr(embedder, "is_offline_mode", lambda: True)

    with pytest.raises(OSError, match="HF_HUB_OFFLINE=0"):
        embedder.get_embed_model("some/model")


def test_missing_model_online_keeps_original_error(monkeypatch):
    monkeypatch.setattr(embedder, "HuggingFaceEmbedding", raise_oserror)
    monkeypatch.setattr(embedder, "is_offline_mode", lambda: False)

    with pytest.raises(OSError, match="couldn't connect"):
        embedder.get_embed_model("some/model")


# --- model_kwargs: fp16 on GPU, fp32 on CPU ---

def test_model_kwargs_gpu_uses_fp16():
    import torch

    assert embedder.model_kwargs(cuda_available=True) == {"torch_dtype": torch.float16}


def test_model_kwargs_cpu_keeps_default_precision():
    assert embedder.model_kwargs(cuda_available=False) == {}


def test_get_embed_model_passes_model_kwargs(monkeypatch):
    seen = {}
    monkeypatch.setattr(embedder, "HuggingFaceEmbedding", lambda **kw: seen.update(kw) or "model")
    monkeypatch.setattr(embedder.torch.cuda, "is_available", lambda: False)

    assert embedder.get_embed_model() == "model"
    assert seen == {"model_name": embedder.EMBED_MODEL_NAME, "model_kwargs": {}}
