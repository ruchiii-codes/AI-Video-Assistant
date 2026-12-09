import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Remove real API keys so no test can call a real service."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)


@pytest.fixture
def fake_rag(monkeypatch, tmp_path):
    """Fake embeddings + a temporary Chroma folder for vector store tests."""
    monkeypatch.setattr(
        "core.vector_store.get_embeddings",
        lambda: DeterministicFakeEmbedding(size=64),
    )
    monkeypatch.setattr("core.vector_store.CHROMA_DIR", str(tmp_path / "chroma"))
    return tmp_path / "chroma"
