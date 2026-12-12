import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Remove real API keys so no test can call a real service.

    Also remove the app password and Hugging Face markers, so a password in
    the developer's own .env can never lock the app during tests, and the
    audio-length setting, so tests always start from the default.
    """
    for name in (
        "GROQ_API_KEY",
        "SARVAM_API_KEY",
        "APP_PASSWORD",
        "HF_SPACE_ID",
        "SPACE_ID",
        "MAX_AUDIO_MINUTES",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_rag(monkeypatch, tmp_path):
    """Fake embeddings + a temporary Chroma folder for vector store tests."""
    monkeypatch.setattr(
        "core.vector_store.get_embeddings",
        lambda: DeterministicFakeEmbedding(size=64),
    )
    monkeypatch.setattr("core.vector_store.CHROMA_DIR", str(tmp_path / "chroma"))
    return tmp_path / "chroma"
