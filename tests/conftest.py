import pytest


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Remove real API keys so no test can call a real service."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)