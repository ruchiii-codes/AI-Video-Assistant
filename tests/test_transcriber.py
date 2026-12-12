import pytest
import requests
import torch
from pydub import AudioSegment

from core.transcriber import (
    SARVAM_STT_TRANSLATE_URL,
    _send_to_sarvam,
    load_model,
    transcribe_all,
    transcribe_chunk_sarvam,
    transcribe_chunk_whisper,
)


def test_sarvam_without_api_key_raises_error():
    with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
        transcribe_chunk_sarvam("any.wav")


def test_sarvam_splits_audio_into_25_second_pieces(tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    audio_file = tmp_path / "long.wav"
    AudioSegment.silent(duration=60_000).export(
        audio_file, format="wav"
    )

    recorded = []


    def fake_send(piece_path):
        length = len(AudioSegment.from_wav(piece_path))
        recorded.append(length)
        return f"part{len(recorded)}"

    monkeypatch.setattr(
        "core.transcriber._send_to_sarvam", fake_send
    )

    result = transcribe_chunk_sarvam(str(audio_file))

    assert recorded == [25000, 25000, 10000]
    assert result == "part1 part2 part3"


def test_sarvam_deletes_temp_pieces_even_when_api_fails(
        tmp_path, monkeypatch
):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    audio_file = tmp_path / "long.wav"
    AudioSegment.silent(duration=60_000).export(
        audio_file, format="wav"
    )


    def fake_send(piece_path):
        raise ConnectionError("Sarvam is down")

    monkeypatch.setattr(
        "core.transcriber._send_to_sarvam", fake_send
    )

    with pytest.raises(ConnectionError, match="Sarvam is down"):
        transcribe_chunk_sarvam(str(audio_file))

    leftovers = [
        f.name for f in tmp_path.iterdir() if "_sv_" in f.name
    ]

    assert leftovers == []


class FakeResponse:
    def __init__(self, ok=True, data=None, status_code=200):
        self.ok = ok
        self.status_code = status_code
        self.text = str(data)
        self._data = data or {}

    def json(self):
        return self._data

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"{self.status_code} error")


def test_send_to_sarvam_returns_transcript_and_sends_key(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    audio_file = tmp_path / "small.wav"
    AudioSegment.silent(duration=5000).export(
        audio_file, format="wav"
    )

    recorded = {}

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        recorded["url"] = url
        recorded["headers"] = headers

        return FakeResponse(
            data={"transcript": "hello world"}
        )

    monkeypatch.setattr(
        "core.transcriber.requests.post", fake_post
    )

    result = _send_to_sarvam(str(audio_file))

    assert result == "hello world"
    assert recorded["headers"]["api-subscription-key"] == "test-key"
    assert recorded["url"] == SARVAM_STT_TRANSLATE_URL


def test_send_to_sarvam_raises_on_http_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    audio_file = tmp_path / "small.wav"
    AudioSegment.silent(duration=5000).export(
        audio_file, format="wav"
    )

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        return FakeResponse(
            ok=False,
            status_code=429,
            data={"error": "rate limited"}
        )

    monkeypatch.setattr(
        "core.transcriber.requests.post", fake_post
    )

    with pytest.raises(requests.HTTPError):
        _send_to_sarvam(str(audio_file))


def test_load_model_loads_whisper_only_once(monkeypatch):
    monkeypatch.setattr("core.transcriber._model", None)
    monkeypatch.setenv("WHISPER_MODEL", "tiny")

    calls = []

    def fake_load_model(name):
        calls.append(name)
        return "FAKE_MODEL"

    monkeypatch.setattr(
        "core.transcriber.whisper.load_model",
        fake_load_model
    )

    first = load_model()
    second = load_model()

    assert calls == ["tiny"]
    assert first == "FAKE_MODEL"
    assert second == "FAKE_MODEL"


def test_transcribe_all_routes_to_correct_engine(monkeypatch):
    monkeypatch.setattr(
        "core.transcriber.transcribe_chunk_whisper",
        lambda path: "W"
    )

    monkeypatch.setattr(
        "core.transcriber.transcribe_chunk_sarvam",
        lambda path: "S"
    )

    assert transcribe_all(["a", "b"], language="english") == "W W"

    assert transcribe_all(["a", "b"], language="hinglish") == "S S"

    assert transcribe_all(["a"], language="Hinglish") == "S"


class FakeWhisperModel:
    """Records what transcribe_chunk_whisper passes to Whisper."""

    def __init__(self, device):
        self.device = torch.device(device)  # no GPU needed: only the type is read
        self.received = None

    def transcribe(self, path, **options):
        self.received = {"path": path, **options}
        return {"text": "hello"}


def test_whisper_on_cpu_uses_english_and_fp32(monkeypatch):
    model = FakeWhisperModel("cpu")
    monkeypatch.setattr("core.transcriber.load_model", lambda: model)

    assert transcribe_chunk_whisper("chunk.wav") == "hello"
    assert model.received == {
        "path": "chunk.wav",
        "task": "transcribe",
        "language": "en",
        "fp16": False,
    }


def test_whisper_on_gpu_keeps_fp16(monkeypatch):
    model = FakeWhisperModel("cuda")
    monkeypatch.setattr("core.transcriber.load_model", lambda: model)

    transcribe_chunk_whisper("chunk.wav")

    assert model.received["fp16"] is True
    assert model.received["language"] == "en"
