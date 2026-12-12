import wave
from pathlib import Path

import pytest
from pydub import AudioSegment

from utils import audio_processor
from utils.audio_processor import (
    DEFAULT_MAX_AUDIO_MINUTES,
    AudioTooLongError,
    check_audio_length,
    convert_to_wav,
    download_youtube_audio,
    max_audio_minutes,
    minutes_text,
    process_input,
    wav_duration_seconds,
)


@pytest.fixture
def user_wav(tmp_path):
    """The user's own audio file in their own folder (pydub writes WAV without FFmpeg)."""
    folder = tmp_path / "my_videos"
    folder.mkdir()
    path = folder / "meeting.wav"
    AudioSegment.silent(duration=1000, frame_rate=44100).export(path, format="wav")
    return path


@pytest.fixture
def work_dir(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    return folder


def test_convert_to_wav_writes_only_into_output_dir(user_wav, work_dir):
    original = user_wav.read_bytes()

    output = Path(convert_to_wav(str(user_wav), str(work_dir)))

    assert output.parent == work_dir
    audio = AudioSegment.from_wav(output)
    assert (audio.frame_rate, audio.channels) == (16000, 1)
    # The user's file is only read: same bytes, nothing added next to it
    assert user_wav.read_bytes() == original
    assert list(user_wav.parent.iterdir()) == [user_wav]


def test_process_input_local_file_creates_everything_in_work_dir(user_wav, work_dir):
    original = user_wav.read_bytes()

    chunks = process_input(str(user_wav), work_dir=str(work_dir))

    assert chunks
    assert all(Path(chunk).parent == work_dir for chunk in chunks)
    assert user_wav.read_bytes() == original
    assert list(user_wav.parent.iterdir()) == [user_wav]


def test_process_input_youtube_downloads_into_work_dir(monkeypatch, work_dir):
    received = {}

    def fake_download(url, output_dir):
        received["output_dir"] = output_dir
        path = Path(output_dir) / "abc123.wav"
        AudioSegment.silent(duration=1000).export(path, format="wav")
        return str(path)

    monkeypatch.setattr(audio_processor, "download_youtube_audio", fake_download)

    chunks = process_input("https://www.youtube.com/watch?v=abc123", work_dir=str(work_dir))

    assert received == {"output_dir": str(work_dir)}
    assert all(Path(chunk).parent == work_dir for chunk in chunks)


def test_download_youtube_audio_saves_into_output_dir(monkeypatch, work_dir):
    received = {}

    class FakeYoutubeDL:
        def __init__(self, options):
            received["outtmpl"] = options["outtmpl"]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download):
            return {"id": "abc123", "ext": "webm"}

        def prepare_filename(self, info):
            return received["outtmpl"] % info

    monkeypatch.setattr(audio_processor.yt_dlp, "YoutubeDL", FakeYoutubeDL)

    path = download_youtube_audio("https://www.youtube.com/watch?v=abc123", str(work_dir))

    assert Path(received["outtmpl"]).parent == work_dir
    assert Path(path) == work_dir / "abc123.wav"


# Maximum audio length


def silent_wav(path, seconds, frame_rate=8000):
    """A silent mono WAV of an exact length (written with the standard library)."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(frame_rate)
        wav.writeframes(b"\x00\x00" * int(seconds * frame_rate))
    return str(path)


def test_wav_duration_seconds_is_exact(tmp_path):
    path = silent_wav(tmp_path / "a.wav", 90)

    assert wav_duration_seconds(path) == 90


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        (None, DEFAULT_MAX_AUDIO_MINUTES),  # not set
        ("30", 30),
        (" 40 ", 40),
        ("", DEFAULT_MAX_AUDIO_MINUTES),
        ("0", DEFAULT_MAX_AUDIO_MINUTES),
        ("-5", DEFAULT_MAX_AUDIO_MINUTES),
        ("abc", DEFAULT_MAX_AUDIO_MINUTES),
        ("2.5", DEFAULT_MAX_AUDIO_MINUTES),
    ],
)
def test_max_audio_minutes_setting(monkeypatch, setting, expected):
    if setting is not None:
        monkeypatch.setenv("MAX_AUDIO_MINUTES", setting)

    assert max_audio_minutes() == expected


def test_default_maximum_is_25_minutes():
    assert DEFAULT_MAX_AUDIO_MINUTES == 25


@pytest.mark.parametrize("seconds", [59, 60])  # exactly the limit is allowed
def test_audio_up_to_the_limit_is_accepted(tmp_path, monkeypatch, seconds):
    monkeypatch.setenv("MAX_AUDIO_MINUTES", "1")

    check_audio_length(silent_wav(tmp_path / "a.wav", seconds))  # no error


def test_audio_over_the_limit_is_rejected_with_both_lengths(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_MINUTES", "1")

    with pytest.raises(AudioTooLongError) as error:
        check_audio_length(silent_wav(tmp_path / "a.wav", 61))

    assert "This audio is 2 minutes long." in str(error.value)
    assert "The maximum is 1 minute." in str(error.value)


@pytest.mark.parametrize(
    ("minutes", "text"), [(1, "1 minute"), (2, "2 minutes"), (25, "25 minutes")]
)
def test_minutes_text(minutes, text):
    assert minutes_text(minutes) == text


def test_default_limit_applies_when_not_set(tmp_path):
    limit_seconds = DEFAULT_MAX_AUDIO_MINUTES * 60

    check_audio_length(silent_wav(tmp_path / "ok.wav", limit_seconds, frame_rate=100))
    with pytest.raises(AudioTooLongError):
        check_audio_length(silent_wav(tmp_path / "long.wav", limit_seconds + 1, frame_rate=100))


def test_too_long_audio_stops_before_chunking(tmp_path, monkeypatch, work_dir):
    monkeypatch.setenv("MAX_AUDIO_MINUTES", "1")
    source = silent_wav(tmp_path / "long.wav", 61)
    chunked = []
    monkeypatch.setattr(audio_processor, "chunk_audio", lambda path: chunked.append(path))

    with pytest.raises(AudioTooLongError):
        process_input(source, work_dir=str(work_dir))

    assert chunked == []
