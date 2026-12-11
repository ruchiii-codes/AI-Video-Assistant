from pathlib import Path

import pytest
from pydub import AudioSegment

from utils import audio_processor
from utils.audio_processor import convert_to_wav, download_youtube_audio, process_input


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
