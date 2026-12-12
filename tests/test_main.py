from pathlib import Path

import groq
import httpx
import pytest
import requests
from pydub.exceptions import CouldntDecodeError
from yt_dlp.utils import DownloadError

import main
from main import (
    REQUIRED_API_KEYS,
    EmptyTranscriptError,
    error_message,
    missing_api_keys,
    run_pipeline,
)
from utils.audio_processor import AudioTooLongError

TRANSCRIPT = "We agreed to launch the beta on 15th January. " * 100


@pytest.fixture
def fake_pipeline(monkeypatch):
    calls = []
    received = {}

    def fake_process_input(source, work_dir=None):
        calls.append("process_input")
        return ["chunk_0.wav", "chunk_1.wav"]

    def fake_transcribe_all(chunks, language="english"):
        calls.append("transcribe_all")
        return TRANSCRIPT

    def make_fake(name):
        # options: build_rag_chain also receives session_id (checked in its own test)
        def fake(transcript, **options):
            calls.append(name)
            received[name] = transcript
            return f"<{name}>"
    
        return fake

    # Patch the first two functions
    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "transcribe_all", fake_transcribe_all)

    # Patch the remaining six functions
    for name in [
        "generate_title",
        "summarize",
        "extract_action_items",
        "extract_key_decisions",
        "extract_questions",
        "build_rag_chain",
    ]:
        monkeypatch.setattr(main, name, make_fake(name))

    return calls, received


def test_run_pipeline_calls_all_steps_in_order(fake_pipeline):
    calls, received = fake_pipeline

    run_pipeline("video.mp4")

    assert calls == [
        "process_input",
        "transcribe_all",
        "generate_title",
        "summarize",
        "extract_action_items",
        "extract_key_decisions",
        "extract_questions",
        "build_rag_chain",
    ]

    assert received == {
        "generate_title": TRANSCRIPT,
        "summarize": TRANSCRIPT,
        "extract_action_items": TRANSCRIPT,
        "extract_key_decisions": TRANSCRIPT,
        "extract_questions": TRANSCRIPT,
        "build_rag_chain": TRANSCRIPT,
    }

def test_run_pipeline_passes_language_to_transcriber(
    fake_pipeline, monkeypatch
):
    received = {}

    def fake_transcribe_all(chunks, language="english"):
        received["chunks"] = chunks
        received["language"] = language
        return TRANSCRIPT

    monkeypatch.setattr(main, "transcribe_all", fake_transcribe_all)

    run_pipeline("video.mp4", language="hinglish")

    assert received["chunks"] == ["chunk_0.wav", "chunk_1.wav"]
    assert received["language"] == "hinglish"


@pytest.mark.parametrize("empty_transcript", ["", " \n\t "])
def test_run_pipeline_stops_on_empty_transcript(
    fake_pipeline, monkeypatch, empty_transcript
):
    calls = []

    def fake_transcribe_all(chunks, language="english"):
        return empty_transcript

    def make_spy(name):
        def spy(transcript):
            calls.append(name)
            return f"<{name}>"

        return spy

    monkeypatch.setattr(main, "transcribe_all", fake_transcribe_all)

    for name in [
        "generate_title",
        "summarize",
        "extract_action_items",
        "extract_key_decisions",
        "extract_questions",
        "build_rag_chain",
    ]:
        monkeypatch.setattr(main, name, make_spy(name))

    with pytest.raises(EmptyTranscriptError):
        run_pipeline("silent_video.mp4")

    assert calls == []


def test_run_pipeline_stops_on_too_long_audio(fake_pipeline, monkeypatch):
    calls, _ = fake_pipeline

    def too_long(source, work_dir=None):
        calls.append("process_input")
        raise AudioTooLongError("This audio is 47 minutes long. The maximum is 25 minutes.")

    monkeypatch.setattr(main, "process_input", too_long)

    with pytest.raises(AudioTooLongError):
        run_pipeline("long_video.mp4")

    assert calls == ["process_input"]  # no transcription, no Groq, no chat index


def test_run_pipeline_returns_expected_keys(fake_pipeline):
    result = run_pipeline("video.mp4")

    # Comparing whole dicts checks the 7 keys AND that each value came from the right step
    assert result == {
        "title": "<generate_title>",
        "transcript": TRANSCRIPT,
        "summary": "<summarize>",
        "action_items": "<extract_action_items>",
        "key_decisions": "<extract_key_decisions>",
        "open_questions": "<extract_questions>",
        "rag_chain": "<build_rag_chain>",
    }


def test_run_pipeline_reports_progress_before_each_step(fake_pipeline):
    calls, _ = fake_pipeline

    # Progress messages go into the SAME list as the fake steps,
    # so we can check each message arrives right BEFORE its step runs
    run_pipeline("video.mp4", on_step=lambda message: calls.append(f"step:{message}"))

    assert calls == [
        "step:Preparing audio",
        "process_input",
        "step:Transcribing audio",
        "transcribe_all",
        "step:Generating title",
        "generate_title",
        "step:Summarizing",
        "summarize",
        "step:Extracting action items, decisions and questions",
        "extract_action_items",
        "extract_key_decisions",
        "extract_questions",
        "step:Building chat index",
        "build_rag_chain",
    ]


def test_run_pipeline_progress_stops_at_empty_transcript(fake_pipeline, monkeypatch):
    monkeypatch.setattr(main, "transcribe_all", lambda chunks, language="english": "")
    messages = []

    with pytest.raises(EmptyTranscriptError):
        run_pipeline("silent_video.mp4", on_step=messages.append)

    # The UI must not show "Generating title" etc. for a silent video
    assert messages == ["Preparing audio", "Transcribing audio"]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, None),  # CLI: shared on-disk index
        ({"session_id": "abc123"}, "abc123"),  # web app: private index per session
    ],
)
def test_run_pipeline_passes_session_id_to_chat_index(
    fake_pipeline, monkeypatch, options, expected
):
    received = {}

    def fake_build_rag_chain(transcript, session_id=None):
        received["session_id"] = session_id
        return "<build_rag_chain>"

    monkeypatch.setattr(main, "build_rag_chain", fake_build_rag_chain)

    run_pipeline("video.mp4", **options)

    assert received == {"session_id": expected}


# Temporary audio files


@pytest.fixture
def source_file(tmp_path):
    """The user's own video file: must never be changed or deleted."""
    path = tmp_path / "my_videos" / "meeting.mp4"
    path.parent.mkdir()
    path.write_bytes(b"user's original video")
    return path


@pytest.mark.parametrize(
    "scenario", ["success", "download_error", "transcription_error", "empty_transcript"]
)
def test_run_pipeline_deletes_temp_audio_but_keeps_source(
    fake_pipeline, monkeypatch, source_file, scenario
):
    work_dirs = []

    def fake_process_input(source, work_dir):
        work_dirs.append(Path(work_dir))
        (Path(work_dir) / "abc123.webm.part").write_bytes(b"partial download")
        if scenario == "download_error":
            raise RuntimeError("download failed half-way")
        chunk = Path(work_dir) / "meeting_converted.wav_chunk_0.wav"
        chunk.write_bytes(b"audio")
        return [str(chunk)]

    def fake_transcribe_all(chunks, language="english"):
        # The chunks must still exist while they are being transcribed
        assert all(Path(chunk).exists() for chunk in chunks)
        if scenario == "transcription_error":
            raise RuntimeError("Sarvam returned 500")
        return "" if scenario == "empty_transcript" else TRANSCRIPT

    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "transcribe_all", fake_transcribe_all)

    if scenario == "success":
        run_pipeline(str(source_file))
    else:
        with pytest.raises((RuntimeError, EmptyTranscriptError)):
            run_pipeline(str(source_file))

    assert len(work_dirs) == 1
    assert not work_dirs[0].exists()  # the temp folder and all its files are gone
    assert source_file.read_bytes() == b"user's original video"
    assert list(source_file.parent.iterdir()) == [source_file]  # nothing added next to it


def test_each_run_gets_its_own_temp_folder(fake_pipeline, monkeypatch):
    work_dirs = []

    def fake_process_input(source, work_dir):
        work_dirs.append(work_dir)
        return ["chunk_0.wav"]

    monkeypatch.setattr(main, "process_input", fake_process_input)

    run_pipeline("video.mp4")
    run_pipeline("video.mp4")

    # Two users analysing the same video must never share (or delete) each other's files
    assert work_dirs[0] != work_dirs[1]


# API key check and user-facing error messages

# Raw text inside an error (like a server response): must never be shown to the user
RAW_DETAIL = "RAW-SERVER-DETAIL-12345"
GROQ_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def groq_status_error(error_class, status):
    response = httpx.Response(status, request=GROQ_REQUEST, json={"error": RAW_DETAIL})
    return error_class(f"Error code: {status} - {RAW_DETAIL}", response=response, body=None)


def test_every_supported_language_has_required_keys():
    assert set(REQUIRED_API_KEYS) == set(main.SUPPORTED_LANGUAGES)


@pytest.mark.parametrize(
    ("language", "keys_set", "expected_missing"),
    [
        ("english", {}, ["GROQ_API_KEY"]),
        ("english", {"GROQ_API_KEY": "k"}, []),
        ("english", {"SARVAM_API_KEY": "k"}, ["GROQ_API_KEY"]),
        ("english", {"GROQ_API_KEY": ""}, ["GROQ_API_KEY"]),  # empty counts as missing
        ("hinglish", {}, ["GROQ_API_KEY", "SARVAM_API_KEY"]),
        ("hinglish", {"GROQ_API_KEY": "k"}, ["SARVAM_API_KEY"]),
        ("hinglish", {"SARVAM_API_KEY": "k"}, ["GROQ_API_KEY"]),
        ("hinglish", {"GROQ_API_KEY": "k", "SARVAM_API_KEY": "k"}, []),
    ],
)
def test_missing_api_keys(monkeypatch, language, keys_set, expected_missing):
    for name, value in keys_set.items():
        monkeypatch.setenv(name, value)

    assert missing_api_keys(language) == expected_missing


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(DownloadError(RAW_DETAIL), "Couldn't download this YouTube video", id="download"),
        pytest.param(CouldntDecodeError(RAW_DETAIL), "Couldn't read this file", id="unreadable-file"),
        pytest.param(
            groq_status_error(groq.AuthenticationError, 401), "Groq rejected the API key", id="groq-401"
        ),
        pytest.param(groq_status_error(groq.RateLimitError, 429), "rate limit", id="groq-429"),
        pytest.param(
            groq_status_error(groq.APIStatusError, 413), "too large for the AI service", id="groq-413"
        ),
        pytest.param(
            groq_status_error(groq.InternalServerError, 500),
            "The AI service (Groq) returned an error",
            id="groq-500",
        ),
        pytest.param(
            groq.APIConnectionError(message=RAW_DETAIL, request=GROQ_REQUEST),
            "Couldn't reach Groq",
            id="groq-no-connection",
        ),
        pytest.param(
            groq.APITimeoutError(request=GROQ_REQUEST), "Couldn't reach Groq", id="groq-timeout"
        ),
        pytest.param(groq.GroqError(RAW_DETAIL), "The AI service (Groq) returned an error", id="groq-other"),
        pytest.param(
            requests.HTTPError(RAW_DETAIL), "Sarvam AI couldn't transcribe", id="sarvam-http-error"
        ),
        pytest.param(
            requests.ConnectionError(RAW_DETAIL), "Sarvam AI couldn't transcribe", id="sarvam-no-connection"
        ),
        pytest.param(ValueError(RAW_DETAIL), "Something went wrong", id="unexpected"),
    ],
)
def test_error_message_is_friendly_and_hides_raw_details(error, expected):
    message = error_message(error)

    assert expected in message
    assert RAW_DETAIL not in message


def test_413_message_does_not_guess_the_cause():
    message = error_message(groq_status_error(groq.APIStatusError, 413))

    for guess in ("free tier", "shorter video", "duration"):
        assert guess not in message.lower()


def fake_cli_input(monkeypatch, answers):
    """Feed the CLI's input() prompts from a list."""
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))


def test_cli_stops_before_the_pipeline_when_a_key_is_missing(monkeypatch, capsys):
    fake_cli_input(monkeypatch, ["video.mp4", "hinglish"])
    monkeypatch.setenv("GROQ_API_KEY", "k")
    calls = []
    monkeypatch.setattr(main, "run_pipeline", lambda *args, **kwargs: calls.append(args))

    with pytest.raises(SystemExit) as stop:
        main.cli()

    assert stop.value.code == 1
    assert calls == []
    output = capsys.readouterr().out
    assert "Missing API key: SARVAM_API_KEY" in output
    assert "GROQ_API_KEY" not in output


def test_cli_runs_the_pipeline_when_keys_are_set(monkeypatch):
    fake_cli_input(monkeypatch, ["video.mp4", "hinglish", "exit"])
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("SARVAM_API_KEY", "k")
    calls = []

    def fake_run_pipeline(source, language="english"):
        calls.append((source, language))
        return {
            "title": "t",
            "summary": "s",
            "action_items": "a",
            "key_decisions": "d",
            "open_questions": "q",
            "rag_chain": None,
        }

    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    main.cli()

    assert calls == [("video.mp4", "hinglish")]


