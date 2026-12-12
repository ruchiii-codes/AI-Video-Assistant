import time
from pathlib import Path

import groq
import httpx
import pytest
import requests
from pydub.exceptions import CouldntDecodeError
from streamlit.testing.v1 import AppTest
from yt_dlp.utils import DownloadError

import core.rag_engine
import main
from utils import auth
from utils.audio_processor import AudioTooLongError
from utils.uploads import save_upload, temporary_upload

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

FAKE_RESULT = {
    "title": "Sprint Planning Meeting",
    "transcript": "We agreed to launch the beta on 15th January.",
    "summary": "- Beta launch moved to 15th January",
    "action_items": "1. Rahul fixes the login bug by Friday",
    "key_decisions": "1. Launch the beta on 15th January",
    "open_questions": "1. Firebase or own server for notifications?",
    "rag_chain": "FAKE_CHAIN",
}

FAKE_KEY = "test-key-not-real"
# Raw text inside an error (like a server response): must never reach the page
RAW_DETAIL = "RAW-SERVER-DETAIL-12345"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def groq_status_error(error_class, status):
    """A Groq API error as the groq SDK raises it, carrying a raw response body."""
    request = httpx.Request("POST", GROQ_URL)
    response = httpx.Response(status, request=request, json={"error": RAW_DETAIL})
    return error_class(f"Error code: {status} - {RAW_DETAIL}", response=response, body=None)


@pytest.fixture
def fake_app(monkeypatch):
    """The real app.py, with run_pipeline and ask_question replaced by fakes."""
    calls = {"pipeline": [], "questions": [], "session_ids": []}

    def fake_run_pipeline(source, language="english", on_step=None, session_id=None):
        calls["pipeline"].append((source, language, on_step is not None))
        calls["session_ids"].append(session_id)
        if on_step is not None:
            on_step("Preparing audio")
            on_step("Transcribing audio")
        return dict(FAKE_RESULT)

    def fake_ask_question(rag_chain, question):
        calls["questions"].append((rag_chain, question))
        return f"Answer to: {question}"

    # app.py does `from main import run_pipeline` on every run, so patching
    # the attribute on the module makes the app pick up the fake
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(core.rag_engine, "ask_question", fake_ask_question)
    # Fake keys pass the app's key check; the fakes above never use them
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("SARVAM_API_KEY", FAKE_KEY)

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    return at, calls


def analyse_url(at, url="https://www.youtube.com/watch?v=abc123", language=None):
    if language:
        at.selectbox[0].set_value(language)
    at.text_input[0].input(url)
    analyse_button(at).click().run()


def analyse_button(at):
    # Main-area buttons (e.g. "Clear chat") are listed first, so look in the sidebar
    return at.sidebar.button[0]


def all_markdown(at):
    return " ".join(m.value for m in at.markdown)


def chat_messages(at):
    return [(msg.name, msg.markdown[0].value) for msg in at.chat_message]


def test_start_page_shows_hint_and_no_results(fake_app):
    at, calls = fake_app

    assert not at.exception
    assert "Choose a YouTube URL" in at.info[0].value
    assert len(at.chat_input) == 0
    assert calls["pipeline"] == []


def test_empty_url_shows_error_and_does_not_run_pipeline(fake_app):
    at, calls = fake_app

    analyse_button(at).click().run()

    assert at.error[0].value == "Please enter a YouTube URL."
    assert calls["pipeline"] == []


def test_valid_url_runs_pipeline_and_shows_results(fake_app):
    at, calls = fake_app

    analyse_url(at)

    assert not at.exception
    assert calls["pipeline"] == [("https://www.youtube.com/watch?v=abc123", "english", True)]
    assert at.main.header[0].value == FAKE_RESULT["title"]
    text = all_markdown(at)
    for key in ("summary", "action_items", "key_decisions", "open_questions"):
        assert FAKE_RESULT[key] in text
    assert "⏳ Transcribing audio" in text  # live progress from on_step
    assert FAKE_RESULT["transcript"] in at.code[0].value


def test_hinglish_is_passed_to_pipeline(fake_app):
    at, calls = fake_app

    analyse_url(at, language="hinglish")

    assert calls["pipeline"][0][1] == "hinglish"


def test_empty_transcript_shows_warning_and_no_results(fake_app, monkeypatch):
    at, _ = fake_app

    def silent(source, language="english", on_step=None, session_id=None):
        raise main.EmptyTranscriptError("No speech detected in the audio.")

    monkeypatch.setattr(main, "run_pipeline", silent)
    analyse_url(at)

    assert not at.exception
    assert "No speech detected" in at.warning[0].value
    assert len(at.main.header) == 0
    assert len(at.chat_input) == 0


def test_download_error_shows_friendly_message(fake_app, monkeypatch):
    at, _ = fake_app

    def blocked(source, language="english", on_step=None, session_id=None):
        raise DownloadError("HTTP Error 403")

    monkeypatch.setattr(main, "run_pipeline", blocked)
    analyse_url(at)

    assert not at.exception
    assert "Couldn't download this YouTube video" in at.error[0].value
    assert len(at.main.header) == 0


def test_too_long_audio_shows_its_message_and_no_results(fake_app, monkeypatch):
    at, _ = fake_app
    message = "This audio is 47 minutes long. The maximum is 25 minutes."

    def too_long(source, language="english", on_step=None, session_id=None):
        raise AudioTooLongError(message)

    monkeypatch.setattr(main, "run_pipeline", too_long)
    analyse_url(at)

    assert not at.exception
    assert at.error[0].value == message
    assert len(at.main.header) == 0
    assert len(at.chat_input) == 0


@pytest.mark.parametrize(
    ("setting", "shown"),
    [(None, "25 minutes"), ("40", "40 minutes"), ("1", "1 minute")],
)
def test_sidebar_shows_the_maximum_length(fake_app, monkeypatch, setting, shown):
    at, _ = fake_app
    if setting is not None:
        monkeypatch.setenv("MAX_AUDIO_MINUTES", setting)

    at.run()

    assert f"Maximum length: {shown}" in [c.value for c in at.caption]


# Missing API keys and service errors


def page_text(at):
    """All text the user can read on the page."""
    elements = [*at.error, *at.warning, *at.info, *at.markdown, *at.code]
    return " ".join(str(element.value) for element in elements)


@pytest.mark.parametrize("language", ["english", "hinglish"])
def test_missing_groq_key_stops_before_the_pipeline(fake_app, monkeypatch, language):
    at, calls = fake_app
    monkeypatch.delenv("GROQ_API_KEY")

    analyse_url(at, language=language)

    assert not at.exception
    assert "Missing API key" in at.error[0].value
    assert "GROQ_API_KEY" in at.error[0].value
    assert calls["pipeline"] == []


def test_hinglish_without_sarvam_key_stops_before_the_pipeline(fake_app, monkeypatch):
    at, calls = fake_app
    monkeypatch.delenv("SARVAM_API_KEY")

    analyse_url(at, language="hinglish")

    message = at.error[0].value
    assert "SARVAM_API_KEY" in message
    assert "GROQ_API_KEY" not in message  # that one is set
    assert FAKE_KEY not in page_text(at)  # key names only, never key values
    assert calls["pipeline"] == []


def test_english_does_not_need_sarvam_key(fake_app, monkeypatch):
    at, calls = fake_app
    monkeypatch.delenv("SARVAM_API_KEY")

    analyse_url(at, language="english")

    assert len(at.error) == 0
    assert len(calls["pipeline"]) == 1


@pytest.mark.parametrize(
    ("make_error", "expected"),
    [
        pytest.param(
            lambda: groq_status_error(groq.AuthenticationError, 401),
            "Groq rejected the API key",
            id="groq-wrong-key",
        ),
        pytest.param(
            lambda: groq_status_error(groq.RateLimitError, 429),
            "rate limit",
            id="groq-rate-limit",
        ),
        pytest.param(
            lambda: groq_status_error(groq.APIStatusError, 413),
            "too large for the AI service",
            id="groq-too-large",
        ),
        pytest.param(
            lambda: groq.APIConnectionError(message=RAW_DETAIL, request=httpx.Request("POST", GROQ_URL)),
            "Couldn't reach Groq",
            id="groq-no-connection",
        ),
        pytest.param(
            lambda: requests.HTTPError(f"403 Client Error: {RAW_DETAIL}"),
            "Sarvam AI couldn't transcribe",
            id="sarvam-http-error",
        ),
        pytest.param(
            lambda: CouldntDecodeError(f"Decoding failed. ffmpeg returned error code: 1 {RAW_DETAIL}"),
            "Couldn't read this file",
            id="unreadable-file",
        ),
    ],
)
def test_service_errors_show_a_friendly_message(fake_app, monkeypatch, make_error, expected):
    at, _ = fake_app

    def failing(source, language="english", on_step=None, session_id=None):
        raise make_error()

    monkeypatch.setattr(main, "run_pipeline", failing)
    analyse_url(at)

    assert not at.exception  # no traceback on the page
    assert expected in at.error[0].value
    assert RAW_DETAIL not in page_text(at)  # no raw server text either
    assert len(at.main.header) == 0  # no half-finished results
    assert len(at.chat_input) == 0


def test_chat_error_shows_message_and_the_next_question_works(fake_app, monkeypatch):
    at, _ = fake_app
    analyse_url(at)
    at.chat_input[0].set_value("First?").run()

    def failing(rag_chain, question):
        raise groq_status_error(groq.RateLimitError, 429)

    monkeypatch.setattr(core.rag_engine, "ask_question", failing)
    at.chat_input[0].set_value("Second?").run()

    assert not at.exception
    assert "rate limit" in at.error[0].value
    assert RAW_DETAIL not in page_text(at)
    assert at.main.header[0].value == FAKE_RESULT["title"]  # results stay
    assert len(at.session_state["chat_history"]) == 2  # failed question not saved

    monkeypatch.setattr(core.rag_engine, "ask_question", lambda chain, q: f"Answer to: {q}")
    at.chat_input[0].set_value("Third?").run()

    assert chat_messages(at) == [
        ("user", "First?"),
        ("assistant", "Answer to: First?"),
        ("user", "Third?"),
        ("assistant", "Answer to: Third?"),
    ]


def test_chat_answers_and_history_survives_reruns(fake_app):
    at, calls = fake_app
    analyse_url(at)

    at.chat_input[0].set_value("When is the launch?").run()

    assert calls["questions"] == [("FAKE_CHAIN", "When is the launch?")]
    expected = [("user", "When is the launch?"), ("assistant", "Answer to: When is the launch?")]
    assert chat_messages(at) == expected

    at.run()  # any later interaction reruns the script

    assert chat_messages(at) == expected
    assert len(calls["pipeline"]) == 1  # the pipeline did NOT run again


def test_clear_chat_empties_history_but_keeps_results(fake_app):
    at, _ = fake_app
    analyse_url(at)
    at.chat_input[0].set_value("Hello?").run()

    clear = next(b for b in at.button if "Clear chat" in b.label)
    clear.click().run()

    assert chat_messages(at) == []
    assert at.main.header[0].value == FAKE_RESULT["title"]


def test_new_analysis_resets_chat(fake_app):
    at, calls = fake_app
    analyse_url(at)
    at.chat_input[0].set_value("Hello?").run()

    analyse_button(at).click().run()  # Analyse again (same URL still in the box)

    assert len(calls["pipeline"]) == 2
    assert chat_messages(at) == []


def test_session_id_is_passed_and_stays_the_same_across_reruns(fake_app):
    at, calls = fake_app
    analyse_url(at)
    at.chat_input[0].set_value("Hello?").run()
    analyse_button(at).click().run()  # second video, same browser session

    first, second = calls["session_ids"]
    assert first  # a real ID, not None or ""
    assert first == second


def test_each_browser_session_gets_its_own_id(fake_app):
    at, calls = fake_app
    other_user = AppTest.from_file(APP_PATH, default_timeout=60)
    other_user.run()

    analyse_url(at)
    analyse_url(other_user)

    first, second = calls["session_ids"]
    assert first != second


# Password protection

PASSWORD = "correct horse battery staple"
TEST_DELAY = 0.0123  # a recognisable value, so the test can spot the app's delay


@pytest.fixture
def locked_app(fake_app, monkeypatch):
    """The app with APP_PASSWORD set; time.sleep(TEST_DELAY) is recorded, not slept."""
    monkeypatch.setenv("APP_PASSWORD", PASSWORD)
    monkeypatch.setattr(auth, "WRONG_PASSWORD_DELAY", TEST_DELAY)
    delays = []
    real_sleep = time.sleep

    def recording_sleep(seconds):
        if seconds == TEST_DELAY:
            delays.append(seconds)
        else:
            real_sleep(seconds)  # Streamlit's own waits still work

    monkeypatch.setattr(time, "sleep", recording_sleep)

    at, calls = fake_app
    at.run()
    return at, calls, delays


def enter_password(at, password):
    at.text_input[0].input(password)
    at.button[0].click().run()


def test_password_screen_hides_the_whole_app(locked_app):
    at, calls, _ = locked_app

    assert not at.exception
    assert at.text_input[0].label == "Password"
    assert len(at.sidebar.button) == 0  # no Analyse button
    assert len(at.radio) == 0  # no input choices
    assert len(at.error) == 0  # no error before trying
    assert calls["pipeline"] == []


def test_wrong_password_keeps_the_app_locked(locked_app):
    at, calls, delays = locked_app

    enter_password(at, "wrong password")

    assert at.error[0].value == "Incorrect password."
    assert len(at.sidebar.button) == 0
    assert delays == [TEST_DELAY]  # guessing is slowed down
    assert calls["pipeline"] == []


def test_correct_password_unlocks_and_stays_unlocked(locked_app):
    at, calls, delays = locked_app

    enter_password(at, PASSWORD)
    assert len(at.error) == 0
    assert delays == []

    analyse_url(at)  # the sidebar is now available
    at.run()  # later reruns must not ask again

    assert len(calls["pipeline"]) == 1
    assert at.main.header[0].value == FAKE_RESULT["title"]


@pytest.mark.parametrize("marker", ["HF_SPACE_ID", "SPACE_ID"])
def test_on_hugging_face_without_password_the_app_is_disabled(fake_app, monkeypatch, marker):
    monkeypatch.setenv(marker, "owner/space")
    at, calls = fake_app

    at.run()

    assert "APP_PASSWORD is missing" in at.error[0].value
    assert len(at.text_input) == 0  # no way in, not even a password box
    assert len(at.sidebar.button) == 0
    assert calls["pipeline"] == []


class FakeUpload:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getbuffer(self):
        return memoryview(self._data)


def test_save_upload_writes_file(tmp_path):
    path = save_upload(FakeUpload("meeting.mp3", b"audio-bytes"), folder=tmp_path)

    assert Path(path) == tmp_path / "meeting.mp3"
    assert Path(path).read_bytes() == b"audio-bytes"


@pytest.mark.parametrize("name", ["../../evil.mp3", "..", ""])
def test_save_upload_cannot_escape_folder(tmp_path, name):
    folder = tmp_path / "uploads"

    path = Path(save_upload(FakeUpload(name, b"x"), folder=folder))

    assert path.parent == folder


def test_temporary_upload_is_deleted_after_use():
    with temporary_upload(FakeUpload("meeting.mp3", b"audio-bytes")) as path:
        assert Path(path).read_bytes() == b"audio-bytes"

    assert not Path(path).parent.exists()


def test_temporary_upload_is_deleted_after_an_error():
    with (
        pytest.raises(RuntimeError),
        temporary_upload(FakeUpload("meeting.mp3", b"audio-bytes")) as path,
    ):
        raise RuntimeError("analysis failed")

    assert not Path(path).parent.exists()


def test_two_users_uploading_the_same_name_get_separate_files():
    with (
        temporary_upload(FakeUpload("meeting.mp4", b"user A")) as path_a,
        temporary_upload(FakeUpload("meeting.mp4", b"user B")) as path_b,
    ):
        assert path_a != path_b
        assert Path(path_a).read_bytes() == b"user A"
        assert Path(path_b).read_bytes() == b"user B"
