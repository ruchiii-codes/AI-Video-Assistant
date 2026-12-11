import uuid

import streamlit as st
from yt_dlp.utils import DownloadError

from core.rag_engine import ask_question
from main import SUPPORTED_LANGUAGES, EmptyTranscriptError, run_pipeline
from utils.uploads import temporary_upload

# Input modes: written once here, used everywhere below
URL_MODE = "YouTube URL"
UPLOAD_MODE = "Upload a file"

# Page configuration
st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
)

# Initialize session state (survives every rerun)
st.session_state.setdefault("result", None)
st.session_state.setdefault("chat_history", [])
# Random ID per browser session: gives this user a private chat index
st.session_state.setdefault("session_id", uuid.uuid4().hex)

# Sidebar
with st.sidebar:
    st.header("Input")

    input_mode = st.radio(
        "Choose input source",
        [URL_MODE, UPLOAD_MODE],
        horizontal=True,
    )

    # Input based on selected mode
    if input_mode == URL_MODE:
        url = st.text_input(
            "YouTube URL",
            placeholder="Enter a YouTube URL",
        )
        uploaded_file = None

    else:
        uploaded_file = st.file_uploader(
            "Upload audio or video",
            type=["mp4", "mp3", "wav", "m4a", "webm"],
        )
        url = ""

    # Language selection
    language = st.selectbox(
        "Select language",
        options=SUPPORTED_LANGUAGES,
        format_func=str.title,
    )

    # Analyse button
    analyse = st.button("Analyse", type="primary")


def analyse_video(source: str, language: str) -> None:
    """Run the pipeline with live progress and store the result in session state."""
    # A new video makes the previous result and chat meaningless
    st.session_state.result = None
    st.session_state.chat_history = []

    with st.status("Analysing…", expanded=True) as status:

        def show_step(message: str) -> None:
            status.update(label=f"{message}…")
            st.write(f"⏳ {message}")

        try:
            result = run_pipeline(
                source,
                language,
                on_step=show_step,
                session_id=st.session_state.session_id,
            )
        except EmptyTranscriptError as e:
            status.update(label="No speech found", state="error")
            st.warning(str(e))
            return
        except DownloadError:
            status.update(label="Download failed", state="error")
            st.error(
                "Couldn't download this YouTube video. "
                "Check the URL, or upload the file instead."
            )
            return

        status.update(label="Analysis complete", state="complete", expanded=False)

    st.session_state.result = result


# Main page
st.title("🎬 AI Video Assistant")

if analyse:
    if input_mode == URL_MODE and not url.strip():
        st.error("Please enter a YouTube URL.")

    elif input_mode == UPLOAD_MODE and uploaded_file is None:
        st.error("Please upload an audio or video file.")

    elif input_mode == URL_MODE:
        analyse_video(url.strip(), language)

    else:
        # The saved copy of the upload is deleted after analysis, also on errors
        with temporary_upload(uploaded_file) as source:
            analyse_video(source, language)

result = st.session_state.result

if result is None:
    if not analyse:
        st.info(
            "Choose a YouTube URL or upload a file in the sidebar, "
            "then click Analyse."
        )
else:
    # Results
    st.header(result["title"])
    st.subheader("📋 Summary")
    st.markdown(result["summary"])

    columns = st.columns(3)
    sections = [
        ("✅ Action items", result["action_items"]),
        ("🔑 Key decisions", result["key_decisions"]),
        ("❓ Open questions", result["open_questions"]),
    ]
    for column, (heading, text) in zip(columns, sections):
        with column.container(border=True):
            st.subheader(heading)
            st.markdown(text)

    with st.expander("📝 Full transcript"):
        st.code(result["transcript"], language=None, wrap_lines=True)

    # Chat
    st.divider()
    st.subheader("💬 Chat with your video")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about this video")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer = ask_question(result["rag_chain"], question)
            st.markdown(answer)
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    if st.session_state.chat_history and st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.rerun()
