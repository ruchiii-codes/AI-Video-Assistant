import tempfile
from collections.abc import Callable

from dotenv import load_dotenv

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import ask_question, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import process_input

load_dotenv()

SUPPORTED_LANGUAGES = ("english", "hinglish")


class EmptyTranscriptError(ValueError):
    """Raised when transcription produced no text (silent video or failed transcription)."""


def run_pipeline(
    source: str,
    language: str = "english",
    on_step: Callable[[str], None] | None = None,
    session_id: str | None = None,
) -> dict:
    """Analyse a video. session_id gives the web app a private chat index per browser session."""
    def step(message: str) -> None:
        if on_step is not None:
            on_step(message)

    print("starting AI Video Assistant")

    # A private temporary folder for this run's audio files (download, WAV, chunks).
    # It is deleted when the block ends, also on errors; the source file is only read.
    with tempfile.TemporaryDirectory(
        prefix="video_agent_", ignore_cleanup_errors=True
    ) as work_dir:
        step("Preparing audio")
        chunks = process_input(source, work_dir=work_dir)

        step("Transcribing audio")
        transcript = transcribe_all(chunks, language = language)

    # Stop before any Groq call or Chroma build if there is nothing to analyse
    if not transcript.strip():
        raise EmptyTranscriptError(
            "No speech detected in the audio. Please try another video or audio file."
        )

    print(f"raw transcription (first 300 characters) {transcript[:300]}")

    step("Generating title")
    title = generate_title(transcript)
    step("Summarizing")
    summary = summarize(transcript)
    step("Extracting action items, decisions and questions")
    action_item = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    step("Building chat index")
    rag_chain = build_rag_chain(transcript, session_id=session_id)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }

def cli():
    # CLI entry point
    while True:
        source = input("Enter YouTube URL or local file path: ").strip()
        if source:
            break
        print("❌ Please enter a YouTube URL or a local file path.")
    while True:
        language = input("Language (english/hinglish) [english]: ").strip().lower() or "english"
        if language in SUPPORTED_LANGUAGES:
            break
        print(f"❌ Unsupported language '{language}'. Please type one of: {', '.join(SUPPORTED_LANGUAGES)}.")
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")


if __name__ == "__main__":
    try:
        cli()
    except EmptyTranscriptError as e:
        print(f"\n❌ {e}")
        raise SystemExit(1)
    except (KeyboardInterrupt, EOFError):
        # Ctrl+C, or Ctrl+Z then Enter on Windows (Ctrl+D on Mac/Linux)
        print("\n👋 Goodbye!")