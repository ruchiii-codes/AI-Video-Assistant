from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from core.summarizer import generate_title, split_transcript


def test_short_transcript_is_one_chunk():
    transcript = "Hello team, let's start the meeting."

    chunks = split_transcript(transcript)

    assert len(chunks) == 1
    assert chunks[0] == transcript


def test_long_transcript_is_split_into_chunks():
    transcript = "word " * 2000

    chunks = split_transcript(transcript)

    assert len(chunks) > 1
    assert all(len(chunk) <= 3000 for chunk in chunks) 


def test_generate_title_returns_llm_answer(monkeypatch):
    # Make sure the test doesn't use the real Groq API
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    # Create a fake LLM with a fixed response
    fake_llm = FakeListChatModel(
        responses=["Sprint Planning Meeting"]
    )

    # Replace the real LLM with our fake LLM
    monkeypatch.setattr(
        "core.summarizer.get_llm",
        lambda temperature=0.3: fake_llm
    )

    result = generate_title("We discussed the sprint plan and deadlines.")

    assert result == "Sprint Planning Meeting"    


def test_generate_title_sends_only_first_2000_chars(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    received = []

    def spy_llm(prompt_value):
        received.append(prompt_value)
        return AIMessage(content="Spy Title")

    monkeypatch.setattr(
        "core.summarizer.get_llm",
        lambda temperature=0.3: RunnableLambda(spy_llm)
    )

    generate_title("x" * 5000)

    assert len(received) == 1
    
    messages = received[0].to_messages()

    assert len(messages[1].content) == 2000
    assert "max 8 words" in messages[0].content.lower()    