from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from core.extractor import extract_action_items


def test_extract_action_items_returns_llm_answer(monkeypatch):

    fake_llm = FakeListChatModel(
        responses=["1. Complete project documentation - Owner: Ruchi"]
    )

    monkeypatch.setattr(
        "core.extractor.get_llm",
        lambda temperature=0.2: fake_llm
    )

    transcript = "Ruchi will complete the project documentation."

    result = extract_action_items(transcript)

    assert result == "1. Complete project documentation - Owner: Ruchi"


def test_extractor_sends_full_transcript(monkeypatch):

    received = []

    def spy_llm(prompt_value):    
        received.append(prompt_value)
        return AIMessage(content="Action items extracted")

    monkeypatch.setattr(
        "core.extractor.get_llm",
        lambda temperature=0.2: RunnableLambda(spy_llm)
    )

    transcript = "Meeting discussion " * 250
    result = extract_action_items(transcript)

    assert len(received) == 1

    messages = received[0].to_messages()

    assert messages[1].content == transcript
    assert "action items" in messages[0].content.lower()
    assert result == "Action items extracted"