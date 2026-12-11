import uuid

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from core.rag_engine import (
    RAG_SYSTEM_PROMPT,
    build_rag_chain,
    format_docs,
    load_rag_chain,
)


def get_context(prompt_value):
    """Extract retrieved transcript context from the system message."""
    system_text = prompt_value.to_messages()[0].content
    return system_text.split("Context from meeting transcript:\n", 1)[1]


# Part 1: format_docs tests


def test_format_docs_joins_documents_with_blank_lines():
    docs = [
        Document(page_content="First chunk"),
        Document(page_content="Second chunk"),
        Document(page_content="Third chunk"),
    ]

    result = format_docs(docs)

    assert result == "First chunk\n\nSecond chunk\n\nThird chunk"


def test_format_docs_returns_empty_string_for_empty_list():
    assert format_docs([]) == ""


# Part 2: spy LLM fixture


@pytest.fixture
def spy_llm(monkeypatch):
    received = []

    def spy(prompt_value):
        received.append(prompt_value)
        return AIMessage(content="This is a test answer.")

    monkeypatch.setattr(
        "core.rag_engine.get_llm",
        lambda temperature=0.3: RunnableLambda(spy),
    )

    return received


# Part 3: build_rag_chain tests


def test_build_rag_chain_returns_llm_answer(fake_rag, spy_llm):
    transcript = "The project meeting starts at 10 AM."

    chain = build_rag_chain(transcript)
    result = chain.invoke("When does the meeting start?")

    assert len(spy_llm) == 1
    assert result == "This is a test answer."


def test_question_reaches_llm_unchanged(fake_rag, spy_llm):
    transcript = "The product launch is planned for January."

    chain = build_rag_chain(transcript)
    question = "When is the launch?"
    chain.invoke(question)

    assert len(spy_llm) == 1
    messages = spy_llm[0].to_messages()

    assert messages[1].content == question


def test_context_contains_the_transcript(fake_rag, spy_llm):
    transcript = "The beta launch is on 15th January."

    chain = build_rag_chain(transcript)
    chain.invoke("When is the beta launch?")

    assert len(spy_llm) == 1
    context = get_context(spy_llm[0])

    assert context == transcript


@pytest.mark.parametrize("use_load", [False, True])
def test_context_is_limited_to_4_chunks(fake_rag, spy_llm, use_load):
    transcript = " ".join(
        f"Sentence number {i} discusses the project progress."
        for i in range(60)
    )

    build_chain = build_rag_chain(transcript)

    if use_load:
        chain = load_rag_chain()
    else:
        chain = build_chain

    chain.invoke("Tell me about the project progress.")

    assert len(spy_llm) == 1
    context = get_context(spy_llm[0])
    chunks = context.split("\n\n")

    assert len(chunks) == 4
    

def test_rag_system_prompt_is_used(fake_rag, spy_llm):
    transcript = "The team discussed the product roadmap."

    chain = build_rag_chain(transcript)
    chain.invoke("What did the team discuss?")

    assert len(spy_llm) == 1
    system_text = spy_llm[0].to_messages()[0].content
    fixed_prompt = RAG_SYSTEM_PROMPT.split("{context}")[0]

    assert fixed_prompt in system_text


def test_rag_system_prompt_contains_anti_hallucination_rules(
    fake_rag, spy_llm
):
    transcript = "The team discussed the product roadmap."

    chain = build_rag_chain(transcript)
    chain.invoke("What did the team discuss?")

    assert len(spy_llm) == 1
    system_text = spy_llm[0].to_messages()[0].content

    assert "ONLY" in system_text
    assert "could not find this information" in system_text    


def test_each_session_chain_answers_from_its_own_video(fake_rag, spy_llm):
    video_a = "The beta launch is on 15th January."
    video_b = "The budget meeting is on Friday."

    # Build both first (two users at the same time), then ask both
    chain_a = build_rag_chain(video_a, session_id=uuid.uuid4().hex)
    chain_b = build_rag_chain(video_b, session_id=uuid.uuid4().hex)
    chain_a.invoke("What is planned?")
    chain_b.invoke("What is planned?")

    assert get_context(spy_llm[0]) == video_a
    assert get_context(spy_llm[1]) == video_b


# Part 4: load_rag_chain tests


def test_load_rag_chain_answers_from_saved_store(fake_rag, spy_llm):
    transcript = "The quarterly review meeting is scheduled for Monday."

    build_rag_chain(transcript)

    chain = load_rag_chain()
    chain.invoke("When is the quarterly review?")

    assert len(spy_llm) == 1
    context = get_context(spy_llm[-1])

    assert context == transcript


def test_load_rag_chain_after_second_video_sees_only_second(
    fake_rag, spy_llm
):
    video_a = "The first video discusses Python programming."
    video_b = "The second video discusses machine learning."

    build_rag_chain(video_a)
    build_rag_chain(video_b)

    chain = load_rag_chain()
    chain.invoke("What topic does the video discuss?")

    assert len(spy_llm) == 1
    context = get_context(spy_llm[-1])

    assert video_b in context
    assert video_a not in context
