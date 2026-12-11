import uuid

from core.vector_store import build_vector_store, get_retriever, load_vector_store

LONG_TEXT = " ".join(f"Sentence number {i} about the meeting." for i in range(60))
CRICKET = "Cricket commentary with Navjot Sidhu. " * 40
SPRINT = "Sprint planning for the mobile app. " * 40


def new_session_id():
    # In-memory stores live for the whole test run, so each test needs fresh IDs
    return uuid.uuid4().hex


def test_build_vector_store_splits_transcript_into_chunks(fake_rag):
    store = build_vector_store(LONG_TEXT)

    stored = store._collection.get(include=["documents", "metadatas"])
    documents = stored["documents"]

    assert len(documents) > 1
    assert all(len(doc) <= 500 for doc in documents)
    assert sorted(m["chunk_index"] for m in stored["metadatas"]) == list(range(len(documents)))


def test_building_second_video_replaces_the_first(fake_rag):
    build_vector_store("Cricket commentary with Navjot Sidhu. " * 40)
    store = build_vector_store("Sprint planning for the mobile app. " * 40)

    documents = store._collection.get()["documents"]

    # Check both: old video gone AND new video present
    # (a bug that deleted everything would pass the first check alone)
    assert not any("Cricket" in doc for doc in documents)
    assert any("Sprint" in doc for doc in documents)


def test_vector_store_is_saved_and_can_be_loaded(fake_rag):
    store = build_vector_store(LONG_TEXT)
    saved_count = store._collection.count()

    assert fake_rag.exists()
    assert load_vector_store()._collection.count() == saved_count


def test_retriever_returns_k_chunks_and_finds_exact_text(fake_rag):
    store = build_vector_store(LONG_TEXT)
    target = store._collection.get()["documents"][3]

    results = get_retriever(store, k=2).invoke(target)

    assert len(results) == 2
    assert results[0].page_content == target


# Per-session stores (web app)


def test_two_sessions_only_see_their_own_video(fake_rag):
    store_a = build_vector_store(CRICKET, session_id=new_session_id())
    store_b = build_vector_store(SPRINT, session_id=new_session_id())

    # Read A AFTER B was built: building B must not delete or overwrite A
    docs_a = [d.page_content for d in get_retriever(store_a).invoke("meeting")]
    docs_b = [d.page_content for d in get_retriever(store_b).invoke("meeting")]

    assert docs_a and all("Cricket" in doc for doc in docs_a)
    assert docs_b and all("Sprint" in doc for doc in docs_b)


def test_same_session_second_video_replaces_the_first(fake_rag):
    session_id = new_session_id()
    build_vector_store(CRICKET, session_id=session_id)
    store = build_vector_store(SPRINT, session_id=session_id)

    documents = store._collection.get()["documents"]

    assert not any("Cricket" in doc for doc in documents)
    assert any("Sprint" in doc for doc in documents)


def test_session_store_writes_nothing_to_disk(fake_rag):
    build_vector_store(SPRINT, session_id=new_session_id())

    assert not fake_rag.exists()


def test_session_store_does_not_touch_the_cli_store(fake_rag):
    cli_count = build_vector_store(CRICKET)._collection.count()

    build_vector_store(SPRINT, session_id=new_session_id())

    saved = load_vector_store()._collection.get()["documents"]
    assert len(saved) == cli_count
    assert all("Cricket" in doc for doc in saved)
