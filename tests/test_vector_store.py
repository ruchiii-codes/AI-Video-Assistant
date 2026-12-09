from core.vector_store import build_vector_store, get_retriever, load_vector_store

LONG_TEXT = " ".join(f"Sentence number {i} about the meeting." for i in range(60))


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
