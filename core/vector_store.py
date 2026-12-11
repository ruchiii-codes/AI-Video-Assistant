from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )


def build_vector_store(transcript : str, session_id: str | None = None)->Chroma:
    """Index a transcript for chat.

    session_id=None (CLI): one shared collection, saved to disk in CHROMA_DIR.
    session_id given (web app): a private in-memory collection for that browser
    session only, so users never see each other's videos and nothing is written to disk.
    """
    print("Building vector Store")

    if session_id is None:
        collection_name, persist_directory = COLLECTION_NAME, CHROMA_DIR
    else:
        # In-memory stores share one backend per process: the unique name keeps them apart
        collection_name, persist_directory = f"video_{session_id}", None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata = {'chunk_index' : i})
        for i,chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    # Remove the previous video's chunks (this session's only) so videos never mix
    Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    ).delete_collection()

    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )

    return vector_store


def load_vector_store() ->Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function= embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store


def get_retriever(vector_store : Chroma, k :int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )

