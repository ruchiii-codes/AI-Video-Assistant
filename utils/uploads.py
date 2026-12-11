import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

UPLOAD_DIR = Path("downloads") / "uploads"


def save_upload(uploaded_file, folder: Path = UPLOAD_DIR) -> str:
    """Save a Streamlit UploadedFile to disk and return its path for the pipeline."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    # Keep only the file's own name, so "../../x.mp4" can't write outside the folder
    safe_name = Path(uploaded_file.name).name
    if safe_name in ("", ".", ".."):
        safe_name = "upload"
    path = folder / safe_name
    path.write_bytes(uploaded_file.getbuffer())
    return str(path)


@contextmanager
def temporary_upload(uploaded_file) -> Iterator[str]:
    """Save an upload into its own temporary folder, deleted when the block ends.

    Each upload gets a private folder, so two users uploading "meeting.mp4"
    never overwrite or delete each other's file. Cleanup also runs on errors.
    """
    with tempfile.TemporaryDirectory(
        prefix="upload_", ignore_cleanup_errors=True
    ) as folder:
        yield save_upload(uploaded_file, folder=folder)
