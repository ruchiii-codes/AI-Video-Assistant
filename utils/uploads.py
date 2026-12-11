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
