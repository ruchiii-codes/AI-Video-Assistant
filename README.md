---
title: AI Video Assistant
emoji: 🎬
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Summarise videos and chat with them using RAG
---

# 🎬 AI Video Assistant

[![CI](https://github.com/ruchiii-codes/AI-Video-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ruchiii-codes/AI-Video-Assistant/actions/workflows/ci.yml)

Turn a YouTube video or an uploaded recording into a title, a summary, action items,
key decisions and open questions, then ask questions about it in a chat that answers
**only** from what was actually said.

## Features

- **Two inputs:** a YouTube URL, or an uploaded audio/video file (mp4, mp3, wav, m4a, webm).
- **Two languages:** English is transcribed locally with Whisper. Hinglish is transcribed
  and translated to English with Sarvam AI.
- **Meeting insights:** title, summary (map-reduce for long videos), action items,
  key decisions and open questions, generated with an LLM on Groq.
- **Chat with your video (RAG):** answers are grounded in the transcript. If the answer
  isn't there, the assistant says so instead of guessing.
- **Private per user:** each browser session gets its own in-memory chat index, and
  temporary audio files are deleted right after transcription.
- **Password protection** for the hosted app.
- **Tested and containerised:** pytest suite with mocked AI services, Docker image,
  and GitHub Actions CI.

## How it works

```text
YouTube URL / upload
      │  yt-dlp + FFmpeg → 16 kHz mono WAV, 10-minute chunks
      ▼
Transcription ── English: Whisper (local) · Hinglish: Sarvam AI (speech → English text)
      │
      ├──► Groq LLM (via LangChain) → title, summary, action items, decisions, questions
      │
      └──► Chunks → MiniLM embeddings → Chroma → top 4 passages → Groq LLM → chat answer
```

## Tech stack

| Area | Tools |
|---|---|
| Audio | yt-dlp, FFmpeg, pydub |
| Speech-to-text | OpenAI Whisper (local, CPU), Sarvam AI |
| LLM | Groq (`openai/gpt-oss-120b`) with LangChain |
| RAG | sentence-transformers `all-MiniLM-L6-v2`, ChromaDB |
| UI | Streamlit |
| Quality | pytest, Ruff, GitHub Actions |
| Deployment | Docker, Hugging Face Spaces |

## Run it locally

**Requirements:** Python 3.11, [FFmpeg](https://ffmpeg.org/download.html) on your PATH,
and a free [Groq API key](https://console.groq.com). A Sarvam AI key is only needed for Hinglish.

```bash
git clone https://github.com/ruchiii-codes/AI-Video-Assistant.git
cd AI-Video-Assistant

python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only, much smaller
pip install -r requirements.txt

cp .env.example .env   # Windows: copy .env.example .env  — then add your keys
```

**Web app:**

```bash
streamlit run app.py
```

Open http://localhost:8501. If `APP_PASSWORD` is empty in `.env`, no password is asked locally.

**Command line:**

```bash
python main.py
```

### With Docker

```bash
docker build -t video-agent .
docker run --rm -p 8501:8501 --env-file .env video-agent
```

The image includes FFmpeg, CPU-only PyTorch and the Whisper `base` and MiniLM models.
API keys are never baked into the image: they are passed at runtime.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | LLM for summaries, extraction and chat |
| `SARVAM_API_KEY` | For Hinglish | Sarvam AI speech-to-text-translate |
| `SARVAM_STT_MODEL` | No | Sarvam model (default `saaras:v2.5`) |
| `WHISPER_MODEL` | No | `tiny`, `base`, `small`, … (Docker image default: `base`) |
| `APP_PASSWORD` | On Hugging Face | Password for the web app. Without it, the hosted app stays locked. |

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

The tests run offline: Whisper, Sarvam, Groq and the embedding model are replaced with
fakes, so no API keys or network are needed. GitHub Actions runs three jobs on every
push and pull request: **lint** (Ruff), **test** (pytest) and **docker** (builds the image,
checks FFmpeg and the bundled models, and confirms the app starts and is healthy).

## Project structure

```text
app.py               Streamlit web app
main.py              Pipeline (run_pipeline) and command-line interface
core/
  transcriber.py     Whisper and Sarvam AI transcription
  summarizer.py      Title and map-reduce summary
  extractor.py       Action items, key decisions, open questions
  vector_store.py    Chunking, embeddings, Chroma (per session or on disk)
  rag_engine.py      Retrieval-augmented chat chain
  llm.py             Shared Groq model settings
utils/
  audio_processor.py Download, conversion to WAV, chunking
  uploads.py         Safe handling of uploaded files
  auth.py            Password check for the web app
tests/               pytest suite
Dockerfile           Container image
```

## Known limitations

- **YouTube on cloud servers:** YouTube often blocks downloads from data-centre IPs, so
  YouTube links may fail on the hosted app. Uploading the file always works.
- **Upload size:** up to 200 MB per file. For long videos, upload just the audio
  (for example `ffmpeg -i video.mp4 -vn -c:a aac audio.m4a`).
- **Chat scope:** each answer uses the 4 most relevant transcript passages, so very broad
  questions about a long video may get partial answers.
- **Speed:** transcription runs on CPU, so long videos take a few minutes.

## Acknowledgements

The core idea follows [this YouTube tutorial](https://www.youtube.com/watch?v=xlYJhtL0qbQ).
This version adds Hinglish support, a tested pipeline with CI, Docker, per-user session
isolation, automatic cleanup, password protection and deployment to Hugging Face Spaces.
