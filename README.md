# 🎬 AI Video Assistant

[![CI](https://github.com/ruchiii-codes/AI-Video-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ruchiii-codes/AI-Video-Assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Turn a YouTube video or an uploaded recording into a title, a summary, action items,
key decisions and open questions, then chat with it. The chat answers **only** from
what was actually said.

## Screenshots

**Analysis results:** title and summary generated from an uploaded video.

![Analysis results](docs/images/analysis-results.png)

**Chat:** answers come only from the video's transcript.

![Chat response](docs/images/chat-response.png)

## Features

- **Two inputs:** a YouTube URL, or an uploaded audio/video file (mp4, mp3, wav, m4a, webm).
- **Two languages:** English is transcribed locally with Whisper. Hinglish is transcribed
  and translated to English with Sarvam AI.
- **Video insights:** title, summary (map-reduce), action items, key decisions and
  open questions, generated with an LLM on Groq.
- **Chat with your video (RAG):** answers are grounded in the transcript. If the answer
  isn't there, the assistant says so instead of guessing.
- **Isolated per browser session:** each session gets its own in-memory chat index, and
  temporary audio files are deleted after transcription.
- **Clear errors:** missing API keys are caught before any slow work, and service errors
  show short messages instead of tracebacks.
- **Length limit:** audio longer than 25 minutes (configurable) is rejected before
  transcription.
- **Optional password** for the web app.
- **Tested and published automatically:** offline pytest suite with mocked AI services,
  Ruff, and a GitHub Actions CI/CD pipeline that publishes the tested Docker image.

## How it works

```text
YouTube URL / upload
      │  yt-dlp + FFmpeg → 16 kHz mono WAV → length check → 10-minute chunks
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
| Packaging | Docker, GitHub Container Registry |

## Run it locally

**Requirements:** Python 3.11, [FFmpeg](https://ffmpeg.org/download.html) on your PATH,
and a free [Groq API key](https://console.groq.com). A [Sarvam AI](https://www.sarvam.ai)
key is only needed for Hinglish. For YouTube links, yt-dlp recommends a JavaScript runtime
such as [Deno](https://deno.com); without one, downloads currently still work but show a warning.

```bash
git clone https://github.com/ruchiii-codes/AI-Video-Assistant.git
cd AI-Video-Assistant

python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only, much smaller
pip install -r requirements.txt

cp .env.example .env   # Windows: copy .env.example .env  — then add your keys
```

Dependencies are pinned to tested versions. If YouTube downloads stop working, update
yt-dlp with `pip install -U yt-dlp`.

**Web app:**

```bash
streamlit run app.py
```

Open http://localhost:8501. If `APP_PASSWORD` is set in `.env`, the app asks for it first.

**Command line:**

```bash
python main.py
```

### With Docker

A prebuilt image is published to GitHub Container Registry on every push to `main`
(about 1.4 GB, linux/amd64):

```bash
docker pull ghcr.io/ruchiii-codes/ai-video-assistant:latest
docker run --rm -p 8501:8501 --env-file .env ghcr.io/ruchiii-codes/ai-video-assistant:latest
```

Create the `.env` file with your keys first (see [.env.example](.env.example)), then open
http://localhost:8501. To use a specific build, replace `latest` with a commit tag such as
`sha-7c5ec8e`.

Or build the image yourself:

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
| `WHISPER_MODEL` | No | `tiny`, `base`, `small`, … (default `small`; `.env.example` and Docker use `base`) |
| `MAX_AUDIO_MINUTES` | No | Longest audio accepted, in minutes (default `25`) |
| `APP_PASSWORD` | No | If set, the web app asks for this password first |
| `DEBUG` | No | `1` shows technical error details in the command-line app |

## Design decisions

- **Grounded chat:** the RAG prompt only allows answers from the retrieved transcript
  passages and says *"I could not find this information"* otherwise, instead of guessing.
- **Session isolation:** each browser session gets its own uniquely named in-memory Chroma
  collection, so users never see each other's videos. The chat index is never saved to disk;
  uploads and intermediate audio go to temporary folders that are deleted afterwards,
  also when an error occurs. (The command-line app saves its index to `chroma_db/`.)
- **Fail fast, fail clearly:** API keys and audio length are checked before the slow steps.
  Known service errors become short messages; raw server details never reach the user.
- **One pipeline:** the web app and the command line both call the same `run_pipeline()`.
- **Testable without API keys:** Whisper, Sarvam, Groq and the embedding model are replaced
  with fakes, so the tests run offline in seconds.
- **CPU-only PyTorch:** a much smaller install and Docker image than the default CUDA build.

## Tests and CI/CD

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

The tests run offline: Whisper, Sarvam, Groq and the embedding model are replaced with
fakes, so no API keys or network are needed. GitHub Actions runs three jobs on every
push and pull request to `main`: **lint** (Ruff), **test** (pytest) and **docker**
(builds the image, checks FFmpeg and the bundled models, and confirms the app starts
and is healthy). On pushes to `main`, the image that passed these checks is published to
GitHub Container Registry as `latest` and `sha-<commit>`. Pull requests are tested but
never published.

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
  audio_processor.py Download, conversion to WAV, length check, chunking
  uploads.py         Safe handling of uploaded files
  auth.py            Password check for the web app
tests/               pytest suite
Dockerfile           Container image
LICENSE              MIT license
```

## Known limitations

- **Length:** 25 minutes by default. Each extraction step sends the whole transcript to
  Groq in one request, so on free-tier accounts much longer videos may exceed per-request
  limits.
- **Speed:** transcription runs on the CPU. With Whisper `base`, a 10-minute talk took about
  1 minute in testing. Groq rate limits add waiting time for longer videos.
- **Hinglish:** the length limit was measured on English speech; Hinglish has not been
  measured yet.
- **YouTube:** downloads depend on yt-dlp keeping up with YouTube changes, and some
  networks are blocked by YouTube. Uploading the file always works.
- **Upload size:** up to 200 MB per file. For long videos, upload just the audio
  (for example `ffmpeg -i video.mp4 -vn -c:a aac audio.m4a`).
- **Chat scope:** each answer uses the 4 most relevant transcript passages, so very broad
  questions about a long video may get partial answers.
- **Memory:** chat indexes from closed browser tabs stay in memory until the app restarts.

## License

MIT. See [LICENSE](LICENSE).
