# syntax=docker/dockerfile:1
# AI Video Assistant - Streamlit app in a container
# Build:  docker build -t video-agent .
# Run:    docker run --rm -p 8501:8501 --env-file .env video-agent

FROM python:3.11-slim

# Print logs immediately, don't write .pyc files, keep pip quiet.
# Slow networks: wait up to 60 s per read and retry failed connections 10 times.
# (No PIP_NO_CACHE_DIR: pip's cache lives in a BuildKit mount, never in the image.)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DEFAULT_TIMEOUT=60 \
    PIP_RETRIES=10

# FFmpeg is needed by yt-dlp, pydub and Whisper
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Non-root user with uid 1000 (what Hugging Face Spaces expects)
RUN useradd --create-home --uid 1000 appuser \
    && mkdir /app \
    && chown appuser:appuser /app
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
# Each install is its own layer, so a failure later doesn't re-download torch.
# Downloads are protected three ways (hash checking stays on throughout):
#   1. pip >= 25.2 resumes a broken download instead of keeping a partial file
#   2. the BuildKit cache mount keeps finished wheels across retries and rebuilds
#   3. the loop retries a whole install up to 3 times as a last resort

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade "pip>=25.2"

# CPU-only torch: the default PyPI torch includes CUDA (several GB larger)
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3; do \
        pip install torch --index-url https://download.pytorch.org/whl/cpu && break; \
        [ "$i" = 3 ] && exit 1; \
        echo "pip install failed, retrying ($i/3)..."; sleep 10; \
    done

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    for i in 1 2 3; do \
        pip install -r requirements.txt && break; \
        [ "$i" = 3 ] && exit 1; \
        echo "pip install failed, retrying ($i/3)..."; sleep 10; \
    done

USER appuser

# Download the models now, so the first analysis doesn't wait for them
ARG WHISPER_MODEL=base
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python -c "import os, whisper; whisper.load_model(os.environ['WHISPER_MODEL'])" \
    && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# App code last (changes most often). downloads/ and chroma_db/ are created at runtime.
COPY --chown=appuser:appuser . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

# API keys are NOT in the image: pass them at runtime (--env-file .env)
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
