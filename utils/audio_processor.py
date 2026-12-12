import math
import os
import wave

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = 'downloads'
os.makedirs(DOWNLOAD_DIR, exist_ok = True)

# Longest audio accepted, checked before transcription so nobody waits for nothing.
# Change it with MAX_AUDIO_MINUTES (e.g. on a paid Groq plan with higher limits).
DEFAULT_MAX_AUDIO_MINUTES = 25


class AudioTooLongError(ValueError):
    """Raised when the audio is longer than the allowed maximum."""


def max_audio_minutes() -> int:
    """MAX_AUDIO_MINUTES as a positive whole number, or the default if unset or invalid."""
    value = os.getenv("MAX_AUDIO_MINUTES", "").strip()
    if not value:
        return DEFAULT_MAX_AUDIO_MINUTES
    try:
        minutes = int(value)
    except ValueError:
        minutes = 0
    if minutes <= 0:
        print(f"Ignoring invalid MAX_AUDIO_MINUTES={value!r}; using {DEFAULT_MAX_AUDIO_MINUTES}.")
        return DEFAULT_MAX_AUDIO_MINUTES
    return minutes


def minutes_text(minutes: int) -> str:
    """'1 minute' or 'N minutes'."""
    return "1 minute" if minutes == 1 else f"{minutes} minutes"


def wav_duration_seconds(wav_path: str) -> float:
    """Length of a WAV file, read from its header (instant, no decoding)."""
    with wave.open(wav_path, "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def check_audio_length(wav_path: str) -> None:
    """Raise AudioTooLongError if the audio is longer than the maximum."""
    limit = max_audio_minutes()
    minutes = wav_duration_seconds(wav_path) / 60
    if minutes > limit:
        raise AudioTooLongError(
            f"This audio is {minutes_text(math.ceil(minutes))} long. "
            f"The maximum is {minutes_text(limit)}. "
            "Please use a shorter video or trim it first."
        )

def download_youtube_audio(url : str, output_dir: str = DOWNLOAD_DIR) ->str:
    output_path = os.path.join(output_dir, "%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info =ydl.extract_info(url, download=True)
        filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
    return filename

def convert_to_wav(input_path: str, output_dir: str = DOWNLOAD_DIR) ->str:
    """Convert any audio/video file to a 16 kHz mono WAV inside output_dir.

    The input file is only read: the result never goes next to the user's file.
    """
    name = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(output_dir, name + "_converted.wav")
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000) # Set to mono and 16kHz
    audio.export(output_path, format="wav")
    return output_path

def chunk_audio(wav_path : str , chunk_minutes : int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000  # Convert minutes to milliseconds

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path , format = "wav")

        chunks.append(chunk_path)

    return chunks    

def process_input(source: str, work_dir: str = DOWNLOAD_DIR) -> list:
    """Return WAV chunk paths. Every file created (download, WAV, chunks) goes into work_dir."""
    if source.startswith(("http://", "https://")):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = convert_to_wav(download_youtube_audio(source, work_dir), work_dir)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source, work_dir)

    # Before chunking and transcription: the slow and paid steps
    check_audio_length(wav_path)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)        
    print(f"Audio ready - {len(chunks)} chunk(s) created.")
    return chunks