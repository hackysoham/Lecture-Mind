"""
LectureMind AI — Whisper Fallback Transcription

Downloads audio from YouTube via yt-dlp and transcribes using faster-whisper.
Used as fallback when youtube-transcript-api can't find captions.
"""

import logging
import os
from pathlib import Path

import yt_dlp

from config.settings import settings
from utils.helpers import build_video_url

logger = logging.getLogger(__name__)


def transcribe_video(video_id: str) -> list[dict]:
    """
    Download audio from a YouTube video and transcribe it using faster-whisper.

    This is the fallback path when no captions are available via
    youtube-transcript-api. It's slower (CPU-based) but works for any video.

    Args:
        video_id: The YouTube video ID.

    Returns:
        List of segments matching youtube-transcript-api format:
        [{"text": str, "start": float, "duration": float}, ...]
    """
    audio_path = None

    try:
        # Step 1: Download audio
        logger.info(f"Downloading audio for {video_id}...")
        audio_path = _download_audio(video_id)

        # Step 2: Transcribe with faster-whisper
        logger.info(f"Transcribing {video_id} with Whisper ({settings.WHISPER_MODEL_SIZE})...")
        segments = _transcribe_audio(audio_path)

        logger.info(f"Whisper transcription complete: {len(segments)} segments")
        return segments

    finally:
        # Step 3: Clean up temp audio file
        if audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
                logger.debug(f"Cleaned up temp audio: {audio_path}")
            except OSError as e:
                logger.warning(f"Failed to clean up {audio_path}: {e}")


def _download_audio(video_id: str) -> str:
    """
    Download audio from YouTube using yt-dlp.

    Returns:
        Path to the downloaded audio file.
    """
    url = build_video_url(video_id)
    output_path = str(Path(settings.AUDIO_TEMP_PATH) / f"{video_id}")

    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "outtmpl": output_path + ".%(ext)s",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # yt-dlp outputs as .mp3 after post-processing
    audio_file = output_path + ".mp3"
    if not os.path.exists(audio_file):
        # Fallback: check for other extensions
        for ext in [".webm", ".m4a", ".wav", ".ogg"]:
            candidate = output_path + ext
            if os.path.exists(candidate):
                audio_file = candidate
                break
        else:
            raise FileNotFoundError(
                f"Audio file not found after download for {video_id}"
            )

    return audio_file


def _transcribe_audio(audio_path: str) -> list[dict]:
    """
    Transcribe an audio file using faster-whisper.

    Returns:
        List of segments in youtube-transcript-api format.
    """
    # Import here to avoid loading the model at module import time
    # (it's ~150MB and takes a few seconds)
    from faster_whisper import WhisperModel

    model = WhisperModel(
        settings.WHISPER_MODEL_SIZE,
        device=settings.WHISPER_DEVICE,
        compute_type=settings.WHISPER_COMPUTE_TYPE,
    )

    segments_iter, info = model.transcribe(audio_path, beam_size=5)
    logger.info(
        f"Detected language: {info.language} "
        f"(probability: {info.language_probability:.2f})"
    )

    # Convert faster-whisper segments to youtube-transcript-api format
    segments = []
    for seg in segments_iter:
        segments.append(
            {
                "text": seg.text.strip(),
                "start": seg.start,
                "duration": seg.end - seg.start,
            }
        )

    return segments
