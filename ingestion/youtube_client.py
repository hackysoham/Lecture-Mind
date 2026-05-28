"""
LectureMind AI — YouTube Transcript & Metadata Client

Extracts transcripts, metadata, and playlist info from YouTube.
"""

import logging
from youtube_transcript_api import YouTubeTranscriptApi
import yt_dlp

from utils.helpers import build_video_url

logger = logging.getLogger(__name__)


class TranscriptNotAvailableError(Exception):
    """Raised when no transcript/captions are available for a video."""
    pass


def get_transcript(video_id: str) -> list[dict]:
    """
    Fetch the transcript for a YouTube video using youtube-transcript-api.

    Args:
        video_id: The 11-character YouTube video ID.

    Returns:
        List of segments: [{"text": str, "start": float, "duration": float}, ...]

    Raises:
        TranscriptNotAvailableError: If no transcript is available (triggers Whisper fallback).
    """
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        logger.info(f"Fetched transcript for {video_id}: {len(transcript)} segments")
        return transcript
    except Exception as e:
        logger.warning(f"Transcript not available for {video_id}: {e}")
        raise TranscriptNotAvailableError(
            f"No transcript available for video {video_id}. "
            f"Will attempt Whisper fallback."
        ) from e


def get_video_metadata(video_id: str) -> dict:
    """
    Extract video metadata (title, channel, duration) using yt-dlp.
    Does NOT download the video — only extracts info.

    Args:
        video_id: The YouTube video ID.

    Returns:
        Dict with keys: video_id, title, channel, duration, url
    """
    url = build_video_url(video_id)

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        return {
            "video_id": video_id,
            "title": info.get("title", "Unknown Title"),
            "channel": info.get("channel", info.get("uploader", "Unknown Channel")),
            "duration": info.get("duration", 0),
            "url": url,
        }
    except Exception as e:
        logger.error(f"Failed to extract metadata for {video_id}: {e}")
        # Return minimal metadata so the pipeline doesn't break
        return {
            "video_id": video_id,
            "title": f"Video {video_id}",
            "channel": "Unknown",
            "duration": 0,
            "url": url,
        }


def get_playlist_video_ids(playlist_url: str) -> list[str]:
    """
    Extract all video IDs from a YouTube playlist.

    Args:
        playlist_url: Full YouTube playlist URL.

    Returns:
        List of video ID strings.
    """
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,  # Don't download, just list entries
        "skip_download": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(playlist_url, download=False)

        if "entries" not in info:
            logger.warning(f"No entries found in playlist: {playlist_url}")
            return []

        video_ids = []
        for entry in info["entries"]:
            if entry and entry.get("id"):
                video_ids.append(entry["id"])

        logger.info(f"Found {len(video_ids)} videos in playlist")
        return video_ids

    except Exception as e:
        logger.error(f"Failed to extract playlist: {e}")
        raise ValueError(f"Could not extract playlist from URL: {playlist_url}") from e
