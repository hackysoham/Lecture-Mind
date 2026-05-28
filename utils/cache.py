"""
LectureMind AI — File-Based Transcript Cache

Simple JSON cache to avoid re-downloading transcripts for already-seen videos.
"""

import json
from pathlib import Path

from config.settings import settings


def _cache_path(video_id: str) -> Path:
    """Return the cache file path for a given video ID."""
    return Path(settings.TRANSCRIPT_CACHE_PATH) / f"{video_id}.json"


def get_cached_transcript(video_id: str) -> dict | None:
    """
    Check if a transcript is cached for the given video ID.

    Returns:
        A dict with keys 'metadata' and 'segments' if cached, else None.
    """
    path = _cache_path(video_id)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            # Corrupted cache file — delete and return None
            path.unlink(missing_ok=True)
            return None
    return None


def save_transcript(video_id: str, data: dict) -> None:
    """
    Save transcript data to the cache.

    Args:
        video_id: The YouTube video ID.
        data: Dict with 'metadata' and 'segments' keys.
    """
    path = _cache_path(video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def is_cached(video_id: str) -> bool:
    """Check if a transcript exists in the cache."""
    return _cache_path(video_id).exists()


def list_cached_videos() -> list[str]:
    """Return a list of all cached video IDs."""
    cache_dir = Path(settings.TRANSCRIPT_CACHE_PATH)
    if not cache_dir.exists():
        return []
    return [p.stem for p in cache_dir.glob("*.json")]
