"""
LectureMind AI — URL Parsing Utilities

Handles extraction of video IDs and playlist IDs from various YouTube URL formats.
"""

import re
from urllib.parse import urlparse, parse_qs


def extract_video_id(url: str) -> str:
    """
    Extract the video ID from a YouTube URL.

    Supported formats:
      - https://www.youtube.com/watch?v=VIDEO_ID
      - https://youtu.be/VIDEO_ID
      - https://www.youtube.com/embed/VIDEO_ID
      - https://www.youtube.com/v/VIDEO_ID
      - https://www.youtube.com/watch?v=VIDEO_ID&list=PLAYLIST_ID

    Returns:
        The 11-character video ID string.

    Raises:
        ValueError: If the URL format is not recognized.
    """
    url = url.strip()

    # Pattern 1: youtu.be/VIDEO_ID
    if "youtu.be/" in url:
        parsed = urlparse(url)
        video_id = parsed.path.lstrip("/").split("/")[0]
        if video_id:
            return video_id

    # Pattern 2: youtube.com/watch?v=VIDEO_ID
    parsed = urlparse(url)
    if "youtube.com" in parsed.hostname or "youtube-nocookie.com" in (parsed.hostname or ""):
        # Check query parameter v=
        qs = parse_qs(parsed.query)
        if "v" in qs:
            return qs["v"][0]

        # Pattern 3: /embed/VIDEO_ID or /v/VIDEO_ID
        path_parts = parsed.path.strip("/").split("/")
        if len(path_parts) >= 2 and path_parts[0] in ("embed", "v"):
            return path_parts[1]

    # Pattern 4: Raw video ID (11 chars, alphanumeric + _ -)
    if re.match(r"^[a-zA-Z0-9_-]{11}$", url):
        return url

    raise ValueError(f"Could not extract video ID from URL: {url}")


def extract_playlist_id(url: str) -> str | None:
    """
    Extract the playlist ID from a YouTube URL.

    Supported formats:
      - https://www.youtube.com/playlist?list=PLAYLIST_ID
      - https://www.youtube.com/watch?v=VIDEO_ID&list=PLAYLIST_ID

    Returns:
        The playlist ID string, or None if not a playlist URL.
    """
    url = url.strip()
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)

    if "list" in qs:
        return qs["list"][0]

    return None


def is_playlist_url(url: str) -> bool:
    """Check if a URL contains a playlist ID."""
    return extract_playlist_id(url) is not None


def build_video_url(video_id: str) -> str:
    """Build a standard YouTube watch URL from a video ID."""
    return f"https://www.youtube.com/watch?v={video_id}"
