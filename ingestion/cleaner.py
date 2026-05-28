"""
LectureMind AI — Transcript Cleaner

Cleans raw transcript segments into a single, readable text string.
"""

import re
import unicodedata


# Common filler words to remove
_FILLER_WORDS = {
    "um", "uh", "uhh", "umm", "hmm", "hm",
    "er", "err", "ah", "ahh", "eh",
}

# Filler patterns that appear as standalone words
_FILLER_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _FILLER_WORDS) + r")\b",
    re.IGNORECASE,
)


def clean_transcript(raw_segments: list[dict]) -> str:
    """
    Clean and merge raw transcript segments into a single readable string.

    Processing steps:
      1. Merge short fragments (< 2 seconds) into longer sentences
      2. Remove filler words
      3. Normalize unicode and whitespace
      4. Fix common punctuation issues

    Args:
        raw_segments: List of dicts with keys 'text', 'start', 'duration'.

    Returns:
        A single cleaned transcript string.
    """
    if not raw_segments:
        return ""

    # Step 1: Merge short fragments into longer blocks
    merged_texts = _merge_short_fragments(raw_segments)

    # Step 2: Join into single string
    full_text = " ".join(merged_texts)

    # Step 3: Clean the text
    full_text = _remove_fillers(full_text)
    full_text = _normalize_text(full_text)
    full_text = _fix_punctuation(full_text)

    return full_text.strip()


def _merge_short_fragments(segments: list[dict]) -> list[str]:
    """
    Merge transcript segments shorter than 2 seconds with adjacent segments.
    This produces more natural sentence boundaries.
    """
    merged = []
    buffer = ""

    for seg in segments:
        text = seg.get("text", "").strip()
        duration = seg.get("duration", 0)

        if not text:
            continue

        buffer += " " + text if buffer else text

        # Flush buffer when we hit a segment >= 2 seconds
        # or when buffer is getting long
        if duration >= 2.0 or len(buffer) > 200:
            merged.append(buffer.strip())
            buffer = ""

    # Don't forget remaining buffer
    if buffer.strip():
        merged.append(buffer.strip())

    return merged


def _remove_fillers(text: str) -> str:
    """Remove filler words (um, uh, etc.) from text."""
    return _FILLER_PATTERN.sub("", text)


def _normalize_text(text: str) -> str:
    """Normalize unicode characters and whitespace."""
    # Normalize unicode (NFC form)
    text = unicodedata.normalize("NFC", text)

    # Replace various dash/hyphen characters with standard hyphen
    text = re.sub(r"[\u2013\u2014\u2015]", "-", text)

    # Replace smart quotes with standard quotes
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)

    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing whitespace per line
    text = "\n".join(line.strip() for line in text.split("\n"))

    return text


def _fix_punctuation(text: str) -> str:
    """Fix common punctuation issues from auto-generated transcripts."""
    # Remove spaces before punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    # Ensure space after punctuation (but not before another punctuation)
    text = re.sub(r"([.,!?;:])([^\s.,!?;:\d])", r"\1 \2", text)

    # Capitalize first letter after sentence-ending punctuation
    def _capitalize_after(match):
        return match.group(1) + " " + match.group(2).upper()

    text = re.sub(r"([.!?])\s+([a-z])", _capitalize_after, text)

    # Remove double/triple punctuation
    text = re.sub(r"([.!?]){2,}", r"\1", text)

    return text
