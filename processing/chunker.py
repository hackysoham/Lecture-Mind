"""
LectureMind AI — Text Chunker

Splits clean transcript text into overlapping chunks for embedding and retrieval.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings


def chunk_transcript(text: str, metadata: dict) -> list[dict]:
    """
    Split a cleaned transcript into overlapping chunks.

    Uses RecursiveCharacterTextSplitter with separators optimized for
    natural language (paragraph > newline > sentence > word boundaries).

    Args:
        text: The cleaned transcript string.
        metadata: Dict with at least 'video_id' and 'title'.

    Returns:
        List of chunk dicts:
        [{"text": str, "video_id": str, "title": str, "chunk_index": int}, ...]
    """
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
        length_function=len,
    )

    chunks_text = splitter.split_text(text)

    chunks = []
    for i, chunk_text in enumerate(chunks_text):
        chunks.append(
            {
                "text": chunk_text,
                "video_id": metadata.get("video_id", ""),
                "title": metadata.get("title", ""),
                "chunk_index": i,
            }
        )

    return chunks
