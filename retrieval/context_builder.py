"""
LectureMind AI — Context Builder

Assembles retrieved chunks into a formatted context string for LLM prompts.
"""


def build_context(chunks: list[dict]) -> str:
    """
    Build a formatted context string from retrieved chunks.

    Each chunk is prefixed with a source label for citation:
      [Source 1 — Video Title]
      chunk text here...

    Args:
        chunks: List of chunk dicts with 'text' and 'title' keys.

    Returns:
        A single formatted context string ready for prompt injection.
    """
    if not chunks:
        return "No relevant content found."

    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        title = chunk.get("title", "Unknown")
        text = chunk.get("text", "").strip()
        score = chunk.get("score")

        header = f"[Source {i} — {title}]"
        if score is not None:
            header += f" (relevance: {score:.3f})"

        context_parts.append(f"{header}\n{text}")

    return "\n\n".join(context_parts)


def build_context_simple(chunks: list[dict]) -> str:
    """
    Build a simpler context string without source labels.
    Used for summarization and educational tool prompts where
    source citations aren't needed.

    Args:
        chunks: List of chunk dicts with 'text' key.

    Returns:
        A single concatenated text string.
    """
    if not chunks:
        return "No content available."

    texts = [chunk.get("text", "").strip() for chunk in chunks if chunk.get("text")]
    return "\n\n".join(texts)
