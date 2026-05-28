"""
LectureMind AI — Video Summarizer

Generates structured summaries of lecture content using retrieved chunks.
"""

import logging
from collections.abc import Generator

from config.prompts import SUMMARIZATION_PROMPT
from retrieval.retriever import retrieve_all_chunks
from retrieval.context_builder import build_context_simple
from llm.groq_client import groq_client

logger = logging.getLogger(__name__)


def summarize(metadata: list[dict], stream: bool = True) -> Generator[str, None, None] | str:
    """
    Generate a summary of the lecture content.

    Retrieves a representative sample of chunks (up to 30) and
    sends them to Groq with the summarization prompt.

    Args:
        metadata: Full chunk metadata list for the video.
        stream: Whether to stream the response.

    Returns:
        Generator yielding tokens if stream=True, or full string if stream=False.
    """
    # Get a representative sample of chunks
    chunks = retrieve_all_chunks(metadata, max_chunks=30)
    logger.info(f"Summarizing {len(chunks)} chunks")

    # Build context
    context = build_context_simple(chunks)

    # Assemble prompt
    messages = [
        {
            "role": "system",
            "content": "You are LectureMind AI, an educational assistant.",
        },
        {
            "role": "user",
            "content": SUMMARIZATION_PROMPT.format(context=context),
        },
    ]

    if stream:
        return groq_client.generate(messages)
    else:
        return "".join(groq_client.generate(messages, stream=True))
