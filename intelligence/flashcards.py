"""
LectureMind AI — Flashcard Generator

Generates Q&A flashcard pairs from lecture content using Groq LLM.
"""

import json
import logging
import re

from config.prompts import FLASHCARD_PROMPT
from retrieval.retriever import retrieve_all_chunks
from retrieval.context_builder import build_context_simple
from llm.groq_client import groq_client

logger = logging.getLogger(__name__)


def generate_flashcards(
    metadata: list[dict],
    num_cards: int = 10,
) -> list[dict]:
    """
    Generate flashcard Q&A pairs from lecture content.

    Args:
        metadata: Chunk metadata list for the video.
        num_cards: Number of flashcards to generate.

    Returns:
        List of flashcard dicts: [{"question": str, "answer": str}, ...]
    """
    # Get representative chunks
    chunks = retrieve_all_chunks(metadata, max_chunks=25)
    context = build_context_simple(chunks)

    # Build prompt
    messages = [
        {
            "role": "system",
            "content": "You are LectureMind AI, an educational flashcard generator. Respond ONLY with valid JSON.",
        },
        {
            "role": "user",
            "content": FLASHCARD_PROMPT.format(
                num_cards=num_cards,
                context=context,
            ),
        },
    ]

    # Get non-streamed response for JSON parsing
    full_response = "".join(groq_client.generate(messages, stream=True))

    # Parse the JSON response
    flashcards = _parse_flashcard_json(full_response)
    logger.info(f"Generated {len(flashcards)} flashcards")
    return flashcards


def _parse_flashcard_json(response: str) -> list[dict]:
    """
    Parse the LLM response as a JSON flashcard array.
    Includes fallback parsing for common LLM output quirks.
    """
    # Try direct JSON parse
    try:
        cards = json.loads(response)
        if isinstance(cards, list):
            return _validate_flashcards(cards)
    except json.JSONDecodeError:
        pass

    # Fallback: extract JSON array from response text
    json_match = re.search(r"\[[\s\S]*\]", response)
    if json_match:
        try:
            cards = json.loads(json_match.group())
            if isinstance(cards, list):
                return _validate_flashcards(cards)
        except json.JSONDecodeError:
            pass

    # Last resort
    logger.error(f"Failed to parse flashcard JSON. Response: {response[:200]}...")
    return [
        {
            "question": "Flashcard generation failed. Please try again.",
            "answer": "The flashcards could not be generated. Try again.",
        }
    ]


def _validate_flashcards(cards: list) -> list[dict]:
    """Validate and normalize flashcard format."""
    validated = []
    for card in cards:
        if not isinstance(card, dict):
            continue

        validated.append(
            {
                "question": card.get("question", "Unknown question"),
                "answer": card.get("answer", "No answer provided."),
            }
        )

    return validated
