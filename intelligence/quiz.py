"""
LectureMind AI — Quiz Generator

Generates MCQ quizzes from lecture content using Groq LLM.
"""

import json
import logging
import re

from config.prompts import QUIZ_PROMPT
from retrieval.retriever import retrieve, retrieve_all_chunks
from retrieval.context_builder import build_context_simple
from llm.groq_client import groq_client

logger = logging.getLogger(__name__)


def generate_quiz(
    index,
    metadata: list[dict],
    num_questions: int = 5,
    topic: str | None = None,
) -> list[dict]:
    """
    Generate a multiple-choice quiz from lecture content.

    If a topic is provided, retrieves topic-relevant chunks.
    Otherwise, uses a broad sample of all chunks.

    Args:
        index: FAISS index for the video.
        metadata: Chunk metadata list.
        num_questions: Number of MCQ questions to generate.
        topic: Optional topic to focus the quiz on.

    Returns:
        List of quiz question dicts:
        [{"question": str, "options": list[str], "answer": int, "explanation": str}, ...]
    """
    # Get relevant chunks
    if topic:
        chunks = retrieve(topic, index, metadata, mmr_k=10)
    else:
        chunks = retrieve_all_chunks(metadata, max_chunks=20)

    context = build_context_simple(chunks)

    # Build prompt
    messages = [
        {
            "role": "system",
            "content": "You are LectureMind AI, an educational quiz generator. Respond ONLY with valid JSON.",
        },
        {
            "role": "user",
            "content": QUIZ_PROMPT.format(
                num_questions=num_questions,
                context=context,
            ),
        },
    ]

    # Get non-streamed response for JSON parsing
    full_response = "".join(groq_client.generate(messages, stream=True))

    # Parse the JSON response
    quiz = _parse_quiz_json(full_response, num_questions)
    logger.info(f"Generated quiz with {len(quiz)} questions")
    return quiz


def _parse_quiz_json(response: str, expected_count: int) -> list[dict]:
    """
    Parse the LLM response as a JSON quiz array.
    Includes fallback parsing for common LLM output quirks.
    """
    # Try direct JSON parse first
    try:
        quiz = json.loads(response)
        if isinstance(quiz, list):
            return _validate_quiz(quiz)
    except json.JSONDecodeError:
        pass

    # Fallback: extract JSON array from response text
    json_match = re.search(r"\[[\s\S]*\]", response)
    if json_match:
        try:
            quiz = json.loads(json_match.group())
            if isinstance(quiz, list):
                return _validate_quiz(quiz)
        except json.JSONDecodeError:
            pass

    # Last resort: return empty quiz with error
    logger.error(f"Failed to parse quiz JSON. Response: {response[:200]}...")
    return [
        {
            "question": "Quiz generation failed. Please try again.",
            "options": ["A) N/A", "B) N/A", "C) N/A", "D) N/A"],
            "answer": 0,
            "explanation": "The quiz could not be generated. Try with a different topic.",
        }
    ]


def _validate_quiz(quiz: list) -> list[dict]:
    """Validate and normalize quiz question format."""
    validated = []
    for q in quiz:
        if not isinstance(q, dict):
            continue

        validated.append(
            {
                "question": q.get("question", "Unknown question"),
                "options": q.get("options", ["A) ?", "B) ?", "C) ?", "D) ?"]),
                "answer": int(q.get("answer", 0)),
                "explanation": q.get("explanation", "No explanation provided."),
            }
        )

    return validated
