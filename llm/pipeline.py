"""
LectureMind AI — RAG Pipeline

Orchestrates the full Q&A flow: retrieve → build context → prompt → LLM → stream.
"""

import logging
from collections.abc import Generator

from config.prompts import QA_SYSTEM_PROMPT
from retrieval.retriever import retrieve
from retrieval.context_builder import build_context
from llm.groq_client import groq_client
from llm.memory import ConversationMemory

logger = logging.getLogger(__name__)


def ask(
    query: str,
    index,
    metadata: list[dict],
    memory: ConversationMemory,
) -> tuple[Generator[str, None, None], list[dict]]:
    """
    Full RAG Q&A pipeline.

    Steps:
      1. Retrieve relevant chunks via FAISS + MMR
      2. Build context string with source labels
      3. Load conversation history
      4. Assemble messages: [system, ...history, user_query]
      5. Stream response from Groq
      6. (Caller must save response to memory after streaming completes)

    Args:
        query: The user's natural language question.
        index: FAISS index for the active video/playlist.
        metadata: Chunk metadata list for the active index.
        memory: ConversationMemory instance for the current session.

    Returns:
        Tuple of:
          - Generator[str] yielding response tokens
          - list[dict] of retrieved source chunks (for citation display)
    """
    # Step 1: Retrieve
    chunks = retrieve(query, index, metadata)
    logger.info(f"Retrieved {len(chunks)} chunks for: {query[:60]}...")

    # Step 2: Build context
    context_str = build_context(chunks)

    # Step 3: Assemble messages
    system_message = {
        "role": "system",
        "content": QA_SYSTEM_PROMPT.format(context=context_str),
    }

    messages = [system_message]
    messages.extend(memory.get_history())
    messages.append({"role": "user", "content": query})

    # Step 4: Stream from Groq
    response_generator = groq_client.generate(messages)

    return response_generator, chunks


def ask_blocking(
    query: str,
    index,
    metadata: list[dict],
    memory: ConversationMemory,
) -> tuple[str, list[dict]]:
    """
    Non-streaming version of ask(). Used for testing and educational tools.

    Returns:
        Tuple of (full_response_text, source_chunks).
    """
    response_gen, chunks = ask(query, index, metadata, memory)

    # Collect all tokens
    full_response = "".join(response_gen)

    # Save to memory
    memory.add_turn("user", query)
    memory.add_turn("assistant", full_response)

    return full_response, chunks
