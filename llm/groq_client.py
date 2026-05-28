"""
LectureMind AI — Groq LLM Client

Wrapper around the Groq Python SDK with streaming and retry logic.
"""

import logging
import time
from collections.abc import Generator

from groq import Groq, RateLimitError, APIError

from config.settings import settings

logger = logging.getLogger(__name__)


class GroqClient:
    """Groq API client with streaming and automatic retry on rate limits."""

    def __init__(self):
        if not settings.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY not set. Add it to your .env file. "
                "Get a free key at https://console.groq.com"
            )

        self._client = Groq(api_key=settings.GROQ_API_KEY)
        self._model = settings.GROQ_MODEL

    def generate(
        self,
        messages: list[dict],
        stream: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """
        Generate a response from the Groq LLM.

        Args:
            messages: List of message dicts [{"role": str, "content": str}, ...].
            stream: Whether to stream the response token by token.
            temperature: Sampling temperature (default from settings).
            max_tokens: Max response tokens (default from settings).

        Yields:
            String tokens as they arrive from the LLM.

        Raises:
            APIError: If all retry attempts are exhausted.
        """
        temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_tokens or settings.LLM_MAX_TOKENS

        for attempt in range(settings.LLM_MAX_RETRIES):
            try:
                if stream:
                    yield from self._stream_response(messages, temperature, max_tokens)
                else:
                    yield self._blocking_response(messages, temperature, max_tokens)
                return  # Success — exit retry loop

            except RateLimitError as e:
                wait_time = 2 ** attempt  # 1s, 2s, 4s
                logger.warning(
                    f"Rate limit hit (attempt {attempt + 1}/{settings.LLM_MAX_RETRIES}). "
                    f"Retrying in {wait_time}s..."
                )
                if attempt < settings.LLM_MAX_RETRIES - 1:
                    time.sleep(wait_time)
                else:
                    raise APIError(
                        f"Rate limit exceeded after {settings.LLM_MAX_RETRIES} attempts"
                    ) from e

            except APIError as e:
                logger.error(f"Groq API error: {e}")
                if attempt < settings.LLM_MAX_RETRIES - 1:
                    time.sleep(1)
                else:
                    raise

    def _stream_response(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        """Stream tokens from Groq."""
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content is not None:
                yield content

    def _blocking_response(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Get a complete (non-streamed) response from Groq."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        return response.choices[0].message.content or ""


# Singleton client
groq_client = GroqClient()
