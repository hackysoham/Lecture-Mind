"""
LectureMind AI — Conversation Memory

Simple conversation history manager with token-budget pruning.
"""

from config.settings import settings


class ConversationMemory:
    """
    Manages conversation history as a list of message dicts.

    Automatically prunes oldest turns when the total estimated token count
    exceeds the configured budget.
    """

    def __init__(self, max_tokens: int | None = None):
        self._history: list[dict] = []
        self._max_tokens = max_tokens or settings.MEMORY_MAX_TOKENS

    def add_turn(self, role: str, content: str) -> None:
        """
        Add a message turn to the conversation history.

        Args:
            role: 'user' or 'assistant'.
            content: The message content.
        """
        self._history.append({"role": role, "content": content})
        self._prune()

    def get_history(self) -> list[dict]:
        """Return the current conversation history."""
        return list(self._history)

    def clear(self) -> None:
        """Reset the conversation history."""
        self._history.clear()

    def _prune(self) -> None:
        """
        Remove oldest turns if total token estimate exceeds budget.

        Uses a rough estimate of 1 token ≈ 4 characters (conservative for English).
        Always preserves the most recent exchange.
        """
        while self._estimate_tokens() > self._max_tokens and len(self._history) > 2:
            # Remove the oldest pair (user + assistant)
            self._history.pop(0)
            if self._history and self._history[0]["role"] == "assistant":
                self._history.pop(0)

    def _estimate_tokens(self) -> int:
        """Rough token count estimate: 1 token ≈ 4 characters."""
        return sum(len(msg["content"]) // 4 for msg in self._history)

    @property
    def is_empty(self) -> bool:
        """Check if conversation history is empty."""
        return len(self._history) == 0

    def __len__(self) -> int:
        return len(self._history)
