"""
LectureMind AI — Central Configuration

All settings loaded from .env file with sensible defaults.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # --- API Keys ---
    GROQ_API_KEY: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))

    # --- LLM ---
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2048
    LLM_MAX_RETRIES: int = 3

    # --- Embeddings ---
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = 384
    EMBEDDING_QUERY_PREFIX: str = (
        "Represent this sentence for searching relevant passages: "
    )

    # --- Chunking ---
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # --- Retrieval ---
    RETRIEVAL_TOP_K: int = 20
    MMR_TOP_K: int = 6
    MMR_LAMBDA: float = 0.7

    # --- Whisper ---
    WHISPER_MODEL_SIZE: str = "base"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"

    # --- Conversation Memory ---
    MEMORY_MAX_TOKENS: int = 2000

    # --- Storage Paths ---
    INDEX_STORAGE_PATH: str = field(
        default_factory=lambda: str(_PROJECT_ROOT / "storage" / "indexes")
    )
    TRANSCRIPT_CACHE_PATH: str = field(
        default_factory=lambda: str(_PROJECT_ROOT / "storage" / "transcripts")
    )
    AUDIO_TEMP_PATH: str = field(
        default_factory=lambda: str(_PROJECT_ROOT / "storage" / "audio_temp")
    )

    def __post_init__(self):
        """Create storage directories if they don't exist."""
        for path in [
            self.INDEX_STORAGE_PATH,
            self.TRANSCRIPT_CACHE_PATH,
            self.AUDIO_TEMP_PATH,
        ]:
            Path(path).mkdir(parents=True, exist_ok=True)


# Singleton — import this everywhere
settings = Settings()
