"""
LectureMind AI — Embedding Generator

Encodes text chunks and queries into dense vectors using BAAI/bge-small-en-v1.5.
"""

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings

logger = logging.getLogger(__name__)

# Load model once at module level — cached after first download (~130MB)
logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
_model = SentenceTransformer(settings.EMBEDDING_MODEL)
logger.info("Embedding model loaded.")


def encode_chunks(chunks: list[dict], batch_size: int = 64) -> np.ndarray:
    """
    Encode a list of text chunks into embeddings.

    Args:
        chunks: List of chunk dicts, each must have a 'text' key.
        batch_size: Number of chunks to encode at once.

    Returns:
        numpy array of shape (n_chunks, 384) with L2-normalized embeddings.
    """
    texts = [chunk["text"] for chunk in chunks]

    embeddings = _model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        normalize_embeddings=True,  # L2 normalize for cosine similarity via IP
    )

    return np.array(embeddings, dtype=np.float32)


def encode_query(query: str) -> np.ndarray:
    """
    Encode a search query into an embedding.

    Prepends the BGE instruction prefix for asymmetric retrieval
    (short query → long passage).

    Args:
        query: The user's search query string.

    Returns:
        numpy array of shape (1, 384), L2-normalized.
    """
    prefixed_query = settings.EMBEDDING_QUERY_PREFIX + query

    embedding = _model.encode(
        [prefixed_query],
        normalize_embeddings=True,
    )

    return np.array(embedding, dtype=np.float32)
