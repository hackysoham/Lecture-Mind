"""
LectureMind AI — FAISS Index Manager

Build, save, load, and list FAISS vector indexes with associated metadata.
"""

import logging
import pickle
from pathlib import Path

import faiss
import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)


def build_index(embeddings: np.ndarray, chunks: list[dict]) -> tuple:
    """
    Build a FAISS IndexFlatIP from embeddings.

    Inner Product on L2-normalized vectors = cosine similarity.

    Args:
        embeddings: numpy array of shape (n, 384), must be L2-normalized.
        chunks: List of chunk metadata dicts (same length as embeddings).

    Returns:
        Tuple of (faiss.Index, list[dict]) — the index and its metadata.
    """
    if len(embeddings) != len(chunks):
        raise ValueError(
            f"Embeddings count ({len(embeddings)}) != chunks count ({len(chunks)})"
        )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    logger.info(f"Built FAISS index: {index.ntotal} vectors, dim={dim}")
    return index, chunks


def save_index(index_id: str, index: faiss.Index, metadata: list[dict]) -> None:
    """
    Save a FAISS index and its metadata to disk.

    Files saved:
      - {index_id}.index — FAISS binary index
      - {index_id}.pkl   — pickled metadata list

    Args:
        index_id: Unique identifier (typically video_id or playlist_id).
        index: The FAISS index object.
        metadata: The chunk metadata list.
    """
    storage_dir = Path(settings.INDEX_STORAGE_PATH)
    storage_dir.mkdir(parents=True, exist_ok=True)

    index_path = storage_dir / f"{index_id}.index"
    meta_path = storage_dir / f"{index_id}.pkl"

    faiss.write_index(index, str(index_path))
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)

    logger.info(f"Saved index '{index_id}': {index.ntotal} vectors → {index_path}")


def load_index(index_id: str) -> tuple:
    """
    Load a FAISS index and its metadata from disk.

    Args:
        index_id: The identifier used when saving.

    Returns:
        Tuple of (faiss.Index, list[dict]).

    Raises:
        FileNotFoundError: If the index files don't exist.
    """
    storage_dir = Path(settings.INDEX_STORAGE_PATH)

    index_path = storage_dir / f"{index_id}.index"
    meta_path = storage_dir / f"{index_id}.pkl"

    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Index '{index_id}' not found in {storage_dir}")

    index = faiss.read_index(str(index_path))
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    logger.info(f"Loaded index '{index_id}': {index.ntotal} vectors")
    return index, metadata


def list_indexes() -> list[dict]:
    """
    List all saved indexes with basic info.

    Returns:
        List of dicts: [{"index_id": str, "num_vectors": int}, ...]
    """
    storage_dir = Path(settings.INDEX_STORAGE_PATH)
    if not storage_dir.exists():
        return []

    indexes = []
    for index_file in storage_dir.glob("*.index"):
        index_id = index_file.stem
        meta_path = storage_dir / f"{index_id}.pkl"

        if meta_path.exists():
            try:
                index = faiss.read_index(str(index_file))
                with open(meta_path, "rb") as f:
                    metadata = pickle.load(f)

                # Extract title from first chunk if available
                title = "Unknown"
                if metadata and isinstance(metadata[0], dict):
                    title = metadata[0].get("title", "Unknown")

                indexes.append(
                    {
                        "index_id": index_id,
                        "title": title,
                        "num_vectors": index.ntotal,
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to read index {index_id}: {e}")

    return indexes


def delete_index(index_id: str) -> bool:
    """
    Delete a saved index from disk.

    Args:
        index_id: The identifier of the index to delete.

    Returns:
        True if deleted, False if not found.
    """
    storage_dir = Path(settings.INDEX_STORAGE_PATH)
    index_path = storage_dir / f"{index_id}.index"
    meta_path = storage_dir / f"{index_id}.pkl"

    deleted = False
    for path in [index_path, meta_path]:
        if path.exists():
            path.unlink()
            deleted = True

    if deleted:
        logger.info(f"Deleted index '{index_id}'")
    return deleted
