"""
LectureMind AI — Retriever

Top-K FAISS search with MMR (Maximal Marginal Relevance) re-ranking
for diverse, relevant chunk selection.
"""

import logging

import numpy as np

from config.settings import settings
from processing.embedder import encode_query

logger = logging.getLogger(__name__)


def retrieve(
    query: str,
    index,
    metadata: list[dict],
    top_k: int | None = None,
    mmr_k: int | None = None,
) -> list[dict]:
    """
    Retrieve the most relevant and diverse chunks for a query.

    Pipeline:
      1. Encode query with BGE instruction prefix
      2. FAISS inner product search for top_k candidates
      3. MMR re-ranking to select mmr_k diverse results

    Args:
        query: The user's natural language question.
        index: A FAISS index (IndexFlatIP).
        metadata: The chunk metadata list aligned with the index.
        top_k: Number of initial candidates from FAISS (default from settings).
        mmr_k: Number of final results after MMR (default from settings).

    Returns:
        List of chunk dicts with added 'score' key, ordered by MMR selection.
    """
    top_k = top_k or settings.RETRIEVAL_TOP_K
    mmr_k = mmr_k or settings.MMR_TOP_K

    # Step 1: Encode query
    query_embedding = encode_query(query)

    # Step 2: FAISS search
    scores, ids = index.search(query_embedding, top_k)

    candidates = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue  # FAISS returns -1 for empty slots
        candidates.append(
            {
                **metadata[idx],
                "score": float(score),
                "_embedding_idx": idx,
            }
        )

    if not candidates:
        logger.warning("No candidates found for query")
        return []

    # Step 3: MMR re-ranking
    selected = _mmr_select(
        query_embedding=query_embedding,
        candidates=candidates,
        index=index,
        k=mmr_k,
        lambda_param=settings.MMR_LAMBDA,
    )

    logger.info(
        f"Retrieved {len(selected)} chunks (from {len(candidates)} candidates) "
        f"for query: {query[:80]}..."
    )
    return selected


def _mmr_select(
    query_embedding: np.ndarray,
    candidates: list[dict],
    index,
    k: int,
    lambda_param: float,
) -> list[dict]:
    """
    Maximal Marginal Relevance selection.

    Iteratively selects chunks that balance relevance to the query
    with diversity from already-selected chunks.

    MMR score = λ * relevance(chunk, query) - (1-λ) * max_similarity(chunk, selected)

    Args:
        query_embedding: The encoded query vector, shape (1, dim).
        candidates: List of candidate chunk dicts with 'score' and '_embedding_idx'.
        index: FAISS index (used to reconstruct vectors for similarity computation).
        k: Number of chunks to select.
        lambda_param: Balance factor (0=max diversity, 1=max relevance).

    Returns:
        Selected chunks in order of selection, with '_embedding_idx' key removed.
    """
    if len(candidates) <= k:
        # Not enough candidates to be selective
        return [{k_: v for k_, v in c.items() if k_ != "_embedding_idx"} for c in candidates]

    # Reconstruct embeddings for candidates
    candidate_indices = [c["_embedding_idx"] for c in candidates]
    candidate_embeddings = np.array(
        [index.reconstruct(int(idx)) for idx in candidate_indices],
        dtype=np.float32,
    )

    # Relevance scores (already computed by FAISS)
    relevance_scores = np.array([c["score"] for c in candidates])

    selected_indices = []
    remaining_indices = list(range(len(candidates)))

    # Start with highest relevance
    best_idx = int(np.argmax(relevance_scores))
    selected_indices.append(best_idx)
    remaining_indices.remove(best_idx)

    for _ in range(k - 1):
        if not remaining_indices:
            break

        best_mmr_score = -np.inf
        best_remaining = -1

        for r_idx in remaining_indices:
            # Relevance to query
            relevance = relevance_scores[r_idx]

            # Max similarity to any already-selected chunk
            max_sim = -np.inf
            for s_idx in selected_indices:
                sim = float(
                    np.dot(candidate_embeddings[r_idx], candidate_embeddings[s_idx])
                )
                max_sim = max(max_sim, sim)

            # MMR score
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_remaining = r_idx

        if best_remaining >= 0:
            selected_indices.append(best_remaining)
            remaining_indices.remove(best_remaining)

    # Return selected chunks without internal keys
    return [
        {k_: v for k_, v in candidates[i].items() if k_ != "_embedding_idx"}
        for i in selected_indices
    ]


def retrieve_all_chunks(metadata: list[dict], max_chunks: int = 30) -> list[dict]:
    """
    Retrieve all (or a sample of) chunks from metadata without a query.
    Used for summarization where we need broad coverage.

    Args:
        metadata: Full chunk metadata list.
        max_chunks: Maximum number of chunks to return.

    Returns:
        List of chunk dicts, evenly sampled if over max_chunks.
    """
    if len(metadata) <= max_chunks:
        return metadata

    # Evenly sample across the document to maintain coverage
    step = len(metadata) / max_chunks
    indices = [int(i * step) for i in range(max_chunks)]
    return [metadata[i] for i in indices]
