"""Rank dual-encoder and transfer scores with deterministic tie breaking."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


SUPPORTED_SEEDS = (42, 20260717, 20260718)


def rank_descending(
    scores: np.ndarray,
    candidate_hashes: tuple[str, ...],
) -> np.ndarray:
    """Rank finite scores per query, resolving ties by candidate hash."""
    matrix = np.asarray(scores)
    if matrix.ndim != 2:
        raise ValueError("scores must be a two-dimensional matrix")
    if (
        not np.issubdtype(matrix.dtype, np.number)
        or np.issubdtype(matrix.dtype, np.complexfloating)
    ):
        raise ValueError("scores must be real numeric values")
    if not isinstance(candidate_hashes, tuple):
        candidate_hashes = tuple(candidate_hashes)
    if matrix.shape[1] != len(candidate_hashes):
        raise ValueError("candidate hash count must match score columns")
    if any(
        not isinstance(candidate_hash, str) or not candidate_hash
        for candidate_hash in candidate_hashes
    ):
        raise ValueError("candidate hashes must be nonempty strings")
    if len(set(candidate_hashes)) != len(candidate_hashes):
        raise ValueError("candidate hashes must be unique")

    if np.any(~(np.isnan(matrix) | np.isfinite(matrix))):
        raise ValueError("nonmissing scores must be finite")

    ranks = np.full(matrix.shape, np.nan, dtype=np.float64)
    for query_index, row in enumerate(matrix):
        available = np.flatnonzero(~np.isnan(row))
        hash_order = sorted(
            available.tolist(),
            key=candidate_hashes.__getitem__,
        )
        order = sorted(
            hash_order,
            key=lambda candidate_index: row[candidate_index],
            reverse=True,
        )
        ranks[query_index, order] = (
            np.arange(len(order), dtype=np.float64) + 1.0
        )
    return ranks


def _candidate_tuple(candidate_hashes: Sequence[str]) -> tuple[str, ...]:
    values = tuple(candidate_hashes)
    if (
        not values
        or any(not isinstance(value, str) or not value for value in values)
        or len(values) != len(set(values))
    ):
        raise ValueError("candidate hashes must be unique nonempty strings")
    return values


def candidate_hash_tie_scores(candidate_hashes: Sequence[str]) -> np.ndarray:
    """Return scores whose descending order is ascending candidate hash."""

    values = _candidate_tuple(candidate_hashes)
    order = sorted(range(len(values)), key=lambda index: values[index])
    scores = np.empty(len(values), dtype=np.float64)
    scores[np.asarray(order, dtype=np.int64)] = np.arange(
        len(values), 0, -1, dtype=np.float64
    )
    return scores
