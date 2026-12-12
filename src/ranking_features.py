"""Compute rank statistics and sample candidates for the gated correction."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256

import numpy as np
import torch

from src.unified_dstar_ensemble import rank_descending


_ROBUST_Z_NUMERATOR = 0.6744897501960817


def _real_array(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.complexfloating
    ):
        raise ValueError(f"{name} must contain real numeric values")
    return np.asarray(array, dtype=np.float64)


def _candidate_hashes(value: Sequence[str], candidate_count: int) -> tuple[str, ...]:
    hashes = tuple(value)
    if len(hashes) != candidate_count:
        raise ValueError("candidate hash count must match score columns")
    if any(not isinstance(candidate_hash, str) or not candidate_hash for candidate_hash in hashes):
        raise ValueError("candidate hashes must be nonempty strings")
    if len(set(hashes)) != len(hashes):
        raise ValueError("candidate hashes must be unique")
    return hashes


def _rank_percentiles(
    scores: np.ndarray, candidate_hashes: tuple[str, ...]
) -> np.ndarray:
    ranks = rank_descending(scores, candidate_hashes)
    result = np.zeros(scores.shape, dtype=np.float64)
    for query_index, row_ranks in enumerate(ranks):
        available = ~np.isnan(row_ranks)
        count = int(np.count_nonzero(available))
        if count:
            result[query_index, available] = 1.0 - (
                row_ranks[available] - 1.0
            ) / max(count - 1, 1)
    return result


def _robust_z(scores: np.ndarray) -> np.ndarray:
    result = np.zeros(scores.shape, dtype=np.float64)
    for query_index, row in enumerate(scores):
        available = ~np.isnan(row)
        values = row[available]
        if not values.size:
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad > 0.0:
            result[query_index, available] = (
                _ROBUST_Z_NUMERATOR * (values - median) / mad
            )
        else:
            standard_deviation = float(np.std(values, ddof=0))
            if standard_deviation > 0.0:
                result[query_index, available] = (
                    values - median
                ) / standard_deviation
    return result


def _top_margin(scores: np.ndarray) -> np.ndarray:
    margins = np.zeros(scores.shape[0], dtype=np.float64)
    for query_index, row in enumerate(scores):
        values = row[~np.isnan(row)]
        if values.size >= 2:
            top_two = np.partition(values, values.size - 2)[-2:]
            margins[query_index] = float(top_two[1] - top_two[0])
    return margins


def _top10_overlap(
    transfer: np.ndarray,
    dstar: np.ndarray,
    candidate_hashes: tuple[str, ...],
) -> np.ndarray:
    overlaps = np.zeros(transfer.shape[0], dtype=np.float64)
    transfer_ranks = rank_descending(transfer, candidate_hashes)
    dstar_ranks = rank_descending(dstar, candidate_hashes)
    for query_index in range(transfer.shape[0]):
        available_count = int(np.count_nonzero(~np.isnan(transfer[query_index])))
        top_count = min(10, available_count, transfer.shape[1])
        if not top_count:
            continue
        transfer_top = set(np.flatnonzero(transfer_ranks[query_index] <= top_count))
        dstar_top = set(np.flatnonzero(dstar_ranks[query_index] <= top_count))
        overlaps[query_index] = len(transfer_top & dstar_top) / top_count
    return overlaps


def _support_matrix(
    response_supported: object, *, query_count: int, candidate_count: int
) -> np.ndarray:
    raw_support = np.asarray(response_supported)
    if not (
        np.issubdtype(raw_support.dtype, np.bool_)
        or (
            np.issubdtype(raw_support.dtype, np.number)
            and not np.issubdtype(raw_support.dtype, np.complexfloating)
        )
    ):
        raise ValueError("response support must contain boolean or binary numeric values")
    support = np.asarray(raw_support, dtype=np.float64)
    expected_shape = (query_count, candidate_count)
    if support.shape == (candidate_count,):
        support = np.broadcast_to(support, expected_shape)
    elif support.shape != expected_shape:
        raise ValueError(
            "response support shape must match candidates or the score matrix"
        )
    if not np.all(np.isfinite(support)):
        raise ValueError("response support values must be finite")
    if not np.all((support == 0.0) | (support == 1.0)):
        raise ValueError("response support values must be binary")
    return np.asarray(support, dtype=np.float64)


def calibrated_dstar_fallback(
    dstar_scores: object, calibrated_scores: object
) -> np.ndarray:
    """Replace explicit Dstar gaps with a deterministic score below the row minimum."""

    raw = _real_array(dstar_scores, name="Dstar scores")
    calibrated = _real_array(calibrated_scores, name="calibrated Dstar scores")
    if raw.ndim != 2 or calibrated.shape != raw.shape:
        raise ValueError("Dstar and calibrated scores must have one common 2D shape")
    if np.any(~(np.isnan(raw) | np.isfinite(raw))):
        raise ValueError("nonmissing Dstar scores must be finite")
    if not np.isfinite(calibrated).all():
        raise ValueError("calibrated Dstar scores must be finite")
    result = calibrated.copy()
    for query_index in range(raw.shape[0]):
        available = ~np.isnan(raw[query_index])
        if not np.any(available):
            raise ValueError("each query must have at least one available Dstar score")
        minimum = float(np.min(calibrated[query_index, available]))
        decrement = max(1.0, abs(minimum) * 1e-6)
        result[query_index, ~available] = minimum - decrement
    if not np.isfinite(result).all():
        raise ValueError("Dstar fallback scores must be finite")
    return result


def deterministic_candidate_indices(
    labels: torch.Tensor,
    transfer_scores: torch.Tensor,
    dstar_scores: torch.Tensor,
    query_ids: Sequence[str],
    candidate_hashes: Sequence[str],
    *,
    seed: int = 20260726,
    transfer_top_k: int = 100,
    dstar_top_k: int = 100,
    hash_unlabeled_count: int = 256,
) -> tuple[torch.Tensor, ...]:
    """Return deduplicated candidate indices using stable query identities."""

    if labels.ndim != 2 or labels.dtype != torch.bool:
        raise ValueError("labels must be a two-dimensional boolean matrix")
    if transfer_scores.shape != labels.shape or dstar_scores.shape != labels.shape:
        raise ValueError("score shapes must match labels")
    stable_query_ids = tuple(query_ids)
    if len(stable_query_ids) != labels.shape[0]:
        raise ValueError("query ID count must match score rows")
    if any(not isinstance(query_id, str) or not query_id for query_id in stable_query_ids):
        raise ValueError("query IDs must be nonempty strings")
    if len(set(stable_query_ids)) != len(stable_query_ids):
        raise ValueError("query IDs must be unique stable identifiers")
    for name, value in (
        ("transfer top-k", transfer_top_k),
        ("Dstar top-k", dstar_top_k),
        ("hash unlabeled count", hash_unlabeled_count),
    ):
        if isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    hashes = _candidate_hashes(candidate_hashes, labels.shape[1])
    transfer = np.asarray(transfer_scores.detach().cpu(), dtype=np.float64)
    dstar = np.asarray(dstar_scores.detach().cpu(), dtype=np.float64)
    if np.any(~(np.isnan(transfer) | np.isfinite(transfer))):
        raise ValueError("nonmissing transfer scores must be finite")
    if np.any(~(np.isnan(dstar) | np.isfinite(dstar))):
        raise ValueError("nonmissing Dstar scores must be finite")
    label_array = np.asarray(labels.detach().cpu(), dtype=bool)
    selected = label_array.copy()

    for query_index, query_id in enumerate(stable_query_ids):
        transfer_order = sorted(
            np.flatnonzero(~np.isnan(transfer[query_index])),
            key=lambda index: (-transfer[query_index, index], hashes[index]),
        )
        dstar_order = sorted(
            range(labels.shape[1]),
            key=lambda index: (
                bool(np.isnan(dstar[query_index, index])),
                (
                    -dstar[query_index, index]
                    if not np.isnan(dstar[query_index, index])
                    else 0.0
                ),
                hashes[index],
            ),
        )
        selected[query_index, transfer_order[: int(transfer_top_k)]] = True
        selected[query_index, dstar_order[: int(dstar_top_k)]] = True

        unlabeled = np.flatnonzero(~label_array[query_index])
        hash_order = sorted(
            unlabeled,
            key=lambda index: (
                sha256(
                    f"{int(seed)}:{query_id}:{hashes[index]}".encode("utf-8")
                ).digest(),
                hashes[index],
            ),
        )
        selected[query_index, hash_order[: int(hash_unlabeled_count)]] = True

    return tuple(
        torch.as_tensor(
            np.flatnonzero(selected[query_index]),
            dtype=torch.long,
            device=labels.device,
        )
        for query_index in range(labels.shape[0])
    )


def sample_candidate_mask(
    labels: torch.Tensor,
    transfer_scores: torch.Tensor,
    dstar_scores: torch.Tensor,
    query_ids: Sequence[str],
    candidate_hashes: Sequence[str],
    *,
    seed: int = 20260726,
    transfer_top_k: int = 100,
    dstar_top_k: int = 100,
    hash_unlabeled_count: int = 256,
) -> torch.Tensor:
    """Convert deterministic per-query candidate indices to a boolean mask."""

    indexes = deterministic_candidate_indices(
        labels,
        transfer_scores,
        dstar_scores,
        query_ids,
        candidate_hashes,
        seed=seed,
        transfer_top_k=transfer_top_k,
        dstar_top_k=dstar_top_k,
        hash_unlabeled_count=hash_unlabeled_count,
    )
    selected = torch.zeros_like(labels)
    for query_index, candidate_indexes in enumerate(indexes):
        selected[query_index, candidate_indexes] = True
    return selected
