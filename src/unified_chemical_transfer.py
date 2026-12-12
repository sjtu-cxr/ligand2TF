"""Compute ligand-side transfer scores from known candidate ligands."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


@dataclass(frozen=True)
class ChemicalTransferResult:
    scores: Mapping[str, np.ndarray]
    available: np.ndarray
    witness_counts: np.ndarray


def select_configuration(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Select a summarized validation configuration by retrieval priorities."""

    if not rows:
        raise ValueError("configuration rows must not be empty")
    required = ("hit_at_10", "hit_at_50", "mrr")
    normalized = []
    for row in rows:
        record = dict(row)
        values = tuple(float(record[name]) for name in required)
        if not np.isfinite(values).all():
            raise ValueError("configuration metrics must be finite")
        normalized.append(record)
    return max(
        normalized,
        key=lambda row: tuple(float(row[name]) for name in required),
    )


def _edge_pairs(fit_edges) -> tuple[tuple[str, str], ...]:
    if isinstance(fit_edges, pd.DataFrame):
        required = {"ligand_key", "sequence_md5"}
        if not required <= set(fit_edges.columns):
            raise ValueError("fit_edges lacks ligand_key or sequence_md5")
        records = fit_edges[["ligand_key", "sequence_md5"]].itertuples(
            index=False, name=None
        )
    else:
        records = fit_edges
    pairs = tuple(sorted({(str(ligand), str(candidate)) for ligand, candidate in records}))
    if any(not ligand or not candidate for ligand, candidate in pairs):
        raise ValueError("fit edges require nonempty ligand and candidate identities")
    return pairs


def _morgan_similarities(queries, ligands):
    """Compute Tanimoto similarity for pairs with two valid Morgan fingerprints."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = {}
    for ligand in sorted(ligands):
        if ligand.startswith("ion:"):
            continue
        molecule = Chem.MolFromSmiles(ligand)
        if molecule is not None:
            fingerprints[ligand] = generator.GetFingerprint(molecule)
    return {
        (query, ligand): float(DataStructs.TanimotoSimilarity(
            fingerprints[query], fingerprints[ligand]
        ))
        for query in set(queries).intersection(fingerprints)
        for ligand in ligands.intersection(fingerprints)
    }


def chemical_transfer_scores(
    *,
    query_ids: Sequence[str],
    candidate_hashes: Sequence[str],
    fit_edges: pd.DataFrame | Sequence[tuple[str, str]],
    similarity_tables: Mapping[str, Mapping[tuple[str, str], float]] | None = None,
) -> ChemicalTransferResult:
    """Score each candidate by its most similar documented ligand."""

    queries = tuple(map(str, query_ids))
    candidates = tuple(map(str, candidate_hashes))
    if not queries or not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("queries and unique candidates must be nonempty")
    candidate_index = {value: index for index, value in enumerate(candidates)}
    pairs = _edge_pairs(fit_edges)
    unknown = {candidate for _, candidate in pairs}.difference(candidates)
    if unknown:
        raise ValueError(f"fit responder absent from candidates: {sorted(unknown)[:3]}")
    histories: dict[str, list[str]] = defaultdict(list)
    for ligand, candidate in pairs:
        histories[candidate].append(ligand)
    if similarity_tables is None:
        # Include each query itself to identify queries with valid fingerprints
        # even when no historical ligand has a parseable structure.
        ligands = set(queries) | {ligand for ligand, _ in pairs}
        similarities = _morgan_similarities(queries, ligands)
    else:
        if set(similarity_tables) != {"morgan_r2"}:
            raise ValueError("expected a Morgan radius-2 similarity table")
        similarities = similarity_tables["morgan_r2"]

    known_queries = {left for left, _ in similarities}
    shape = (len(queries), len(candidates))
    scores = np.zeros(shape, dtype=np.float64)
    available = np.zeros(shape, dtype=bool)
    counts = np.zeros(shape, dtype=np.int32)
    for row, query in enumerate(queries):
        if query not in known_queries:
            continue
        for candidate, history in histories.items():
            others = [ligand for ligand in history if ligand != query]
            if not others:
                continue
            column = candidate_index[candidate]
            # History determines availability, including histories with no usable fingerprint.
            available[row, column] = True
            values = [float(similarities[query, ligand]) for ligand in others
                      if (query, ligand) in similarities]
            counts[row, column] = len(values)
            scores[row, column] = max(values, default=0.0)
    return ChemicalTransferResult(
        scores={"morgan": scores}, available=available, witness_counts=counts
    )
