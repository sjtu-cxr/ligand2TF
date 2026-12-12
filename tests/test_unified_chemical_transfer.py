"""Check ligand-side transfer against known ligand histories."""

import numpy as np

from src.unified_chemical_transfer import (
    chemical_transfer_scores,
    select_configuration,
)


def _tables():
    return {
        "morgan_r2": {("q", "l1"): 0.8, ("q", "l2"): 0.3},
    }


def test_transfer_uses_maximum_morgan_similarity_in_candidate_history():
    result = chemical_transfer_scores(
        query_ids=("q",),
        candidate_hashes=("p1", "p2", "p3"),
        fit_edges=(("l1", "p1"), ("l2", "p1"), ("l2", "p2")),
        similarity_tables=_tables(),
    )

    assert np.allclose(result.scores["morgan"], [[0.8, 0.3, 0.0]])
    assert result.available.tolist() == [[True, True, False]]
    assert result.witness_counts.tolist() == [[2, 1, 0]]


def test_exact_query_ligand_is_not_its_own_transfer_witness():
    tables = {
        "morgan_r2": {("q", "q"): 1.0, ("q", "l1"): 0.4}
    }
    result = chemical_transfer_scores(
        query_ids=("q",),
        candidate_hashes=("p1", "p2"),
        fit_edges=(("q", "p1"), ("l1", "p1"), ("q", "p2")),
        similarity_tables=tables,
    )

    assert np.allclose(result.scores["morgan"], [[0.4, 0.0]])
    assert result.available.tolist() == [[True, False]]
    assert result.witness_counts.tolist() == [[1, 0]]


def test_query_without_fingerprint_is_unavailable_not_zero_evidence():
    result = chemical_transfer_scores(
        query_ids=("missing",),
        candidate_hashes=("p1",),
        fit_edges=(("l1", "p1"),),
        similarity_tables=_tables(),
    )

    assert np.allclose(result.scores["morgan"], [[0.0]])
    assert result.available.tolist() == [[False]]


def test_candidate_history_is_available_when_its_ligand_fingerprint_is_missing():
    result = chemical_transfer_scores(
        query_ids=("q",),
        candidate_hashes=("p1", "p2"),
        fit_edges=(("l1", "p1"), ("ion:unknown", "p2")),
        similarity_tables=_tables(),
    )

    assert result.available.tolist() == [[True, True]]
    assert result.witness_counts.tolist() == [[1, 0]]
    assert np.allclose(result.scores["morgan"], [[0.8, 0.0]])


def test_similarity_scores_preserve_float64_tie_precision():
    tables = {
        "morgan_r2": {("q", "l1"): 0.123456789123}
    }
    result = chemical_transfer_scores(
        query_ids=("q",), candidate_hashes=("p1",),
        fit_edges=(("l1", "p1"),), similarity_tables=tables,
    )

    assert result.scores["morgan"].dtype == np.float64
    assert result.scores["morgan"][0, 0] == 0.123456789123


def test_select_configuration_prioritizes_h10_then_h50_then_mrr():
    rows = [
        {"beta": 0.5, "hit_at_10": 0.4, "hit_at_50": 0.8, "mrr": 0.3},
        {"beta": 0.75, "hit_at_10": 0.5, "hit_at_50": 0.6, "mrr": 0.4},
        {"beta": 1.0, "hit_at_10": 0.5, "hit_at_50": 0.7, "mrr": 0.2},
    ]

    assert select_configuration(rows)["beta"] == 1.0


def test_morgan_fingerprint_preserves_zero_similarity_and_missing_ion_history():
    result = chemical_transfer_scores(
        query_ids=("CCO", "ion:Na+"),
        candidate_hashes=("p1", "p2", "p3"),
        fit_edges=(("CC", "p1"), ("N", "p2"), ("ion:Zn2+", "p3")),
    )
    assert set(result.scores) == {"morgan"}
    np.testing.assert_allclose(result.scores["morgan"], [[1 / 7, 0, 0], [0, 0, 0]])
    assert result.available.tolist() == [[True, True, True], [False, False, False]]
    assert result.witness_counts.tolist() == [[1, 1, 0], [0, 0, 0]]
