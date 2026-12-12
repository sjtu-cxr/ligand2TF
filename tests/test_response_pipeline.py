"""Test response transfer and scoring with held-out labels omitted."""

import importlib.util


def test_response_pipeline_is_independent_module():
    assert importlib.util.find_spec('src.response_pipeline') is not None


def test_final_model_factory_locks_esm2_650m():
    from src.release_protocol import make_dual_encoder, PROTOCOL
    model = make_dual_encoder()
    assert model.architecture == 'B'
    assert model.esm_dim == 1280
    assert PROTOCOL['seeds'] == [42, 20260717, 20260718]


def test_inference_does_not_require_heldout_labels():
    from src.response_pipeline import _label_matrix
    assert not _label_matrix(((),), ('a','b')).any()


def test_unknown_relevant_candidate_is_rejected():
    import pytest
    from src.response_pipeline import _label_matrix
    with pytest.raises(ValueError, match='absent'):
        _label_matrix((('missing',),), ('a','b'))


def test_transfer_evidence_depends_on_the_query_and_candidate_histories():
    from src.response_pipeline import build_query_evidence

    candidates = ("p1", "p2", "p3")
    edges = (("q", "p1"), ("a", "p2"))
    sequence = {("p2", "p1"): 0.5}
    chemical = {("q", "a"): 0.2, ("new", "a"): 0.0}
    known = build_query_evidence("q", candidates, edges, sequence, chemical)
    unseen = build_query_evidence("new", candidates, edges, sequence, chemical)
    assert known.s_available[1:].tolist() == [True, True]
    assert known.c_available[1:].tolist() == [True, False]
    assert known.s_scores[1] == 0.5
    assert known.c_scores[1] == 0.2
    assert not unseen.s_available.any()
    assert unseen.c_available[1:].tolist() == [True, False]
    assert unseen.c_scores[1] == 0.0
