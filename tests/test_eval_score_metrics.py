"""Scorer and metrics: hand-computed cases and agreement with the reference (EVAL-05/06/07)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lrfr.eval.embed import EvalFlags, fuse_flip
from lrfr.eval.metrics import cmc, rank_accuracy, reference_dir_far
from lrfr.eval.protocol import DISTRACTOR_LABEL, Protocol, ProtocolCounts, build_protocol
from lrfr.eval.score import score_protocol
from lrfr.eval.synthetic import make_synthetic


def _protocol_from_scores(score_mat: np.ndarray, probe_labels, gallery_labels):
    """A Protocol plus a bank whose inner products reproduce ``score_mat`` exactly.

    Probe rows are one-hot unit vectors, and gallery row g holds column g of the
    score matrix spread over the probe axes. Probe p · gallery g = score[p, g].
    The bank is not unit-norm, which is fine because the scorer itself does not
    check norms (the runner does).
    """
    P, G = score_mat.shape
    bank = np.zeros((P + G, P), dtype=np.float32)
    bank[:P] = np.eye(P, dtype=np.float32)
    bank[P:] = score_mat.T
    proto = Protocol(
        name="fixture",
        probe_idx=np.arange(P),
        gallery_idx=np.arange(P, P + G),
        probe_labels=np.asarray(probe_labels),
        gallery_labels=np.asarray(gallery_labels),
        n_match=int(np.sum(np.asarray(gallery_labels) != DISTRACTOR_LABEL)),
        n_distractor=int(np.sum(np.asarray(gallery_labels) == DISTRACTOR_LABEL)),
        bank_size=P + G,
    )
    return bank, proto


# A hand-computed 5 x 8 case. Gallery labels: 1 2 3 4 5 D D D.
HAND_SCORES = np.array(
    [
        # mate of probe 0 (label 1) is column 0 and scores highest: rank 1
        [0.9, 0.1, 0.2, 0.3, 0.0, 0.5, 0.4, 0.2],
        # label 2 at col 1 = 0.6; above it: col 5 (0.8), col 7 (0.7): rank 3
        [0.1, 0.6, 0.0, 0.2, 0.1, 0.8, 0.3, 0.7],
        # label 3 at col 2 = 0.05: every other column is higher: rank 8
        [0.5, 0.4, 0.05, 0.3, 0.2, 0.1, 0.6, 0.7],
        # label 4 at col 3 = 0.5; above: col 6 (0.9): rank 2
        [0.0, 0.1, 0.2, 0.5, 0.3, 0.4, 0.9, 0.1],
        # label 5 at col 4 = 0.4; above: col 0, 1, 2, 3 (0.41..0.44) and 5: rank 6
        [0.41, 0.42, 0.43, 0.44, 0.4, 0.45, 0.1, 0.2],
    ],
    dtype=np.float32,
)
HAND_PROBE = [1, 2, 3, 4, 5]
HAND_GALLERY = [1, 2, 3, 4, 5, DISTRACTOR_LABEL, DISTRACTOR_LABEL, DISTRACTOR_LABEL]
HAND_RANKS = [1, 3, 8, 2, 6]


def test_hand_computed_ranks_and_accuracy():
    bank, proto = _protocol_from_scores(HAND_SCORES, HAND_PROBE, HAND_GALLERY)
    res = score_protocol(bank, proto, chunk=2, topk=3)
    assert res.rank_opt.tolist() == HAND_RANKS
    assert res.rank_pes.tolist() == HAND_RANKS
    acc = rank_accuracy(res.rank_opt, res.rank_pes, ranks=(1, 2, 3, 5, 8))
    assert acc == {"rank1": 0.2, "rank2": 0.4, "rank3": 0.6, "rank5": 0.6, "rank8": 1.0}
    # Top-3 for probe 1: columns 5, 7, 1.
    assert res.topk_pos[1].tolist() == [5, 7, 1]
    np.testing.assert_allclose(res.topk_score[1], [0.8, 0.7, 0.6])
    assert res.best_mate_pos.tolist() == [0, 1, 2, 3, 4]


def test_hand_case_agrees_with_reference_dir_far():
    label_mat = np.array(HAND_PROBE)[:, None] == np.array(HAND_GALLERY)[None, :]
    dirs, _, _ = reference_dir_far(HAND_SCORES, label_mat, ranks=[1, 2, 3, 5, 8])
    np.testing.assert_allclose(dirs, [0.2, 0.4, 0.6, 0.6, 1.0])


def test_all_correct_and_all_last():
    P = 6
    labels = list(range(1, P + 1))
    gallery = labels + [DISTRACTOR_LABEL] * 4
    good = np.full((P, P + 4), 0.1, dtype=np.float32)
    good[np.arange(P), np.arange(P)] = 0.9
    bank, proto = _protocol_from_scores(good, labels, gallery)
    assert rank_accuracy(score_protocol(bank, proto).rank_opt)["rank1"] == 1.0

    bad = np.full((P, P + 4), 0.9, dtype=np.float32) + np.arange(P + 4, dtype=np.float32) * 1e-3
    bad[np.arange(P), np.arange(P)] = -1.0
    bank, proto = _protocol_from_scores(bad, labels, gallery)
    res = score_protocol(bank, proto)
    assert np.all(res.rank_opt == P + 4)
    assert rank_accuracy(res.rank_opt, ranks=(1, 5))["rank1"] == 0.0


def test_multiple_mates_uses_best_one():
    scores = np.array([[0.2, 0.7, 0.5, 0.6]], dtype=np.float32)
    bank, proto = _protocol_from_scores(scores, [1], [1, 1, DISTRACTOR_LABEL, 2])
    assert score_protocol(bank, proto).rank_opt.tolist() == [1]


def test_ties_are_bracketed_and_reported():
    scores = np.array([[0.5, 0.5, 0.5, 0.1]], dtype=np.float32)
    bank, proto = _protocol_from_scores(scores, [1], [1, DISTRACTOR_LABEL, DISTRACTOR_LABEL, 2])
    res = score_protocol(bank, proto)
    assert res.rank_opt.tolist() == [1] and res.rank_pes.tolist() == [3]
    assert res.n_tie_affected == 1
    acc = rank_accuracy(res.rank_opt, res.rank_pes, ranks=(1, 5))
    assert acc["rank1"] == 1.0 and acc["rank1_pessimistic"] == 0.0
    assert "rank5_pessimistic" not in acc


def test_matches_reference_on_random_protocol_at_every_rank():
    """Two independent implementations agree on a non-trivial protocol."""
    syn = make_synthetic(ProtocolCounts(probe=300, match=420, distractor=3000, identities=150), dim=24, noise=0.8, seed=3)
    proto = build_protocol(syn.bank_keys, syn.lists, expected=syn.counts)
    res = score_protocol(syn.embeddings, proto, chunk=37)

    probes = syn.embeddings[proto.probe_idx]
    gallery = syn.embeddings[proto.gallery_idx]
    score_mat = probes @ gallery.T
    label_mat = proto.probe_labels[:, None] == proto.gallery_labels[None, :]
    ranks = list(range(1, 21)) + [50, 100]
    ref, _, _ = reference_dir_far(score_mat, label_mat, ranks=ranks)
    ours = cmc(res.rank_opt, 100)[np.array(ranks) - 1]
    np.testing.assert_allclose(ours, ref, atol=1e-6)
    assert 0.05 < ours[0] < 0.95, "fixture should be neither trivial nor hopeless"
    assert res.n_tie_affected == 0


@pytest.mark.parametrize("chunk", [1, 7, 10_000])
def test_chunk_size_does_not_change_results(chunk):
    syn = make_synthetic(ProtocolCounts(probe=50, match=60, distractor=500, identities=25), dim=8, noise=1.0, seed=4)
    proto = build_protocol(syn.bank_keys, syn.lists, expected=syn.counts)
    base = score_protocol(syn.embeddings, proto, chunk=50)
    other = score_protocol(syn.embeddings, proto, chunk=chunk)
    # BLAS picks kernels by matrix shape, so scores move by ~1 ulp with the
    # chunk size. Ranks must not; scores must agree to float32 precision. This
    # is also why the chunk size is recorded in every run manifest.
    for field in ("rank_opt", "rank_pes", "topk_pos"):
        np.testing.assert_array_equal(getattr(base, field), getattr(other, field))
    for field in ("best_mate_score", "topk_score"):
        np.testing.assert_allclose(getattr(base, field), getattr(other, field), rtol=0, atol=1e-6)


def test_topk_matches_full_sort_and_score_matrix_is_written(tmp_path):
    syn = make_synthetic(ProtocolCounts(probe=40, match=50, distractor=300, identities=20), dim=8, seed=5)
    proto = build_protocol(syn.bank_keys, syn.lists, expected=syn.counts)
    path = tmp_path / "m.npy"
    res = score_protocol(syn.embeddings, proto, topk=10, chunk=16, score_matrix_path=path)
    full = syn.embeddings[proto.probe_idx] @ syn.embeddings[proto.gallery_idx].T
    np.testing.assert_array_equal(res.topk_pos, np.argsort(-full, axis=1, kind="stable")[:, :10])
    saved = np.load(path)
    assert saved.dtype == np.float16 and saved.shape == proto.score_shape
    np.testing.assert_allclose(saved, full, atol=2e-3)
    assert not list(tmp_path.glob(".*.tmp")), "temp file left behind"


def test_cmc_is_monotone_and_ends_at_one():
    curve = cmc(np.array([1, 3, 3, 120]), 100)
    assert curve.shape == (100,)
    assert np.all(np.diff(curve) >= 0)
    assert curve[0] == 0.25 and curve[2] == 0.75 and curve[-1] == 0.75
    with pytest.raises(ValueError):
        cmc(np.array([0, 1]))


def test_reference_open_set_is_not_computable_on_an_all_mated_protocol():
    """EVAL-04: every TinyFace probe has a mate, so the reference DIR@FAR<1 cannot run."""
    scores = np.random.default_rng(0).random((4, 6)).astype(np.float32)
    label_mat = np.zeros((4, 6), dtype=bool)
    label_mat[np.arange(4), np.arange(4)] = True
    with pytest.raises(AssertionError, match="non-mate probe"):
        reference_dir_far(scores, label_mat, ranks=[1], fars=[0.01])


# --- flip fusion -------------------------------------------------------------


def test_pre_norm_vector_add_matches_hand_arithmetic():
    e = torch.tensor([[1.0, 0.0]])
    f = torch.tensor([[0.0, 1.0]])
    n, nf = torch.tensor([[3.0]]), torch.tensor([[4.0]])
    fused, fused_norm = fuse_flip(e, n, f, nf, "pre_norm_vector_add")
    torch.testing.assert_close(fused, torch.tensor([[0.6, 0.8]]))
    torch.testing.assert_close(fused_norm, torch.tensor([[5.0]]))


@pytest.mark.parametrize("method", ["pre_norm_vector_add", "norm_weighted_avg", "average", "concat"])
def test_every_fusion_method_returns_unit_vectors(method):
    g = torch.Generator().manual_seed(0)
    e, f = torch.randn(5, 8, generator=g), torch.randn(5, 8, generator=g)
    e, f = e / e.norm(dim=1, keepdim=True), f / f.norm(dim=1, keepdim=True)
    n, nf = torch.rand(5, 1, generator=g) + 0.5, torch.rand(5, 1, generator=g) + 0.5
    fused, _ = fuse_flip(e, n, f, nf, method)
    torch.testing.assert_close(fused.norm(dim=1), torch.ones(5))


def test_eval_flags_reject_unknown_values():
    assert EvalFlags().as_dict()["fusion_method"] == "pre_norm_vector_add"
    with pytest.raises(ValueError):
        EvalFlags(fusion_method="max")
    with pytest.raises(ValueError):
        EvalFlags(tie_rule="pessimistic")
