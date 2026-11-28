"""CMC and Rank-k from per-probe ranks, plus a port of the reference DIR_FAR.

The headline metric is computed from the counting-reduction ranks of
:mod:`lrfr.eval.score`. :func:`reference_dir_far` is a NumPy-2 port of the
reference evaluator's ``DIR_FAR`` (from AdaFace ``tinyface_helper.py``, itself
from seasonSH/Probabilistic-Face-Embeddings, MIT). It materialises and sorts the
full matrix, so it is only for small cross-checks: two independent
implementations agreeing is the evidence that the fast one is right.

The port changes only what NumPy 2 requires (``np.bool``/``np.object`` become
``bool``/``object``) and drops the unimplemented ``get_false_indices`` path.
Its behaviour, including the silent exclusion of unmated probes, is kept on
purpose: a cross-check has to reproduce what the reference does, not what it
should do.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["DEFAULT_RANKS", "cmc", "rank_accuracy", "reference_dir_far"]

#: The ranks reported together (EVAL-07).
DEFAULT_RANKS: tuple[int, ...] = (1, 5, 10, 20)


def cmc(ranks: np.ndarray, max_rank: int = 100) -> np.ndarray:
    """Cumulative match curve: entry ``k-1`` is the fraction with rank <= k.

    The denominator is every probe passed in. A probe without a mate never
    reaches this point because the protocol and the scorer both refuse it.
    """
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or ranks.size == 0:
        raise ValueError("ranks must be a non-empty 1-D array")
    if ranks.min() < 1:
        raise ValueError("ranks are 1-based; found a rank below 1")
    counts = np.bincount(np.minimum(ranks, max_rank + 1), minlength=max_rank + 2)[1 : max_rank + 1]
    return np.cumsum(counts) / ranks.size


def rank_accuracy(
    rank_opt: np.ndarray,
    rank_pes: np.ndarray | None = None,
    ranks: Sequence[int] = DEFAULT_RANKS,
) -> dict[str, float]:
    """Rank-k accuracy for each k, as ``{"rank1": ..., "rank5": ...}``.

    If ``rank_pes`` is given, ``"rank{k}_pessimistic"`` entries are added
    wherever ties change the figure, so tie sensitivity is visible.
    """
    curve = cmc(rank_opt, max(ranks))
    out = {f"rank{k}": float(curve[k - 1]) for k in ranks}
    if rank_pes is not None:
        pes = cmc(rank_pes, max(ranks))
        for k in ranks:
            if pes[k - 1] != curve[k - 1]:
                out[f"rank{k}_pessimistic"] = float(pes[k - 1])
    return out


def _find_thresholds_by_far(score_vec, label_vec, fars, epsilon=1e-5):
    """Port of the reference ``find_thresholds_by_FAR`` (FARs given)."""
    assert score_vec.ndim == 1 and score_vec.shape == label_vec.shape
    assert label_vec.dtype == bool
    score_neg = np.sort(score_vec[~label_vec])[::-1]
    num_neg = len(score_neg)
    assert num_neg >= 1
    num_false_alarms = np.round(num_neg * np.asarray(fars)).astype(np.int32)
    thresholds = []
    for n in num_false_alarms:
        thresholds.append(score_neg[0] + epsilon if n == 0 else score_neg[n - 1])
    return np.array(thresholds)


def reference_dir_far(
    score_mat: np.ndarray,
    label_mat: np.ndarray,
    ranks: Sequence[int] = (1,),
    fars: Sequence[float] = (1.0,),
) -> tuple[np.ndarray, np.ndarray, list | np.ndarray]:
    """Port of the reference ``DIR_FAR``. ``fars=(1.0,)`` is closed-set CMC.

    Returns ``(DIRs, FARs, thresholds)`` exactly as the reference does, with
    ``DIRs`` flattened when there is one FAR or one rank.
    """
    assert score_mat.shape == label_mat.shape
    match_indices = label_mat.astype(bool).any(axis=1)
    score_mat_m = score_mat[match_indices, :]
    label_mat_m = label_mat[match_indices, :]
    score_mat_nm = score_mat[~match_indices, :]

    if len(fars) == 1 and fars[0] >= 1.0:
        thresholds = [np.min(score_mat) - 1e-10]
        openset = False
    else:
        assert score_mat_nm.shape[0] > 0, (
            "For open-set identification (FAR<1.0), there should be at least one non-mate probe!"
        )
        max_score_nm = np.max(score_mat_nm, axis=1)
        thresholds = _find_thresholds_by_far(
            max_score_nm, np.zeros(max_score_nm.shape, dtype=bool), fars
        )
        openset = True

    sort_idx_mat_m = np.argsort(score_mat_m, axis=1)
    sorted_label_mat_m = np.empty(label_mat_m.shape, dtype=bool)
    for row in range(label_mat_m.shape[0]):
        sorted_label_mat_m[row, :] = label_mat_m[row, sort_idx_mat_m[row, ::-1]]

    if openset:
        gt_score_m = score_mat_m[label_mat_m]
        assert gt_score_m.size == score_mat_m.shape[0]

    dirs = np.zeros([len(fars), len(ranks)], dtype=np.float32)
    far_out = np.zeros([len(fars)], dtype=np.float32)
    for i, threshold in enumerate(thresholds):
        for j, rank in enumerate(ranks):
            success = sorted_label_mat_m[:, 0:rank].any(axis=1)
            if openset:
                dirs[i, j] = ((gt_score_m >= threshold) & success).astype(np.float32).mean()
            else:
                dirs[i, j] = success.astype(np.float32).mean()
        if score_mat_nm.shape[0] > 0:
            far_out[i] = (np.max(score_mat_nm, axis=1) >= threshold).astype(np.float32).mean()

    if dirs.shape[0] == 1 or dirs.shape[1] == 1:
        dirs = dirs.flatten()
    return dirs, far_out, thresholds
