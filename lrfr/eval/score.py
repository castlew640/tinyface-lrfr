"""Chunked probe×gallery scoring with a counting rank reduction (EVAL-05/06).

The full TinyFace score matrix is ~3.7K × ~158K float32, about 2.35 GB. Holding
it is survivable on a free-tier host; SORTING it, or holding the matching P×G
boolean label matrix beside it as the reference evaluator does, is not. So no
row is ever sorted. For each probe:

    best      = highest score among the probe's mates
    rank_opt  = 1 + #(gallery scores >  best)
    rank_pes  = 1 + #(non-mate scores >= best)

That is an O(G) count per probe, chunked over probes, with peak memory set by
the chunk size rather than by P. "A mate in the top k" holds exactly when the
best mate's rank is at most k, so these ranks are all CMC needs.

TIES. The reference orders a row with ``argsort`` reversed, which leaves tied
scores in an unspecified order. ``rank_opt`` breaks ties in the probe's favour
and ``rank_pes`` against it. The reported figure uses ``rank_opt``, and
:func:`lrfr.eval.metrics.rank_accuracy` reports any disagreement between the
two, so a tie-sensitive result is visible instead of silently implementation
dependent. On continuous embeddings the two agree; they diverge only on exactly
duplicated scores.

RETENTION. Per-probe ranks, best-mate scores, and the top-K gallery positions
and scores are always returned, which covers every downstream analysis. The full
matrix can optionally be written to a float16 ``.npy`` on disk, filled chunk by
chunk so it never has to fit in RAM.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lrfr.eval.protocol import DISTRACTOR_LABEL, Protocol, ProtocolError

__all__ = ["DEFAULT_CHUNK", "DEFAULT_TOPK", "ScoreResult", "score_protocol"]

#: Probes scored per chunk. 256 × 158K float32 is ~160 MB of scores per chunk.
DEFAULT_CHUNK = 256

#: Gallery entries retained per probe for qualitative analysis.
DEFAULT_TOPK = 50


@dataclass(frozen=True, eq=False)
class ScoreResult:
    """Everything downstream analysis needs, with no re-extraction."""

    rank_opt: np.ndarray  # (P,) int64, 1-based, ties broken in the probe's favour
    rank_pes: np.ndarray  # (P,) int64, 1-based, ties broken against the probe
    best_mate_score: np.ndarray  # (P,) float32
    best_mate_pos: np.ndarray  # (P,) int64, gallery position of the best mate
    topk_pos: np.ndarray  # (P, K) int64, gallery positions, best first
    topk_score: np.ndarray  # (P, K) float32
    score_shape: tuple[int, int]

    @property
    def n_tie_affected(self) -> int:
        return int(np.count_nonzero(self.rank_opt != self.rank_pes))


def score_protocol(
    embeddings: np.ndarray,
    protocol: Protocol,
    *,
    chunk: int = DEFAULT_CHUNK,
    topk: int = DEFAULT_TOPK,
    score_matrix_path: Path | None = None,
) -> ScoreResult:
    """Score every probe against the whole gallery by inner product.

    Args:
        embeddings: (bank_size, D) embedding bank, L2-normalised (the runner
            enforces that). Any float dtype; scoring runs in float32.
        protocol: A validated protocol over this bank.
        chunk: Probes per chunk.
        topk: Gallery entries to retain per probe.
        score_matrix_path: If set, also write the full (P, G) float16 score
            matrix there, atomically.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] != protocol.bank_size:
        raise ProtocolError(
            f"embedding bank shape {embeddings.shape} does not match the protocol's "
            f"bank size {protocol.bank_size}"
        )
    if chunk < 1 or topk < 1:
        raise ValueError("chunk and topk must be positive")

    gallery = np.ascontiguousarray(embeddings[protocol.gallery_idx], dtype=np.float32)
    probes = np.ascontiguousarray(embeddings[protocol.probe_idx], dtype=np.float32)
    g_labels = protocol.gallery_labels
    p_labels = protocol.probe_labels
    P, G = protocol.score_shape
    k = min(topk, G)

    # Only labelled gallery entries can be mates, so the mate mask is built over
    # that slice (~4.4K columns) instead of the whole gallery.
    cand = np.flatnonzero(g_labels != DISTRACTOR_LABEL)
    cand_labels = g_labels[cand]

    rank_opt = np.empty(P, dtype=np.int64)
    rank_pes = np.empty(P, dtype=np.int64)
    best_score = np.empty(P, dtype=np.float32)
    best_pos = np.empty(P, dtype=np.int64)
    topk_pos = np.empty((P, k), dtype=np.int64)
    topk_score = np.empty((P, k), dtype=np.float32)

    matrix = tmp_matrix = None
    if score_matrix_path is not None:
        score_matrix_path = Path(score_matrix_path)
        score_matrix_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(score_matrix_path.parent), prefix=f".{score_matrix_path.name}.", suffix=".tmp"
        )
        os.close(fd)
        tmp_matrix = Path(tmp_name)
        matrix = np.lib.format.open_memmap(tmp_matrix, mode="w+", dtype=np.float16, shape=(P, G))

    try:
        for start in range(0, P, chunk):
            stop = min(start + chunk, P)
            scores = probes[start:stop] @ gallery.T  # (c, G) float32
            rows = np.arange(stop - start)

            mate = p_labels[start:stop, None] == cand_labels[None, :]  # (c, |cand|)
            if not mate.any(axis=1).all():
                raise ProtocolError("a probe has no mate in the gallery; protocol is broken")
            cand_scores = scores[:, cand]
            masked = np.where(mate, cand_scores, -np.inf)
            best_col = masked.argmax(axis=1)
            best = masked[rows, best_col].astype(np.float32)
            n_mate_at_best = np.count_nonzero(mate & (cand_scores == best[:, None]), axis=1)

            above = np.count_nonzero(scores > best[:, None], axis=1)
            at_or_above = np.count_nonzero(scores >= best[:, None], axis=1)
            rank_opt[start:stop] = 1 + above
            rank_pes[start:stop] = 1 + at_or_above - n_mate_at_best
            best_score[start:stop] = best
            best_pos[start:stop] = cand[best_col]

            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            part_scores = scores[rows[:, None], part]
            order = np.argsort(-part_scores, axis=1, kind="stable")
            topk_pos[start:stop] = part[rows[:, None], order]
            topk_score[start:stop] = part_scores[rows[:, None], order]

            if matrix is not None:
                matrix[start:stop] = scores.astype(np.float16)

        if matrix is not None:
            matrix.flush()
            del matrix
            matrix = None
            with open(tmp_matrix, "rb+") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp_matrix, score_matrix_path)
            tmp_matrix = None
    finally:
        if tmp_matrix is not None:
            del matrix
            tmp_matrix.unlink(missing_ok=True)

    return ScoreResult(
        rank_opt=rank_opt,
        rank_pes=rank_pes,
        best_mate_score=best_score,
        best_mate_pos=best_pos,
        topk_pos=topk_pos,
        topk_score=topk_score,
        score_shape=(P, G),
    )
