"""A synthetic protocol with TinyFace's shape and naming, and no real data.

This lets the harness be exercised end to end before the dataset is touched.
Probes and mates are noisy copies of a per-identity centre. Distractors are
independent random directions. With ``noise`` near zero every probe ranks its
mate first. As ``noise`` grows, Rank-1 falls. Filenames follow TinyFace's
``<id>_<n>.jpg`` convention, so label parsing is exercised as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lrfr.eval.protocol import (
    ROLE_DISTRACTOR,
    ROLE_MATCH,
    ROLE_PROBE,
    TINYFACE_EXPECTED,
    ProtocolCounts,
    RoleLists,
    role_key,
)

__all__ = ["SyntheticProtocol", "make_synthetic"]


@dataclass(frozen=True, eq=False)
class SyntheticProtocol:
    bank_keys: list[str]
    lists: RoleLists
    embeddings: np.ndarray  # (bank, dim) float32, unit rows
    counts: ProtocolCounts
    train_identities: tuple[int, ...]


def _split(total: int, bins: int, rng: np.random.Generator) -> np.ndarray:
    """``total`` items over ``bins``, at least one each."""
    extra = rng.multinomial(total - bins, np.full(bins, 1.0 / bins))
    return 1 + extra


def make_synthetic(
    counts: ProtocolCounts = TINYFACE_EXPECTED,
    *,
    dim: int = 64,
    noise: float = 0.3,
    seed: int = 0,
    n_train_identities: int = 2570,
) -> SyntheticProtocol:
    rng = np.random.default_rng(seed)
    n_ids = counts.identities + counts.gallery_only_identities
    ids = np.arange(1, n_ids + 1)
    # The last gallery_only_identities ids get gallery images but no probe.
    n_probe = np.concatenate(
        [_split(counts.probe, counts.identities, rng), np.zeros(counts.gallery_only_identities, int)]
    )
    n_match = _split(counts.match, n_ids, rng)

    centres = rng.standard_normal((n_ids, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)

    probe_keys, match_keys, rows = [], [], []
    for i, ident in enumerate(ids):
        n = 0
        for role, how_many, out in ((ROLE_PROBE, n_probe[i], probe_keys), (ROLE_MATCH, n_match[i], match_keys)):
            for _ in range(how_many):
                n += 1
                out.append(role_key(role, f"{ident}_{n}.jpg"))
    for i, ident in enumerate(ids):
        total = n_probe[i] + n_match[i]
        rows.append(centres[i] + noise * rng.standard_normal((total, dim)).astype(np.float32) / np.sqrt(dim))

    # Rows above are grouped per identity (probes then mates). Reorder to the
    # bank layout: all probes, then all mates, then distractors.
    per_id = np.split(np.concatenate(rows), np.cumsum(n_probe + n_match)[:-1])
    probe_rows = np.concatenate([blk[: n_probe[i]] for i, blk in enumerate(per_id)])
    match_rows = np.concatenate([blk[n_probe[i] :] for i, blk in enumerate(per_id)])
    distractor_rows = rng.standard_normal((counts.distractor, dim)).astype(np.float32)
    distractor_keys = [role_key(ROLE_DISTRACTOR, f"distractor_{j}.jpg") for j in range(counts.distractor)]

    emb = np.concatenate([probe_rows, match_rows, distractor_rows])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    lists = RoleLists(probe=tuple(probe_keys), match=tuple(match_keys), distractor=tuple(distractor_keys))
    first_train = n_ids + 1
    return SyntheticProtocol(
        bank_keys=lists.keys(),
        lists=lists,
        embeddings=emb.astype(np.float32),
        counts=counts,
        train_identities=tuple(range(first_train, first_train + n_train_identities)),
    )
