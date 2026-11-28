"""Validation mini-protocol carved from TRAINING identities (EVAL-09).

All model selection happens here, never on the test protocol. The mini-protocol
has the test protocol's shape: per identity, some images are probes and the
rest are gallery mates, and a fixed subsample of the official distractors pads
the gallery. Distractors carry no identity labels, and none of them is anyone's
mate, so sharing them with the test gallery reveals nothing about test labels.

GENERATE ONCE, COMMIT, NEVER REGENERATE. The file this module writes holds
filenames only, no imagery, so it is safe to commit. :func:`load_val_protocol`
re-verifies its sha256, so an accidental regeneration with different inputs
cannot silently replace the committed one. Val identities must be held out of
any training run; ``val_identities`` in the file is that exclusion list.

The split is a pure function of the sorted inputs and the seed. It uses its own
``numpy.random.Generator`` and never touches global RNG state.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lrfr.eval.protocol import ProtocolCounts, ProtocolError, RoleLists, parse_label
from lrfr.storage import atomic_write

__all__ = [
    "VAL_PROTOCOL_NAME",
    "VAL_SCHEMA_VERSION",
    "load_val_protocol",
    "make_val_protocol",
    "val_role_lists",
    "write_val_protocol",
]

VAL_PROTOCOL_NAME = "tinyface_val"
VAL_SCHEMA_VERSION = 1


def make_val_protocol(
    train_keys: Sequence[str],
    distractor_keys: Sequence[str],
    *,
    n_identities: int = 500,
    n_distractors: int = 20000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Build the mini-protocol as a JSON-ready dict.

    Args:
        train_keys: Bank keys of every training image (``Training_Set/<id>_<n>.jpg``).
        distractor_keys: Bank keys of every official distractor.
        n_identities: Training identities to hold out. Only identities with at
            least two images are eligible, since each needs a probe and a mate.
        n_distractors: Distractors to sample into the val gallery.
        seed: Seed for the split's private generator.
    """
    by_id: dict[int, list[str]] = defaultdict(list)
    for k in sorted(train_keys):
        by_id[parse_label(k)].append(k)
    eligible = sorted(i for i, ks in by_id.items() if len(ks) >= 2)
    if len(eligible) < n_identities:
        raise ProtocolError(f"only {len(eligible)} training identities have >=2 images")
    distractors = sorted(distractor_keys)
    if len(distractors) < n_distractors:
        raise ProtocolError(f"only {len(distractors)} distractors available")

    rng = np.random.default_rng(seed)
    chosen = sorted(int(i) for i in rng.choice(eligible, size=n_identities, replace=False))

    probe: list[str] = []
    match: list[str] = []
    for ident in chosen:
        keys = by_id[ident]
        order = rng.permutation(len(keys))
        n_probe = len(keys) // 2  # at least 1 probe and at least 1 mate
        probe += [keys[j] for j in sorted(order[:n_probe])]
        match += [keys[j] for j in sorted(order[n_probe:])]

    picked = sorted(rng.choice(len(distractors), size=n_distractors, replace=False))
    sampled = [distractors[j] for j in picked]

    return {
        "schema_version": VAL_SCHEMA_VERSION,
        "name": VAL_PROTOCOL_NAME,
        "seed": seed,
        "counts": {
            "probe": len(probe),
            "match": len(match),
            "distractor": len(sampled),
            "identities": len(chosen),
        },
        "val_identities": chosen,
        "probe": probe,
        "match": match,
        "distractor": sampled,
    }


def _digest(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def write_val_protocol(payload: dict[str, Any], path: Path, *, overwrite: bool = False) -> Path:
    """Write the mini-protocol with an embedded sha256. Refuses to overwrite."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; the val protocol is generated once and never replaced")
    sealed = dict(payload, sha256=_digest(payload))
    text = json.dumps(sealed, indent=1, sort_keys=True) + "\n"
    return atomic_write(path, lambda fh: fh.write(text.encode("utf-8")))


def load_val_protocol(path: Path) -> dict[str, Any]:
    """Load and verify a committed mini-protocol."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("sha256") != _digest(payload):
        raise ProtocolError(f"{path}: sha256 mismatch, file was edited or regenerated")
    return payload


def val_role_lists(payload: dict[str, Any]) -> tuple[RoleLists, ProtocolCounts]:
    """RoleLists and exact counts for :func:`lrfr.eval.protocol.build_protocol`."""
    lists = RoleLists(
        probe=tuple(payload["probe"]),
        match=tuple(payload["match"]),
        distractor=tuple(payload["distractor"]),
    )
    return lists, ProtocolCounts(**payload["counts"])
