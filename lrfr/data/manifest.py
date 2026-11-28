"""Protocol-file inspection and the image manifest (DATA-02, DATA-03, DATA-07).

The MANIFEST is the single row order for everything downstream: the image cache
and every embedding bank index into it. Row order is fixed: Probe,
Gallery_Match, Gallery_Distractor, Training_Set, each sorted by basename.
Changing it would silently invalidate every cached embedding, so the manifest's
sha256 is recorded with the cache and with every eval manifest.

Keys are directory-qualified (``Probe/1_1.jpg``, ``Training_Set/7_2.jpg``) and
match :func:`lrfr.eval.protocol.role_key`, so the eval harness can index a bank
built in manifest order directly.

:func:`inspect_protocol` comes first. It prints what the ``.mat`` files and the
directories actually contain, because the counts the harness asserts
(``TINYFACE_EXPECTED``) must be the counts read from the files, not the ones
quoted in the literature.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lrfr.data.acquire import find_dir
from lrfr.eval.protocol import (
    DISTRACTOR_LABEL,
    IMAGE_EXTENSIONS,
    ROLE_DISTRACTOR,
    ROLE_MATCH,
    ROLE_PROBE,
    TINYFACE_EXPECTED,
    ProtocolError,
    RoleLists,
    load_tinyface_lists,
    parse_label,
)

__all__ = [
    "ROLE_TRAIN",
    "Manifest",
    "ManifestRow",
    "build_manifest",
    "inspect_protocol",
    "load_manifest",
]

ROLE_TRAIN = "Training_Set"
_ROLE_ORDER = (ROLE_PROBE, ROLE_MATCH, ROLE_DISTRACTOR, ROLE_TRAIN)
_FIELDS = ("key", "relpath", "split", "role", "label")


@dataclass(frozen=True)
class ManifestRow:
    key: str
    relpath: str  # relative to the extracted-archive root
    split: str  # "test" or "train"
    role: str
    label: int  # identity, or DISTRACTOR_LABEL


@dataclass(frozen=True, eq=False)
class Manifest:
    rows: tuple[ManifestRow, ...]
    root: Path

    def keys(self, roles: tuple[str, ...] = _ROLE_ORDER) -> list[str]:
        return [r.key for r in self.rows if r.role in roles]

    def test_lists(self) -> RoleLists:
        by = {role: tuple(self.keys((role,))) for role in (ROLE_PROBE, ROLE_MATCH, ROLE_DISTRACTOR)}
        return RoleLists(probe=by[ROLE_PROBE], match=by[ROLE_MATCH], distractor=by[ROLE_DISTRACTOR])

    def train_keys(self) -> list[str]:
        return self.keys((ROLE_TRAIN,))

    def train_identities(self) -> set[int]:
        return {r.label for r in self.rows if r.role == ROLE_TRAIN}

    def counts(self) -> dict[str, int]:
        return {role: sum(1 for r in self.rows if r.role == role) for role in _ROLE_ORDER}

    def to_csv(self) -> bytes:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(_FIELDS)
        for r in self.rows:
            w.writerow([r.key, r.relpath, r.split, r.role, r.label])
        return buf.getvalue().encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.to_csv()).hexdigest()


def _describe_mat_value(value: Any) -> dict[str, Any]:
    arr = np.asarray(value)
    info: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    flat = arr.reshape(-1)[:3]
    info["first"] = [repr(np.asarray(v).reshape(-1)[:3].tolist()) if arr.dtype == object else repr(v) for v in flat]
    return info


def inspect_protocol(tinyface_root: Path) -> dict[str, Any]:
    """What the protocol files and directories contain, read from disk.

    Returns a report dict, so a notebook can print it: every ``.mat`` variable's
    shape, dtype, and first entries; image counts per role; the identity count;
    and any difference from ``TINYFACE_EXPECTED``.
    """
    import scipy.io

    testing = find_dir(tinyface_root, "Testing_Set")
    report: dict[str, Any] = {"testing_set": str(testing), "mat": {}, "dirs": {}}
    for mat_path in sorted(Path(tinyface_root).rglob("*.mat")):
        mat = scipy.io.loadmat(str(mat_path))
        report["mat"][str(mat_path.relative_to(tinyface_root))] = {
            k: _describe_mat_value(v) for k, v in mat.items() if not k.startswith("__")
        }
    lists = load_tinyface_lists(testing, check_mat=False)
    report["dirs"] = {
        "probe": len(lists.probe),
        "match": len(lists.match),
        "distractor": len(lists.distractor),
        "identities": len({parse_label(k) for k in lists.probe}),
        "gallery_only_identities": len(
            {parse_label(k) for k in lists.match} - {parse_label(k) for k in lists.probe}
        ),
    }
    expected = {
        "probe": TINYFACE_EXPECTED.probe,
        "match": TINYFACE_EXPECTED.match,
        "distractor": TINYFACE_EXPECTED.distractor,
        "identities": TINYFACE_EXPECTED.identities,
        "gallery_only_identities": TINYFACE_EXPECTED.gallery_only_identities,
    }
    report["differs_from_expected"] = {
        k: {"on_disk": report["dirs"][k], "expected": v}
        for k, v in expected.items()
        if report["dirs"][k] != v
    }
    try:
        load_tinyface_lists(testing, check_mat=True)
        report["mat_matches_dirs"] = True
    except ProtocolError as exc:
        report["mat_matches_dirs"] = f"NO: {exc}"
    return report


def _images_under(directory: Path) -> list[Path]:
    return sorted(
        (Path(dp) / f for dp, _, fs in os.walk(directory) for f in fs if os.path.splitext(f)[1] in IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )


def build_manifest(tinyface_root: Path) -> Manifest:
    """Every image, with its key, split, role, and label, validated.

    Raises:
        ProtocolError: duplicate keys or basenames, an unparseable label, or a
            train/test identity overlap.
    """
    root = Path(tinyface_root)
    testing = find_dir(root, "Testing_Set")
    dirs = {
        ROLE_PROBE: testing / ROLE_PROBE,
        ROLE_MATCH: testing / ROLE_MATCH,
        ROLE_DISTRACTOR: testing / ROLE_DISTRACTOR,
        ROLE_TRAIN: find_dir(root, ROLE_TRAIN),
    }
    rows: list[ManifestRow] = []
    total_files = 0
    for role in _ROLE_ORDER:
        files = _images_under(dirs[role])
        total_files += len(files)
        for path in files:
            label = DISTRACTOR_LABEL if role == ROLE_DISTRACTOR else parse_label(path.name)
            rows.append(
                ManifestRow(
                    key=f"{role}/{path.name}",
                    relpath=str(path.relative_to(root)),
                    split="train" if role == ROLE_TRAIN else "test",
                    role=role,
                    label=label,
                )
            )

    keys = [r.key for r in rows]
    if len(set(keys)) != total_files:
        raise ProtocolError(
            f"{total_files - len(set(keys))} key collisions among {total_files} images: a role "
            "directory has nested files sharing a basename"
        )
    stems: dict[str, str] = {}
    for r in rows:
        stem = os.path.splitext(os.path.basename(r.key))[0]
        if stem in stems:
            raise ProtocolError(f"basename stem {stem!r} shared by {stems[stem]} and {r.key}")
        stems[stem] = r.key

    test_ids = {r.label for r in rows if r.role in (ROLE_PROBE, ROLE_MATCH)}
    train_ids = {r.label for r in rows if r.role == ROLE_TRAIN}
    overlap = test_ids & train_ids
    if overlap:
        raise ProtocolError(f"{len(overlap)} identities in both train and test, e.g. {sorted(overlap)[:5]}")
    return Manifest(rows=tuple(rows), root=root)


def load_manifest(csv_bytes: bytes, root: Path) -> Manifest:
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))
    rows = tuple(
        ManifestRow(key=d["key"], relpath=d["relpath"], split=d["split"], role=d["role"], label=int(d["label"]))
        for d in reader
    )
    return Manifest(rows=rows, root=Path(root))
