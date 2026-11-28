"""The TinyFace 1:N identification protocol: construction and validation.

FROZEN MODULE. A subtly wrong protocol produces a plausible but fictional
number, and it fails UPWARD: a probe that loses its gallery mate is excluded
from the reference metric's denominator, so broken construction raises
accuracy with no error. Edit this module only with a test that justifies the
edit.

THE OPERATIVE METRIC (EVAL-04), resolved against the reference evaluator
``AdaFace/validation_lq/tinyface_helper.py`` (``TinyFaceTest`` + ``DIR_FAR``
with its default ``FARs=[1.0]``):

    TinyFace Rank-k is the fraction of ALL test probes whose k highest-scoring
    gallery entries, by inner product of L2-normalised embeddings over a gallery
    of every Gallery_Match image plus every Gallery_Distractor image, include at
    least one image of the probe's own identity; no score threshold is applied,
    and distractors (label -100) can never count as a match.

That is closed-set CMC over an open-set-COMPOSED gallery. Open-set DIR@FAR is
not computable with the reference code on this protocol at all: it derives
thresholds from non-mate probes, and every TinyFace probe has a mate, so its
``FAR < 1.0`` branch fails its own assertion. Any open-set figure this project
reports is therefore a separate, self-defined analysis, never "Rank-1".

FINDINGS FROM READING THE REFERENCE, recorded because each one is a trap:

* The reference builds probe and match lists from the DIRECTORY LISTING of
  ``Testing_Set/Probe`` and ``Testing_Set/Gallery_Match``. It also loads the
  protocol ``.mat`` files, but the paths it derives from them are never used.
  :func:`load_tinyface_lists` uses the listing too, and cross-checks it against
  the ``.mat`` files rather than trusting either one alone.
* Identity labels are ``int(basename.split('_')[0])``. Distractor filenames are
  never parsed; every distractor is labelled ``-100``.
* Embedding rows are looked up by basename stem across the whole aligned tree,
  so two files sharing a stem silently overwrite one another. Here keys are
  role-qualified (``Probe/1_1.jpg``), which makes that collision structurally
  impossible, and stem uniqueness is still asserted so a collision the reference
  WOULD hit is surfaced instead of quietly diverging from it.

* NOT every gallery identity has a probe. Read from the real files: 2,563
  identities have probes, and 6 more appear only in Gallery_Match. The
  literature's "2,569 test identities" is the gallery figure. Gallery-only
  identities are never queried, so they act as extra non-mates. Their count
  is asserted exactly (``gallery_only_identities``), not merely tolerated.

Checks raise :class:`ProtocolError`, never ``assert``: ``python -O`` strips
asserts, and these are the checks that keep the headline number honest.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "DISTRACTOR_LABEL",
    "IMAGE_EXTENSIONS",
    "ROLE_DISTRACTOR",
    "ROLE_MATCH",
    "ROLE_PROBE",
    "TINYFACE_EXPECTED",
    "Protocol",
    "ProtocolCounts",
    "ProtocolError",
    "RoleLists",
    "build_protocol",
    "load_tinyface_lists",
    "parse_label",
    "role_key",
]

#: Label assigned to every distractor, as in the reference evaluator.
DISTRACTOR_LABEL = -100

ROLE_PROBE = "Probe"
ROLE_MATCH = "Gallery_Match"
ROLE_DISTRACTOR = "Gallery_Distractor"

#: Extensions the reference evaluator's ``get_all_files`` accepts.
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".png", ".jpeg"})


class ProtocolError(RuntimeError):
    """The protocol as constructed is not the published protocol. Never caught."""


@dataclass(frozen=True)
class ProtocolCounts:
    """Exact sizes a protocol must have. Asserted, never merely printed.

    ``identities`` counts identities that have at least one probe; every one
    of them must have a gallery mate. ``gallery_only_identities`` counts
    labelled gallery identities with NO probe. They are never queried, so they
    act as extra non-mates; they can only make the task harder.
    """

    probe: int
    match: int
    distractor: int
    identities: int
    gallery_only_identities: int = 0

    @property
    def gallery(self) -> int:
        return self.match + self.distractor


#: Sizes of the official TinyFace test protocol, READ FROM THE FILES on Colab
#: on 2026-11-28 (DATA-02): ``inspect_protocol`` on the extracted archive, where
#: the directories and both ``.mat`` files agreed. The literature's "2,569 test
#: identities" is the GALLERY identity count: 2,563 identities have probes and
#: 6 more appear only in Gallery_Match. Any change here is a reviewed commit
#: that cites newly printed counts; it is never relaxed to make a run pass.
TINYFACE_EXPECTED = ProtocolCounts(
    probe=3728, match=4443, distractor=153428, identities=2563, gallery_only_identities=6
)


def parse_label(filename: str) -> int:
    """Identity label from a TinyFace filename: the integer before the first ``_``."""
    base = os.path.basename(filename)
    head = base.split("_", 1)[0]
    try:
        return int(head)
    except ValueError as exc:
        raise ProtocolError(f"cannot parse an identity label from {filename!r}") from exc


def role_key(role: str, filename: str) -> str:
    """Role-qualified key, e.g. ``Probe/1_1.jpg``. Unique by construction."""
    return f"{role}/{os.path.basename(filename)}"


@dataclass(frozen=True)
class RoleLists:
    """Embedding-bank keys per protocol role, in a fixed order.

    Keys are directory-qualified (``Probe/1_1.jpg``, ``Training_Set/7_2.jpg``),
    so the same structure serves the official test protocol and the validation
    mini-protocol, whose probes and mates are training images. Labels are
    parsed from each key's basename.
    """

    probe: tuple[str, ...]
    match: tuple[str, ...]
    distractor: tuple[str, ...]

    def keys(self) -> list[str]:
        """Every key: probes, then matches, then distractors."""
        return list(self.probe) + list(self.match) + list(self.distractor)


@dataclass(frozen=True, eq=False)
class Protocol:
    """A validated protocol over an embedding bank.

    Indices point into the bank's row order. Only :func:`build_protocol` makes
    one, so holding a ``Protocol`` means every check below has passed.
    """

    name: str
    probe_idx: np.ndarray
    gallery_idx: np.ndarray
    probe_labels: np.ndarray
    gallery_labels: np.ndarray
    n_match: int
    n_distractor: int
    bank_size: int

    @property
    def n_probe(self) -> int:
        return int(self.probe_idx.shape[0])

    @property
    def n_gallery(self) -> int:
        return int(self.gallery_idx.shape[0])

    @property
    def score_shape(self) -> tuple[int, int]:
        """(P, G): print this next to every accuracy figure."""
        return (self.n_probe, self.n_gallery)

    def fingerprint(self) -> str:
        """sha256 over indices and labels. Recorded in every run manifest."""
        h = hashlib.sha256()
        h.update(self.name.encode())
        for arr in (self.probe_idx, self.gallery_idx, self.probe_labels, self.gallery_labels):
            h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
        h.update(f"{self.n_match}/{self.n_distractor}/{self.bank_size}".encode())
        return h.hexdigest()

    def summary(self) -> str:
        return (
            f"protocol={self.name} probes={self.n_probe} gallery={self.n_gallery} "
            f"(match={self.n_match} + distractor={self.n_distractor}) "
            f"score_matrix={self.score_shape[0]}x{self.score_shape[1]}"
        )


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ProtocolError(message)


def _assert_unique_stems(filenames: Iterable[str]) -> None:
    seen: dict[str, str] = {}
    for f in filenames:
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem in seen:
            raise ProtocolError(
                f"basename stem {stem!r} is shared by {seen[stem]!r} and {f!r}. The "
                "reference evaluator keys embeddings by stem, so it would silently "
                "give one of them the other's embedding. Resolve before scoring."
            )
        seen[stem] = f


def build_protocol(
    bank_keys: Sequence[str],
    lists: RoleLists,
    *,
    expected: ProtocolCounts,
    name: str = "tinyface_test",
    train_identities: Iterable[int] | None = None,
) -> Protocol:
    """Construct the gallery as match ∪ distractors and validate it exhaustively.

    Args:
        bank_keys: Key of every embedding-bank row, in row order.
        lists: Per-role bank keys.
        expected: Exact sizes. Every one is enforced.
        name: Recorded in manifests; the test budget charges by name.
        train_identities: If given, asserted disjoint from test identities.

    Raises:
        ProtocolError: Any count, label, coverage, or disjointness violation.
    """
    _require(len(set(bank_keys)) == len(bank_keys), "embedding bank has duplicate keys")
    _assert_unique_stems(list(lists.probe) + list(lists.match) + list(lists.distractor))

    # Counts first: these catch a missing directory or a dropped alignment
    # output before anything else can mask it.
    _require(
        len(lists.probe) == expected.probe,
        f"probe count {len(lists.probe)} != expected {expected.probe}",
    )
    _require(
        len(lists.match) == expected.match,
        f"gallery-match count {len(lists.match)} != expected {expected.match}",
    )
    _require(
        len(lists.distractor) == expected.distractor,
        f"distractor count {len(lists.distractor)} != expected {expected.distractor}. "
        "A distractor-free gallery inflates Rank-1 by several points.",
    )

    index = {k: i for i, k in enumerate(bank_keys)}

    def lookup(role: str, keys: Sequence[str]) -> np.ndarray:
        missing = [k for k in keys if k not in index]
        _require(
            not missing,
            f"{len(missing)} {role} images have no embedding-bank row "
            f"(first: {missing[:3]}). Never drop images; fall back to a centre crop.",
        )
        _require(len(set(keys)) == len(keys), f"{role} list has duplicate keys")
        return np.fromiter((index[k] for k in keys), dtype=np.int64)

    probe_idx = lookup("probe", lists.probe)
    match_idx = lookup("gallery-match", lists.match)
    distractor_idx = lookup("distractor", lists.distractor)

    probe_labels = np.array([parse_label(f) for f in lists.probe], dtype=np.int64)
    match_labels = np.array([parse_label(f) for f in lists.match], dtype=np.int64)
    distractor_labels = np.full(len(lists.distractor), DISTRACTOR_LABEL, dtype=np.int64)

    gallery_idx = np.concatenate([match_idx, distractor_idx])
    gallery_labels = np.concatenate([match_labels, distractor_labels])

    _require(
        not np.any(probe_labels == DISTRACTOR_LABEL) and not np.any(match_labels == DISTRACTOR_LABEL),
        f"a labelled image parsed to the distractor label {DISTRACTOR_LABEL}",
    )
    _require(
        np.intersect1d(probe_idx, gallery_idx).size == 0,
        "a bank row is used as both probe and gallery",
    )

    probe_ids = set(probe_labels.tolist())
    match_ids = set(match_labels.tolist())
    # Every probe must have a mate. The reference averages only over mated
    # probes, so an unmated probe silently leaves the denominator.
    unmated = probe_ids - match_ids
    _require(
        not unmated,
        f"{len(unmated)} probe identities have no gallery mate (e.g. {sorted(unmated)[:5]}): "
        "gallery or label construction is broken",
    )
    gallery_only = match_ids - probe_ids
    _require(
        len(gallery_only) == expected.gallery_only_identities,
        f"{len(gallery_only)} gallery-match identities have no probe, expected "
        f"{expected.gallery_only_identities} (e.g. {sorted(gallery_only)[:5]})",
    )
    _require(
        len(probe_ids) == expected.identities,
        f"probe identity count {len(probe_ids)} != expected {expected.identities}",
    )

    if train_identities is not None:
        overlap = probe_ids & set(int(t) for t in train_identities)
        _require(
            not overlap,
            f"{len(overlap)} identities are in both train and test (e.g. {sorted(overlap)[:5]})",
        )

    return Protocol(
        name=name,
        probe_idx=probe_idx,
        gallery_idx=gallery_idx,
        probe_labels=probe_labels,
        gallery_labels=gallery_labels,
        n_match=len(lists.match),
        n_distractor=len(lists.distractor),
        bank_size=len(bank_keys),
    )


def _list_images(directory: Path) -> tuple[str, ...]:
    """Recursive listing like the reference ``get_all_files``, as sorted basenames."""
    _require(directory.is_dir(), f"missing protocol directory: {directory}")
    found = [
        name
        for _, _, files in os.walk(directory)
        for name in files
        if os.path.splitext(name)[1] in IMAGE_EXTENSIONS
    ]
    return tuple(sorted(found))


def _mat_pairs(mat_path: Path, field: str, id_field: str) -> dict[str, int]:
    """``{filename: id}`` from a protocol ``.mat`` file.

    Names are read as the reference does (``row[0].item()``). The ``*_ids``
    column is an independent label source, and every filename's parsed label
    must equal it.
    """
    import scipy.io

    _require(mat_path.is_file(), f"missing protocol file: {mat_path}")
    mat = scipy.io.loadmat(str(mat_path))
    for name in (field, id_field):
        _require(name in mat, f"{mat_path.name} has no {name!r} variable (has {sorted(mat)})")
    names = [os.path.basename(str(row[0].item())) for row in mat[field]]
    ids = [int(v) for v in np.asarray(mat[id_field]).reshape(-1)]
    _require(len(names) == len(ids), f"{mat_path.name}: {len(names)} names but {len(ids)} ids")
    _require(len(set(names)) == len(names), f"{mat_path.name} lists a filename twice")
    wrong = [(n, i) for n, i in zip(names, ids) if parse_label(n) != i]
    _require(
        not wrong,
        f"{mat_path.name}: {len(wrong)} filenames whose parsed label differs from "
        f"{id_field} (e.g. {wrong[:3]})",
    )
    return dict(zip(names, ids))


def load_tinyface_lists(testing_set: Path, *, check_mat: bool = True) -> RoleLists:
    """Per-role bank keys from an extracted ``tinyface/Testing_Set`` directory.

    The directory listing is the source, as in the reference. With
    ``check_mat`` (the default), the probe and match listings must equal the
    names in ``probe_img_ID_pairs.mat`` and ``gallery_match_img_ID_pairs.mat``,
    and each filename's parsed label must equal the file's ``*_ids`` entry.
    The sources are independent, so their agreement is evidence that neither
    has lost a file or mislabelled one.
    """
    testing_set = Path(testing_set)
    listed = {
        role: _list_images(testing_set / role)
        for role in (ROLE_PROBE, ROLE_MATCH, ROLE_DISTRACTOR)
    }
    lists = RoleLists(
        **{
            field: tuple(role_key(role, f) for f in listed[role])
            for field, role in (
                ("probe", ROLE_PROBE),
                ("match", ROLE_MATCH),
                ("distractor", ROLE_DISTRACTOR),
            )
        }
    )
    if check_mat:
        for role, mat_file, field, id_field in (
            (ROLE_PROBE, "probe_img_ID_pairs.mat", "probe_set", "probe_ids"),
            (ROLE_MATCH, "gallery_match_img_ID_pairs.mat", "gallery_set", "gallery_ids"),
        ):
            names = set(_mat_pairs(testing_set / mat_file, field, id_field))
            listed_names = set(listed[role])
            _require(
                names == listed_names,
                f"{role}: directory and {mat_file} disagree "
                f"({len(listed_names - names)} only on disk, "
                f"{len(names - listed_names)} only in .mat)",
            )
    return lists
