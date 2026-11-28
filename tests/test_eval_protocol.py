"""Protocol construction: correct shapes pass, every corruption aborts (EVAL-01/02/03)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import scipy.io

from lrfr.eval.protocol import (
    DISTRACTOR_LABEL,
    TINYFACE_EXPECTED,
    ProtocolCounts,
    ProtocolError,
    RoleLists,
    build_protocol,
    load_tinyface_lists,
    parse_label,
)
from lrfr.eval.synthetic import make_synthetic

SMALL = ProtocolCounts(probe=30, match=40, distractor=200, identities=12)


@pytest.fixture
def small():
    return make_synthetic(SMALL, dim=16, seed=1)


def _build(syn, lists=None, expected=None, bank_keys=None, **kw):
    return build_protocol(
        bank_keys if bank_keys is not None else syn.bank_keys,
        lists if lists is not None else syn.lists,
        expected=expected or syn.counts,
        **kw,
    )


def test_full_tinyface_shape_builds_and_reports_its_shape():
    syn = make_synthetic(TINYFACE_EXPECTED, dim=4, seed=0)
    proto = _build(syn, train_identities=syn.train_identities)
    assert proto.score_shape == (3728, 157871)
    assert proto.n_match == 4443 and proto.n_distractor == 153428
    assert "3728x157871" in proto.summary()
    assert np.all(proto.gallery_labels[proto.n_match :] == DISTRACTOR_LABEL)


def test_fingerprint_is_stable_and_sensitive(small):
    a, b = _build(small), _build(small)
    assert a.fingerprint() == b.fingerprint()
    shuffled = RoleLists(small.lists.probe[::-1], small.lists.match, small.lists.distractor)
    assert _build(small, lists=shuffled).fingerprint() != a.fingerprint()


def test_parse_label():
    assert parse_label("Probe/1234_5.jpg") == 1234
    with pytest.raises(ProtocolError):
        parse_label("Probe/abc_1.jpg")


# --- corruptions: each must raise, never return a protocol ------------------


def test_missing_distractors_abort(small):
    lists = dataclasses.replace(small.lists, distractor=small.lists.distractor[:-1])
    with pytest.raises(ProtocolError, match="distractor count"):
        _build(small, lists=lists)


def test_distractor_free_gallery_aborts(small):
    lists = dataclasses.replace(small.lists, distractor=())
    with pytest.raises(ProtocolError, match="inflates"):
        _build(small, lists=lists)


def test_dropped_match_image_aborts(small):
    lists = dataclasses.replace(small.lists, match=small.lists.match[1:])
    with pytest.raises(ProtocolError, match="gallery-match count"):
        _build(small, lists=lists)


def test_dropped_probe_aborts(small):
    lists = dataclasses.replace(small.lists, probe=small.lists.probe[1:])
    with pytest.raises(ProtocolError, match="probe count"):
        _build(small, lists=lists)


def test_unmated_probe_aborts_even_when_counts_are_adjusted_to_match(small):
    """The upward-failure case: an identity loses its mates, counts are 'fixed'."""
    victim = parse_label(small.lists.match[0])
    kept = tuple(k for k in small.lists.match if parse_label(k) != victim)
    lists = dataclasses.replace(small.lists, match=kept)
    expected = dataclasses.replace(small.counts, match=len(kept))
    with pytest.raises(ProtocolError, match="no gallery mate"):
        _build(small, lists=lists, expected=expected)


def test_gallery_only_identities_must_match_the_declared_count(small):
    """Real TinyFace has 6 gallery identities with no probe; the count is exact."""
    victim = parse_label(small.lists.probe[0])
    kept = tuple(k for k in small.lists.probe if parse_label(k) != victim)
    lists = dataclasses.replace(small.lists, probe=kept)
    expected = dataclasses.replace(small.counts, probe=len(kept), identities=small.counts.identities - 1)
    with pytest.raises(ProtocolError, match="no probe, expected 0"):
        _build(small, lists=lists, expected=expected)
    proto = _build(small, lists=lists, expected=dataclasses.replace(expected, gallery_only_identities=1))
    assert victim in proto.gallery_labels and victim not in proto.probe_labels


def test_synthetic_full_shape_has_the_real_gallery_only_identities():
    syn = make_synthetic(TINYFACE_EXPECTED, dim=4, seed=0)
    proto = _build(syn)
    probe_ids, match_ids = set(proto.probe_labels.tolist()), set(proto.gallery_labels[: proto.n_match].tolist())
    assert len(probe_ids) == 2563 and len(match_ids - probe_ids) == 6


def test_wrong_identity_count_aborts(small):
    with pytest.raises(ProtocolError, match="identity count"):
        _build(small, expected=dataclasses.replace(small.counts, identities=13))


def test_image_missing_from_embedding_bank_aborts(small):
    bank = [k for k in small.bank_keys if k != small.lists.match[3]] + ["Gallery_Match/999_1.jpg"]
    with pytest.raises(ProtocolError, match="no embedding-bank row"):
        _build(small, bank_keys=bank)


def test_train_test_identity_overlap_aborts(small):
    overlap = (parse_label(small.lists.probe[0]),) + small.train_identities
    with pytest.raises(ProtocolError, match="both train and test"):
        _build(small, train_identities=overlap)


def test_basename_stem_collision_aborts(small):
    """Same stem in two roles: the reference evaluator would mix up embeddings."""
    clash = small.lists.probe[0].replace("Probe/", "Gallery_Distractor/").replace(".jpg", ".png")
    lists = dataclasses.replace(small.lists, distractor=small.lists.distractor[:-1] + (clash,))
    with pytest.raises(ProtocolError, match="stem"):
        _build(small, lists=lists, bank_keys=small.bank_keys + [clash])


def test_label_equal_to_distractor_sentinel_aborts(small):
    bad = "Probe/-100_1.jpg"
    lists = dataclasses.replace(small.lists, probe=small.lists.probe[:-1] + (bad,))
    with pytest.raises(ProtocolError):
        _build(small, lists=lists, bank_keys=small.bank_keys + [bad])


def test_duplicate_bank_keys_abort(small):
    with pytest.raises(ProtocolError, match="duplicate"):
        _build(small, bank_keys=small.bank_keys + [small.bank_keys[0]])


def test_checks_survive_python_O():
    """Checks are raises, not asserts, so ``python -O`` cannot strip them."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "lrfr/eval/protocol.py").read_text()
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(src)))


# --- loading from a directory tree + .mat cross-check ------------------------


def _write_tree(root, probe, match, distractor):
    ts = root / "Testing_Set"
    for role, names in (("Probe", probe), ("Gallery_Match", match), ("Gallery_Distractor", distractor)):
        (ts / role).mkdir(parents=True)
        for n in names:
            (ts / role / n).write_bytes(b"")
    return ts


def _write_mat(path, field, names, id_field=None, ids=None):
    """A protocol .mat in the real layout: an (N,1) cell of names + (N,1) uint16 ids."""
    cell = np.empty((len(names), 1), dtype=object)
    for i, n in enumerate(names):
        cell[i, 0] = np.array([n])
    id_field = id_field or field.replace("_set", "_ids")
    ids = [parse_label(n) for n in names] if ids is None else ids
    scipy.io.savemat(str(path), {field: cell, id_field: np.array(ids, dtype=np.uint16).reshape(-1, 1)})


def test_load_tinyface_lists_cross_checks_mat(tmp_path):
    probe, match, distractor = ["1_1.jpg", "2_1.jpg"], ["1_2.jpg", "2_2.jpg"], ["x_1.jpg"]
    ts = _write_tree(tmp_path, probe, match, distractor)
    (ts / "Probe" / "notes.txt").write_text("ignored")
    _write_mat(ts / "probe_img_ID_pairs.mat", "probe_set", probe)
    _write_mat(ts / "gallery_match_img_ID_pairs.mat", "gallery_set", match)

    lists = load_tinyface_lists(ts)
    assert lists.probe == ("Probe/1_1.jpg", "Probe/2_1.jpg")
    assert lists.distractor == ("Gallery_Distractor/x_1.jpg",)
    expected = ProtocolCounts(probe=2, match=2, distractor=1, identities=2)
    proto = build_protocol(lists.keys(), lists, expected=expected)
    assert proto.score_shape == (2, 3)

    _write_mat(ts / "gallery_match_img_ID_pairs.mat", "gallery_set", match[:1])
    with pytest.raises(ProtocolError, match="disagree"):
        load_tinyface_lists(ts)

    _write_mat(ts / "gallery_match_img_ID_pairs.mat", "gallery_set", match, ids=[1, 1])
    with pytest.raises(ProtocolError, match="parsed label differs"):
        load_tinyface_lists(ts)


def test_load_tinyface_lists_missing_dir(tmp_path):
    with pytest.raises(ProtocolError, match="missing protocol directory"):
        load_tinyface_lists(tmp_path / "Testing_Set", check_mat=False)
