"""Phase 2 data path on a fake TinyFace tree: acquire, extract, manifest, cache."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from PIL import Image

from lrfr.data.acquire import ArchiveError, acquire_tinyface, describe_tree, extract_archive, show_text_files
from lrfr.data.cache import CacheError, ImageCache, build_cache, cache_stats
from lrfr.data.manifest import ROLE_TRAIN, build_manifest, inspect_protocol
from lrfr.eval.protocol import (
    DISTRACTOR_LABEL,
    ProtocolCounts,
    ProtocolError,
    build_protocol,
    load_tinyface_lists,
)

TEST_IDS = (1, 2, 3)
TRAIN_IDS = (10, 11)


def _img(path: Path, h: int, w: int, mode: str = "RGB", seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    if mode == "L":
        im = im.convert("L")
    im.save(path)


def _mat(path: Path, field: str, names: list[str]) -> None:
    """Real layout: (N,1) cell of names plus an (N,1) uint16 ``*_ids`` column."""
    cell = np.empty((len(names), 1), dtype=object)
    for i, n in enumerate(names):
        cell[i, 0] = np.array([n])
    ids = np.array([int(n.split("_")[0]) for n in names], dtype=np.uint16).reshape(-1, 1)
    scipy.io.savemat(str(path), {field: cell, field.replace("_set", "_ids"): ids})


def make_tree(root: Path) -> Path:
    """tinyface/{Testing_Set/{Probe,Gallery_Match,Gallery_Distractor},Training_Set}."""
    tf = root / "tinyface"
    ts = tf / "Testing_Set"
    probe, match = [], []
    for k, ident in enumerate(TEST_IDS):
        probe.append(f"{ident}_1.png")
        match += [f"{ident}_2.png", f"{ident}_3.png"]
    for j, name in enumerate(probe):
        _img(ts / "Probe" / name, 18 + j, 14, seed=j)
    for j, name in enumerate(match):
        _img(ts / "Gallery_Match" / name, 20, 16 + j, mode="L" if j == 0 else "RGB", seed=10 + j)
    for j in range(5):
        _img(ts / "Gallery_Distractor" / f"d_{j}.png", 12, 10, seed=20 + j)
    for ident in TRAIN_IDS:
        for n in range(3):
            _img(tf / "Training_Set" / f"{ident}_{n}.png", 24, 20, seed=30 + ident + n)
    _mat(ts / "probe_img_ID_pairs.mat", "probe_set", probe)
    _mat(ts / "gallery_match_img_ID_pairs.mat", "gallery_set", match)
    (tf / "readme.txt").write_text("evaluation code goes here")
    return root


def _zip(src: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w") as zf:
        for p in sorted(src.rglob("*")):
            zf.write(p, p.relative_to(src))
        zf.writestr("__MACOSX/tinyface/Testing_Set/Probe/._1_1.png", b"resource fork")
    return out


@pytest.fixture
def archive_bytes(tmp_path):
    tree = make_tree(tmp_path / "src")
    return _zip(tree, tmp_path / "tinyface.zip")


def test_acquire_from_persisted_copy_then_verify(tmp_path, archive_bytes, capsys):
    persist = tmp_path / "drive"
    persist.mkdir()
    (persist / "tinyface.zip").write_bytes(archive_bytes.read_bytes())

    first = acquire_tinyface(tmp_path / "data", persist_dir=persist, expected_sha256=None, min_bytes=1)
    assert first.source == "persist" and not first.verified
    assert "FIRST ACQUISITION" in capsys.readouterr().err

    again = acquire_tinyface(tmp_path / "data", persist_dir=persist, expected_sha256=first.sha256, min_bytes=1)
    assert again.source == "local" and again.verified

    with pytest.raises(ArchiveError, match="sha256"):
        acquire_tinyface(tmp_path / "data", expected_sha256="0" * 64, min_bytes=1)


def test_local_download_is_persisted(tmp_path, archive_bytes, monkeypatch):
    import lrfr.data.acquire as acq

    monkeypatch.setattr(acq, "_download", lambda dest, _id: dest.write_bytes(archive_bytes.read_bytes()))
    persist = tmp_path / "drive"
    a = acquire_tinyface(tmp_path / "data", persist_dir=persist, expected_sha256=None, min_bytes=1)
    assert a.source == "download"
    assert (persist / "tinyface.zip").read_bytes() == archive_bytes.read_bytes()


def test_interstitial_html_is_rejected(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "tinyface.zip").write_text("<html>Google Drive can't scan this file</html>")
    with pytest.raises(ArchiveError, match="interstitial"):
        acquire_tinyface(tmp_path / "data", expected_sha256=None)


def test_zip_slip_is_refused(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape.txt", "x")
    from lrfr.data.acquire import Archive

    archive = Archive(path=bad, sha256="f" * 64, size=bad.stat().st_size, source="local", verified=False)
    with pytest.raises(ArchiveError, match="escapes"):
        extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_end_to_end_manifest_cache_and_protocol(tmp_path, archive_bytes):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "tinyface.zip").write_bytes(archive_bytes.read_bytes())
    archive = acquire_tinyface(tmp_path / "data", persist_dir=None, expected_sha256=None, min_bytes=1)
    assert archive.source == "local"
    root = extract_archive(archive, tmp_path / "data" / "extracted")
    assert extract_archive(archive, root) == root  # second call is a no-op
    assert "Gallery_Distractor/" in describe_tree(root)
    assert "evaluation code goes here" in show_text_files(root)

    report = inspect_protocol(root)
    assert report["dirs"] == {
        "probe": 3, "match": 6, "distractor": 5, "identities": 3, "gallery_only_identities": 0
    }
    assert report["mat_matches_dirs"] is True
    assert "probe_set" in next(v for k, v in report["mat"].items() if k.endswith("probe_img_ID_pairs.mat"))
    assert set(report["differs_from_expected"]) == {
        "probe", "match", "distractor", "identities", "gallery_only_identities"
    }

    man = build_manifest(root)
    assert man.counts() == {"Probe": 3, "Gallery_Match": 6, "Gallery_Distractor": 5, ROLE_TRAIN: 6}
    assert man.train_identities() == set(TRAIN_IDS)
    assert all(r.label == DISTRACTOR_LABEL for r in man.rows if r.role == "Gallery_Distractor")
    assert man.keys()[0] == "Probe/1_1.png"

    # The harness accepts the manifest's keys and the directory lists as one protocol.
    lists = load_tinyface_lists(root / "tinyface" / "Testing_Set")
    assert lists == man.test_lists()
    proto = build_protocol(
        man.keys(), lists, expected=ProtocolCounts(probe=3, match=6, distractor=5, identities=3),
        train_identities=man.train_identities(),
    )
    assert proto.score_shape == (3, 11)

    cache = build_cache(man, tmp_path / "cache", workers=2, chunksize=4)
    assert len(cache) == len(man.rows)
    for i, r in enumerate(man.rows):
        with Image.open(man.root / r.relpath) as im:
            np.testing.assert_array_equal(cache[i], np.asarray(im.convert("RGB")))
    assert cache.meta["source_modes"] == {"RGB": 19, "L": 1}
    reloaded = ImageCache.load(tmp_path / "cache", expect_manifest_sha256=man.sha256())
    np.testing.assert_array_equal(reloaded[4], cache[4])
    stats = cache_stats(cache, man)
    assert stats["Gallery_Distractor"]["area_p50"] == 120.0

    # A corrupt image raises; it is never dropped.
    (root / man.rows[0].relpath).write_bytes(b"not an image")
    with pytest.raises(CacheError, match="none were dropped"):
        build_cache(man, tmp_path / "cache2", workers=1)


def test_manifest_rejects_train_test_overlap_and_stem_clash(tmp_path):
    root = make_tree(tmp_path)
    _img(root / "tinyface" / "Training_Set" / "1_9.png", 20, 20)
    with pytest.raises(ProtocolError, match="both train and test"):
        build_manifest(root)
    (root / "tinyface" / "Training_Set" / "1_9.png").unlink()

    _img(root / "tinyface" / "Training_Set" / "nested" / "10_0.png", 20, 20)
    with pytest.raises(ProtocolError, match="collision"):
        build_manifest(root)


def test_guard_blocks_real_downloads_in_tests(tmp_path):
    with pytest.raises(AssertionError, match="download the real dataset"):
        acquire_tinyface(tmp_path / "empty", expected_sha256=None, min_bytes=1)
