"""CVLface toolkit inspection: reads the central directory only, flags risks."""

from __future__ import annotations

import zipfile

import pytest

from lrfr.data.acquire import ArchiveError
from lrfr.data.toolkit import acquire_toolkit, list_archive


def _set_encrypted_flag(path):
    """Set the general-purpose 'encrypted' bit on every entry, in place.

    zipfile clears that bit when writing, so it is set in the raw headers: at
    offset 6 of each local header (PK\\x03\\x04) and offset 8 of each
    central-directory header (PK\\x01\\x02). Contents stay plaintext, which
    is enough to test detection from the central directory.
    """
    data = bytearray(path.read_bytes())
    for sig, off in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        i = data.find(sig)
        while i != -1:
            data[i + off] |= 0x1
            i = data.find(sig, i + 4)
    path.write_bytes(bytes(data))


def _zip(path, members, *, encrypt=False, link=None):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(zipfile.ZipInfo(name), data)
        if link:
            info = zipfile.ZipInfo(link)
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, "target")
    if encrypt:
        _set_encrypted_flag(path)
    return path


def test_listing_reports_layout_tinyface_and_encryption(tmp_path):
    z = _zip(tmp_path / "t.zip", {
        "facerec_val/tinyface_aligned/Probe/1_1.jpg": b"x" * 10,
        "facerec_val/tinyface_aligned/Gallery_Match/1_2.jpg": b"x" * 10,
        "facerec_val/lfw/0001.jpg": b"x" * 5,
        "facerec_val/lfw/labels.mat": b"m",
    }, encrypt=True)
    r = list_archive(z)
    assert r["n_files"] == 4 and r["uncompressed_bytes"] == 26
    assert r["encryption"] == {"zipcrypto": 4} and r["n_encrypted"] == 4
    assert r["extensions"] == {".jpg": 3, ".mat": 1}
    assert r["tinyface"]["n_files"] == 2
    assert set(r["tinyface"]["directories"]) == {
        "facerec_val/tinyface_aligned/Probe", "facerec_val/tinyface_aligned/Gallery_Match"
    }
    assert r["directories"]["facerec_val/lfw"] == {"files": 2, "bytes": 6}
    assert r["n_suspicious"] == 0 and r["n_unsafe"] == 0


def test_listing_flags_executables_traversal_and_symlinks(tmp_path):
    z = _zip(tmp_path / "t.zip", {
        "facerec_val/run.exe": b"MZ",
        "facerec_val/setup.py": b"import os",
        "../escape.jpg": b"x",
    }, link="facerec_val/link")
    r = list_archive(z)
    assert set(r["suspicious_members"]) == {"facerec_val/run.exe", "facerec_val/setup.py"}
    assert set(r["unsafe_members"]) == {"../escape.jpg", "facerec_val/link"}


def test_acquire_refuses_without_disk_space(tmp_path):
    with pytest.raises(ArchiveError, match="GB free"):
        acquire_toolkit(tmp_path, min_free_bytes=10**18)


def test_acquire_is_covered_by_the_download_guard(tmp_path):
    with pytest.raises(AssertionError, match="download the real dataset"):
        acquire_toolkit(tmp_path, min_free_bytes=0)
