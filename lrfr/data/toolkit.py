"""The CVLface evaluation toolkit: fetch and INSPECT, before anything is extracted.

The toolkit (``facerec_val.zip``, ~13 GB, linked from
``mk-minchul/CVLface/cvlface/data_utils/recognition/eval_data/README_EVAL_TOOLKIT.md``)
holds the authors' own aligned copies of several benchmarks, TinyFace among
them. Scoring their aligned TinyFace with their checkpoint is the like-for-like
comparison with the published board, so it is the calibration reference arm.

It is a third-party archive, so it is handled as untrusted. Standard zip
encryption protects file CONTENTS but not the central directory, so names,
sizes, and the encryption method can all be read without the password.
:func:`list_archive` reports them, flagging executable-looking members and
unsafe paths, and that report is reviewed before :func:`extract_members`
(added once the listing is known) ever runs.

THE PASSWORD IS A SECRET. The toolkit's terms forbid redistributing it, and this
repository is public. It is read from a Colab secret at extraction time, and it
never appears in code, notebooks, configs, logs, or reports.

NOT PERSISTED TO DRIVE. At ~13 GB it would fill a free 15 GB Drive. The zip is
downloaded into the session; only the extracted TinyFace subset is kept.
"""

from __future__ import annotations

import os
import shutil
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from lrfr.data import acquire as _acquire
from lrfr.data.acquire import ArchiveError

__all__ = [
    "TOOLKIT_DRIVE_ID",
    "TOOLKIT_ZIP_NAME",
    "acquire_toolkit",
    "copy_local",
    "list_archive",
]

TOOLKIT_DRIVE_ID = "1oEvQdseNhcWdBh2X7l2bMK_BfBZX8JCZ"
TOOLKIT_ZIP_NAME = "facerec_val.zip"

#: Free disk required before downloading: the 13 GB zip plus room to extract a
#: subset of it.
_MIN_FREE_BYTES = 20 * 1024**3

#: Extensions that can carry executable code. A dataset of aligned images and
#: labels has no reason to contain any of them.
SUSPICIOUS_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe", ".dll", ".bat", ".cmd", ".com", ".ps1", ".vbs", ".js", ".jse", ".wsf",
        ".scr", ".msi", ".lnk", ".jar", ".sh", ".bash", ".py", ".pyc", ".so", ".dylib",
        ".app", ".apk", ".elf", ".bin", ".pkl", ".pickle", ".pt", ".pth", ".ipynb",
        ".html", ".htm", ".hta", ".docm", ".xlsm",
    }
)

#: Zip compression-method id for WinZip AES encryption.
_AES_METHOD = 99


def acquire_toolkit(data_root: Path, *, min_free_bytes: int = _MIN_FREE_BYTES) -> Path:
    """Download ``facerec_val.zip`` into ``data_root`` unless it is already there."""
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    dest = data_root / TOOLKIT_ZIP_NAME
    if dest.exists():
        return dest
    free = shutil.disk_usage(data_root).free
    if free < min_free_bytes:
        raise ArchiveError(
            f"only {free / 1024**3:.1f} GB free under {data_root}; the toolkit needs "
            f"~{min_free_bytes / 1024**3:.0f} GB"
        )
    # Through the module, not a by-name import, so the test suite's download
    # guard (which patches lrfr.data.acquire._download) covers this path too.
    _acquire._download(dest, TOOLKIT_DRIVE_ID)
    return dest


def _member_flags(info: zipfile.ZipInfo) -> tuple[bool, bool]:
    """(is_symlink, escapes_root) for one member, without extracting anything."""
    is_link = stat.S_ISLNK(info.external_attr >> 16)
    path = PurePosixPath(info.filename)
    escapes = path.is_absolute() or ".." in path.parts or info.filename.startswith("\\")
    return is_link, escapes


def list_archive(zip_path: Path, *, sample: int = 8) -> dict[str, Any]:
    """Everything the central directory says, with no password and no extraction.

    The report covers the archive's size, member counts, sizes per top-level and second-level directory, an extension
    histogram, the encryption method, every suspicious or unsafe member, and
    the TinyFace-related paths.
    """
    zip_path = Path(zip_path)
    if not zipfile.is_zipfile(zip_path):
        with open(zip_path, "rb") as fh:
            magic = fh.read(8).hex()
        return {"archive": str(zip_path), "archive_bytes": zip_path.stat().st_size,
                "is_zip": False, "magic_hex": magic}
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()

    files = [i for i in infos if not i.is_dir()]
    ext_counts = Counter(os.path.splitext(i.filename)[1].lower() or "<none>" for i in files)
    by_dir: dict[str, dict[str, int]] = defaultdict(lambda: {"files": 0, "bytes": 0})
    for i in files:
        parts = PurePosixPath(i.filename).parts
        key = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) > 1 else "<root>")
        by_dir[key]["files"] += 1
        by_dir[key]["bytes"] += i.file_size

    suspicious = [i.filename for i in files if os.path.splitext(i.filename)[1].lower() in SUSPICIOUS_EXTENSIONS]
    unsafe = [i.filename for i in infos if any(_member_flags(i))]
    encrypted = [i for i in files if i.flag_bits & 0x1]
    methods = Counter(
        "aes" if i.compress_type == _AES_METHOD else ("zipcrypto" if i.flag_bits & 0x1 else "none")
        for i in files
    )
    tiny = [i for i in files if "tinyface" in i.filename.lower()]
    tiny_dirs = Counter(str(PurePosixPath(i.filename).parent) for i in tiny)

    return {
        "archive": str(zip_path),
        "archive_bytes": zip_path.stat().st_size,
        "is_zip": True,
        "n_members": len(infos),
        "n_files": len(files),
        "uncompressed_bytes": sum(i.file_size for i in files),
        "encryption": dict(methods),
        "n_encrypted": len(encrypted),
        "extensions": dict(ext_counts.most_common()),
        "directories": dict(sorted(by_dir.items())),
        "suspicious_members": suspicious[:200],
        "n_suspicious": len(suspicious),
        "unsafe_members": unsafe[:200],
        "n_unsafe": len(unsafe),
        "tinyface": {
            "n_files": len(tiny),
            "bytes": sum(i.file_size for i in tiny),
            "directories": dict(tiny_dirs.most_common(40)),
            "sample": [i.filename for i in tiny[:sample]],
        },
        "sample": [i.filename for i in files[:sample]],
    }


def copy_local(src: Path, data_root: Path) -> Path:
    """Copy a hand-placed archive (e.g. from Drive) into the session, once."""
    dest = Path(data_root) / Path(src).name
    if not dest.exists() or dest.stat().st_size != Path(src).stat().st_size:
        _acquire._copy_atomic(Path(src), dest)
    return dest
