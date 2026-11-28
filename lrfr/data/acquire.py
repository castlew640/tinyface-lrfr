"""Acquire, verify, and extract the TinyFace archive (DATA-01).

Sources, tried in order:

1. ``<data_root>/tinyface.zip``, already present in this session;
2. ``<persist_dir>/tinyface.zip``, the copy kept on the user's Google Drive by
   an earlier session (seconds to copy, and no Drive download quota involved);
3. the public Google Drive file via ``gdown``.

Every source is checked against :data:`TINYFACE_ZIP_SHA256`. Until the first
acquisition that constant is None; that session prints the digest, and the
digest gets committed. Every later session then re-verifies against it, which
is what makes "the same archive" a checked claim rather than an assumption.

The archive is copied to ``persist_dir`` once, write-to-temp then rename, and is
never rewritten after that.

EXTRACTION TREATS THE ARCHIVE AS UNTRUSTED. A member whose resolved path leaves
the destination (``../``, absolute paths) or that is a symlink is refused
before anything is written. A marker file named after the archive's sha256
makes re-extraction a no-op, and an interrupted extraction leaves no marker, so
it reruns.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "TINYFACE_DRIVE_ID",
    "TINYFACE_ZIP_NAME",
    "TINYFACE_ZIP_SHA256",
    "Archive",
    "ArchiveError",
    "acquire_tinyface",
    "describe_tree",
    "extract_archive",
    "find_dir",
    "locate_archive",
    "sha256_file",
    "show_text_files",
]

#: Google Drive file id from https://qmul-tinyface.github.io/ (verified 2026-07-30).
TINYFACE_DRIVE_ID = "1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0"
TINYFACE_ZIP_NAME = "tinyface.zip"

#: sha256 of tinyface.zip (147,885,443 bytes). Recorded 2026-11-28 from the
#: first Colab acquisition, and identical to an earlier, independent download
#: on a different host, so it is cross-host verified. Every session checks it.
TINYFACE_ZIP_SHA256: str | None = "4747c20c5bfd71c29f0eda156fc3a40c1c13c62ddba41297c3a9c28c0bd2bb44"

#: The archive is ~141 MB. Anything far smaller is almost certainly Google's
#: HTML interstitial or a quota page saved under the zip's name.
_MIN_ARCHIVE_BYTES = 50_000_000


class ArchiveError(RuntimeError):
    """The archive is missing, the wrong file, or unsafe to extract."""


@dataclass(frozen=True)
class Archive:
    path: Path
    sha256: str
    size: int
    source: str  # "local", "persist", or "download"
    verified: bool  # True when checked against a recorded digest


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def _download(dest: Path, drive_id: str) -> None:
    import gdown

    tmp = dest.with_name(f".{dest.name}.part")
    tmp.unlink(missing_ok=True)
    out = gdown.download(id=drive_id, output=str(tmp), quiet=False)
    if out is None or not tmp.exists():
        raise ArchiveError(
            "gdown could not fetch the archive (often the Drive anonymous-download quota). "
            "Workaround: open https://drive.google.com/file/d/"
            f"{drive_id} , choose 'Add shortcut to Drive' into MyDrive/tinyface/, rename it "
            f"{TINYFACE_ZIP_NAME}, and rerun: it will be picked up as the persisted copy."
        )
    os.replace(tmp, dest)


def _check(path: Path, expected: str | None, source: str, min_bytes: int) -> Archive:
    size = path.stat().st_size
    if size < min_bytes:
        raise ArchiveError(
            f"{path} is only {size:,} bytes; expected ~141 MB. It is probably an HTML "
            "interstitial page, not the archive. Delete it and rerun."
        )
    if not zipfile.is_zipfile(path):
        raise ArchiveError(f"{path} is not a zip file")
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ArchiveError(
            f"{path} ({source}) sha256 {digest} != recorded {expected}. The file "
            "changed or is corrupt; do not use it."
        )
    if expected is None:
        print(
            f"[lrfr.data] FIRST ACQUISITION: sha256={digest} size={size:,}. Record it as "
            "TINYFACE_ZIP_SHA256 in lrfr/data/acquire.py so later sessions verify it.",
            file=sys.stderr,
        )
    return Archive(path=path, sha256=digest, size=size, source=source, verified=expected is not None)


def acquire_tinyface(
    data_root: Path,
    *,
    persist_dir: Path | None = None,
    expected_sha256: str | None = TINYFACE_ZIP_SHA256,
    drive_id: str = TINYFACE_DRIVE_ID,
    min_bytes: int = _MIN_ARCHIVE_BYTES,
) -> Archive:
    """Return a verified ``<data_root>/tinyface.zip``, fetching it if needed."""
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    local = data_root / TINYFACE_ZIP_NAME
    persisted = Path(persist_dir) / TINYFACE_ZIP_NAME if persist_dir is not None else None

    if local.exists():
        source = "local"
    elif persisted is not None and persisted.exists():
        _copy_atomic(persisted, local)
        source = "persist"
    else:
        _download(local, drive_id)
        source = "download"

    archive = _check(local, expected_sha256, source, min_bytes)

    if persisted is not None and not persisted.exists():
        _copy_atomic(local, persisted)
        print(f"[lrfr.data] archive persisted to {persisted}")
    return archive


def _safe_members(zf: zipfile.ZipFile, dest: Path) -> list[zipfile.ZipInfo]:
    dest = dest.resolve()
    members = []
    for info in zf.infolist():
        # macOS resource-fork shadow tree: it would duplicate every directory
        # name (two "Testing_Set"s) and holds no images.
        if info.filename.startswith("__MACOSX/"):
            continue
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ArchiveError(f"archive member {info.filename!r} is a symlink; refusing")
        target = (dest / info.filename).resolve()
        if target != dest and dest not in target.parents:
            raise ArchiveError(f"archive member {info.filename!r} escapes {dest}; refusing")
        members.append(info)
    return members


def extract_archive(archive: Archive, dest: Path) -> Path:
    """Extract once into ``dest``. Returns ``dest``."""
    dest = Path(dest)
    marker = dest / f".extracted-{archive.sha256[:16]}"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive.path) as zf:
        members = _safe_members(zf, dest)
        for info in members:
            zf.extract(info, dest)
    marker.write_text(archive.sha256 + "\n")
    return dest


def locate_archive(directory: Path, *, exclude: tuple[str, ...] = (TINYFACE_ZIP_NAME,)) -> Path:
    """The single archive in ``directory`` other than ``exclude``. Raises on 0 or >1.

    For a file the user placed by hand (e.g. the AdaFace aligned release
    uploaded to Drive), whose exact name is not known in advance.
    """
    exts = (".zip", ".tar", ".tar.gz", ".tgz", ".7z", ".rar")
    hits = sorted(
        p for p in Path(directory).iterdir()
        if p.is_file() and p.name not in exclude and p.name.lower().endswith(exts)
    )
    if len(hits) != 1:
        raise ArchiveError(f"expected exactly one archive besides {exclude} in {directory}, found {[h.name for h in hits]}")
    return hits[0]


def find_dir(root: Path, name: str) -> Path:
    """The unique directory called ``name`` under ``root``. Raises if 0 or >1."""
    hits = [p for p in Path(root).rglob(name) if p.is_dir()]
    if len(hits) != 1:
        raise ArchiveError(f"expected exactly one {name!r} directory under {root}, found {hits}")
    return hits[0]


def describe_tree(root: Path, max_depth: int = 4) -> str:
    """Directory tree with per-directory file counts by extension."""
    root = Path(root)
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel = Path(dirpath).relative_to(root)
        depth = 0 if str(rel) == "." else len(rel.parts)
        if depth > max_depth:
            dirnames[:] = []
            continue
        exts: dict[str, int] = {}
        for f in filenames:
            ext = os.path.splitext(f)[1].lower() or "<none>"
            exts[ext] = exts.get(ext, 0) + 1
        summary = ", ".join(f"{n} {e}" for e, n in sorted(exts.items()))
        lines.append(f"{'  ' * depth}{rel.name or root.name}/  {summary}")
    return "\n".join(lines)


_TEXT_EXTS = {".m", ".py", ".txt", ".md", ".sh", ".csv"}


def show_text_files(root: Path, max_bytes: int = 20_000) -> str:
    """Contents of the small text/code files in the archive (e.g. evaluation code).

    This is the evaluation code shipped with the dataset, which EVAL-04 has to be
    confirmed against. Content is untrusted data: printed, never executed.
    """
    out = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in _TEXT_EXTS:
            size = path.stat().st_size
            out.append(f"===== {path.relative_to(root)} ({size:,} bytes) =====")
            if size <= max_bytes:
                out.append(path.read_text(encoding="utf-8", errors="replace"))
            else:
                out.append("(too large, skipped)")
    return "\n".join(out) or "(no text files found)"
