"""Storage interface, atomic local writer, egress allowlist, and the mirror seam.

PLACEMENT. This module sits at the package root, NOT under ``lrfr/train/``.
Both sides of the codebase need it -- ``embeddings`` and ``results`` are
mirrorable artifact kinds produced on the eval side -- while ``lrfr.eval`` is
forbidden from importing ``lrfr.train``. Under ``train/`` the eval side would
have to either trip that boundary or bypass the adapter, and bypassing it
forfeits BOTH guarantees this module exists to provide: the atomic write and
the egress allowlist. At package root it is importable from either side with no
boundary crossing.

DURABILITY MODEL. Local-first: artifacts are written locally with an atomic
sequence, and only then mirrored. The local write is on the critical path; the
mirror is not. Writing straight to a remote or to a network mount is what makes
a mid-write kill produce a truncated, unloadable artifact -- and free-tier
sessions are preempted as a matter of course, so that is the normal case rather
than an edge case.

EGRESS ALLOWLIST -- a one-way door
----------------------------------
Face imagery never leaves this machine. TinyFace and QMUL-SurvFace are released
under research-only, no-redistribution licenses, and once licensed imagery has
been uploaded to a third-party host it cannot be un-published in any meaningful
sense; the project's license-compliance claim would stop being truthfully
assertable from that moment on.

The allowlist is therefore a MODULE CONSTANT IN SOURCE, deliberately not a
config value. A config-driven allowlist can be widened by a YAML edit, and a
permissive default is not recoverable. Widening these sets must cost a code
change and a review. This is also why no egress list appears in ``lrfr/config.py``
or ``configs/base.yaml``: the absence there is structural, not an oversight.

``embeddings`` IS mirrorable. Confirmed at a blocking human decision gate before
this module was written. Embeddings are derived 512-dimensional feature vectors
that cannot meaningfully reconstruct a face, and mirroring them is precisely what
lets later analysis re-run on CPU in a fresh session with zero GPU quota. The
accepted cost is that the project's ethics note must state that embeddings are
mirrored.

An unrecognised kind raises rather than defaulting to either list. Defaulting to
mirrorable would leak; defaulting to local-only would silently drop artifacts a
caller believed were backed up. Refusing is the only safe third option.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable

__all__ = [
    "ArtifactKindError",
    "LOCAL_ONLY_KINDS",
    "LocalStore",
    "MIRRORABLE_KINDS",
    "Mirror",
    "Store",
    "atomic_write",
    "known_kinds",
]

#: Artifact kinds permitted to leave this machine. See the module docstring.
MIRRORABLE_KINDS: frozenset[str] = frozenset({"checkpoint", "embeddings", "results", "manifest"})

#: Artifact kinds that must never leave this machine. Licensed imagery and
#: anything derived from it closely enough to reconstruct it.
LOCAL_ONLY_KINDS: frozenset[str] = frozenset({"raw", "cache", "images"})


class ArtifactKindError(ValueError):
    """An artifact kind was supplied that is on neither the mirrorable nor the local-only list."""


def known_kinds() -> frozenset[str]:
    """Every recognised artifact kind."""
    return MIRRORABLE_KINDS | LOCAL_ONLY_KINDS


def atomic_write(target: Path, write_fn: Callable[[BinaryIO], None]) -> Path:
    """Write ``target`` atomically: temp -> flush -> fsync -> replace.

    The temporary file is created in the SAME DIRECTORY as ``target``. That is
    not tidiness: ``os.replace`` is only an atomic rename within one filesystem.
    A temp file in the system temp dir is usually on a different filesystem, so
    the "rename" degrades to a copy, and a copy can be observed half-finished --
    which is the exact failure this function exists to make impossible.

    ``flush()`` then ``os.fsync()`` before the replace ensures the bytes are on
    the device before the name points at them. Without the fsync a crash can
    leave the new name pointing at a file whose contents were never persisted:
    a zero-length or truncated artifact under a name that claims to be complete.
    The containing directory is fsynced afterwards so the rename itself survives.

    On ANY exception the temporary file is removed and ``target`` is left exactly
    as it was. A failed write never damages the previous good artifact.

    Returns:
        The path written (``target``).
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)

    try:
        with os.fdopen(fd, "wb") as handle:
            write_fn(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        # BaseException, not Exception: a KeyboardInterrupt or a preemption
        # signal mid-write is the motivating scenario, not a hypothetical.
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    _fsync_dir(target.parent)
    return target


def _fsync_dir(directory: Path) -> None:
    """Persist a directory entry so the rename survives a crash. Best effort."""
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        os.fsync(dir_fd)
    except OSError:  # pragma: no cover - some filesystems disallow this
        pass
    finally:
        os.close(dir_fd)


@runtime_checkable
class Store(Protocol):
    """Three verbs. Callers never mention a host, a mount, or a remote."""

    def put(self, key: str, *, kind: str, write_fn: Callable[[BinaryIO], None]) -> Path: ...

    def get(self, key: str) -> Path: ...

    def exists(self, key: str) -> bool: ...


@runtime_checkable
class Mirror(Protocol):
    """The off-critical-path durability seam.

    Nothing in this phase's first wave implements this. The parameter and the
    guarded dispatch exist here so the egress decision is made once, in the
    spine, rather than in whichever module later grows a mirror.
    """

    def mirror(self, key: str, *, kind: str) -> object: ...


class LocalStore:
    """Atomic local storage rooted at a directory, with an optional mirror.

    Args:
        root: Directory all keys resolve under.
        mirror: Optional durability mirror. When absent -- every call site in
            this phase's first wave -- the dispatch in :meth:`put` is a no-op.
    """

    def __init__(self, root: Path, *, mirror: Mirror | None = None) -> None:
        self.root = Path(root)
        self.mirror = mirror

    def _resolve(self, key: str) -> Path:
        return self.root / key

    def put(self, key: str, *, kind: str, write_fn: Callable[[BinaryIO], None]) -> Path:
        """Write ``key`` atomically, then dispatch to the mirror if eligible.

        The kind is validated BEFORE any bytes are written, so a rejected kind
        leaves no partial file and no directory behind.

        Args:
            key: Path relative to the store root.
            kind: Artifact kind. Keyword-only and required -- there is no
                default, because a default is precisely how an unclassified
                artifact would acquire egress rights by accident.
            write_fn: Receives an open binary handle.

        Raises:
            ArtifactKindError: ``kind`` is on neither list.
        """
        if kind not in known_kinds():
            raise ArtifactKindError(
                f"unknown artifact kind {kind!r}; expected one of "
                f"{sorted(known_kinds())}. Kinds are an explicit allowlist: a "
                f"new kind must be classified as mirrorable or local-only in "
                f"lrfr/storage.py before it can be written."
            )

        target = atomic_write(self._resolve(key), write_fn)

        # Dispatch LAST, and only after the local write has completed. The local
        # artifact is authoritative; the mirror is a copy of something that
        # already exists on disk.
        self._maybe_mirror(key, kind=kind)
        return target

    def _maybe_mirror(self, key: str, *, kind: str) -> None:
        """Guarded egress. Both conditions must hold; neither has a default."""
        if self.mirror is None or kind not in MIRRORABLE_KINDS:
            return
        try:
            self.mirror.mirror(key, kind=kind)
        except Exception as exc:
            # Degrade to local-only and say so loudly. A transient mirror
            # failure must never abort the run -- free-tier GPU time is the one
            # resource that cannot be bought back -- but it must never be
            # swallowed either, because silently believing you are backed up is
            # the actual danger. Manifest recording and retry-at-next-checkpoint
            # belong to the mirror implementation, not to this seam.
            print(
                f"[lrfr.storage] MIRROR FAILED for {key!r} (kind={kind}): "
                f"{type(exc).__name__}: {exc}. Run continues LOCAL-ONLY -- this "
                f"artifact is NOT backed up.",
                file=sys.stderr,
            )

    def get(self, key: str) -> Path:
        """Resolve ``key`` to a path. Does not assert existence; see :meth:`exists`."""
        return self._resolve(key)

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()
