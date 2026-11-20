"""Private HuggingFace Hub mirror: the off-critical-path half of the durability model.

``lrfr/storage.py`` writes every artifact locally and atomically, then hands the
key to an injected :class:`~lrfr.storage.Mirror`. This module supplies that
object. It does not edit, wrap, or re-implement the store: the seam, the kind
validation, and the egress allowlist all live there, and this module plugs in.

    local = LocalStore(env.runs_root / run_id)
    local.mirror = resolve_mirror(cfg, local)   # None -> local-only, unchanged

WHY THE HUB. It behaves identically on Colab and Kaggle, so persistence is a
thin path lookup rather than two host-specific code paths. Google Drive was
rejected for its FUSE mid-write truncation and anonymous-quota fragility;
Kaggle Datasets version on every save, which makes them a data source, not a
checkpoint sink. No adapter for either exists, deliberately.

EGRESS -- defence in depth on a one-way door
--------------------------------------------
``LocalStore.put`` only dispatches kinds in ``MIRRORABLE_KINDS``. :meth:`HFHubStore.mirror`
re-checks independently and raises ``ArtifactKindError`` before any network
call, so the guard holds even for a caller that reaches the mirror directly.
The frozensets are imported, never restated: widening them is a code change to
``lrfr/storage.py``, not to this file. Files are uploaded one at a time with an
explicit kind; folder upload is excluded because it cannot carry a kind.

The Hub calls that write or transfer are exactly three: ``create_repo``
(private, exist_ok), ``upload_file`` (as a non-blocking future), and
``hf_hub_download`` on resume. Everything else used is a read-only lookup.

DEGRADATION CONTRACT, in order
------------------------------
1. Never abort the run. Every client exception becomes a :class:`MirrorStatus`
   with ``ok`` False. Free-tier GPU time is the one resource that cannot be
   bought back.
2. Warn unmissably: a :class:`MirrorDegradedWarning` AND a plain stderr line.
   Silently believing you are backed up is the actual danger.
3. Record the failure. :meth:`HFHubStore.pending` exposes it for the per-run
   manifest.
4. Retry at the next checkpoint. Every later :meth:`HFHubStore.mirror` call
   re-attempts outstanding failures; the mirror is never disabled for the rest
   of the run.

The one failure that is NOT degraded is a public repository. That is a
misconfiguration with disclosure consequences, not a network blip, and it
raises :class:`MirrorRefusedError` rather than uploading.

THE TOKEN is read from the environment variable named by :data:`MIRROR_TOKEN_ENV`
-- populated from the hosted runtime's secret store -- and from nowhere else.
It is never a config field, never in a checkpoint, never printed, and is
redacted from every error string before that string is stored or shown:
client libraries routinely put request URLs or auth fragments into exception
messages.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from concurrent.futures import Future
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lrfr.storage import MIRRORABLE_KINDS, ArtifactKindError, LocalStore

__all__ = [
    "HFHubStore",
    "MIRROR_TOKEN_ENV",
    "MirrorDegradedWarning",
    "MirrorRefusedError",
    "MirrorStatus",
    "resolve_mirror",
]

#: The environment variable the mirror credential is read from. The NAME lives
#: in source; the VALUE only ever lives in the process environment.
MIRROR_TOKEN_ENV = "HF_TOKEN"

#: Replacement for any redacted credential fragment.
_REDACTED = "<redacted>"

#: Hub user-access-token shape. Redacted in addition to the exact token value,
#: so a token that is not the configured one -- or a truncated fragment of it
#: -- cannot leak through an exception message either.
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{8,}")


class MirrorDegradedWarning(UserWarning):
    """A mirror attempt failed; the artifact exists locally but is NOT backed up."""


class MirrorRefusedError(RuntimeError):
    """The target repository is not verifiably private. Nothing was uploaded."""


@dataclass(frozen=True)
class MirrorStatus:
    """Outcome of one mirror attempt.

    ``ok`` True means the upload was DISPATCHED. Uploads run as background
    futures, so a failure that surfaces later is reaped into :meth:`HFHubStore.pending`
    on the next mirror call or on :meth:`HFHubStore.drain`.
    """

    key: str
    kind: str
    attempted: bool
    ok: bool
    error: str | None
    attempts: int
    repo_id: str | None


class HFHubStore:
    """Mirror of a :class:`LocalStore` into a private Hub model repository.

    Args:
        local: The store whose files are mirrored. Keys resolve through it.
        repo_id: Target repository, e.g. ``"user/lrfr-runs"``.
        path_prefix: Directory inside the repository this store's keys land
            under. A checkpoint store is rooted at its run directory and uses
            bare keys like ``last.pt``; without a per-run prefix every run would
            overwrite every other run's ``last.pt``.
        token_env: Environment variable holding the token.
        client: An ``HfApi``-shaped object. Injected by tests; built lazily from
            ``huggingface_hub`` otherwise, so constructing this class performs
            no import and no network call.
    """

    def __init__(
        self,
        local: LocalStore,
        repo_id: str,
        *,
        path_prefix: str = "",
        token_env: str = MIRROR_TOKEN_ENV,
        client: Any | None = None,
    ) -> None:
        self.local = local
        self.repo_id = repo_id
        self.path_prefix = path_prefix.strip("/")
        self._token = os.environ.get(token_env) or None
        self._client = client
        self._verified = False
        self._attempts: dict[str, int] = {}
        self._failed: dict[str, MirrorStatus] = {}
        # One entry per key: a newer upload of the same key supersedes an older
        # one still in flight, because it carries newer content.
        self._in_flight: dict[str, tuple[str, Future]] = {}

    def __repr__(self) -> str:
        # Explicit, so the token can never appear via a default repr.
        return f"HFHubStore(repo_id={self.repo_id!r}, path_prefix={self.path_prefix!r})"

    # -- client and repository -------------------------------------------------

    def _api(self) -> Any:
        if self._client is None:
            from huggingface_hub import HfApi

            self._client = HfApi(token=self._token)
        return self._client

    def verify(self) -> None:
        """Create the repository if absent and confirm it is private.

        Idempotent. Called before the first upload; :func:`resolve_mirror` also
        calls it eagerly so a public repository stops the run before any GPU
        time is spent rather than at the first checkpoint.

        Raises:
            MirrorRefusedError: The repository does not report ``private=True``.
                ``create_repo(exist_ok=True)`` does not change the visibility of
                an existing repository, which is why the check is separate.
            Exception: Any client error (network, auth). Not caught here; the
                caller decides whether it degrades.
        """
        if self._verified:
            return
        api = self._api()
        api.create_repo(self.repo_id, private=True, exist_ok=True)
        info = api.repo_info(self.repo_id)
        if getattr(info, "private", None) is not True:
            raise MirrorRefusedError(
                f"refusing to mirror into {self.repo_id!r}: the Hub does not report it as "
                f"private. Make it private in the web console; this project never changes "
                f"repository visibility itself."
            )
        self._verified = True
        print(f"[lrfr.mirror] mirroring to PRIVATE repo {self.repo_id!r}", file=sys.stderr)

    # -- the Mirror protocol -----------------------------------------------------

    def _path_in_repo(self, key: str) -> str:
        return f"{self.path_prefix}/{key}" if self.path_prefix else key

    def _redact(self, text: str) -> str:
        if self._token:
            text = text.replace(self._token, _REDACTED)
        return _HF_TOKEN_RE.sub(_REDACTED, text)

    def _fail(self, key: str, kind: str, exc: BaseException) -> MirrorStatus:
        error = self._redact(f"{type(exc).__name__}: {exc}")
        status = MirrorStatus(
            key=key,
            kind=kind,
            attempted=True,
            ok=False,
            error=error,
            attempts=self._attempts.get(key, 0),
            repo_id=self.repo_id,
        )
        self._failed[key] = status
        message = (
            f"MIRROR FAILED for {key!r} (kind={kind}, attempt {status.attempts}): {error}. "
            f"Run continues LOCAL-ONLY -- this artifact is NOT backed up; it will be "
            f"retried at the next checkpoint."
        )
        warnings.warn(MirrorDegradedWarning(message), stacklevel=3)
        print(f"[lrfr.mirror] {message}", file=sys.stderr)
        return status

    def _attempt(self, key: str, kind: str) -> MirrorStatus:
        self._attempts[key] = self._attempts.get(key, 0) + 1
        try:
            self.verify()
            path = self.local.get(key)
            if not path.is_file():
                raise FileNotFoundError(f"local artifact {path} no longer exists")
            future = self._api().upload_file(
                path_or_fileobj=str(path),
                path_in_repo=self._path_in_repo(key),
                repo_id=self.repo_id,
                commit_message=f"mirror {kind}: {self._path_in_repo(key)}",
                run_as_future=True,
            )
        except MirrorRefusedError:
            raise
        except Exception as exc:
            return self._fail(key, kind, exc)

        self._in_flight[key] = (kind, future)
        self._failed.pop(key, None)
        return MirrorStatus(
            key=key,
            kind=kind,
            attempted=True,
            ok=True,
            error=None,
            attempts=self._attempts[key],
            repo_id=self.repo_id,
        )

    def _reap(self) -> None:
        """Move finished uploads that failed into the failure record."""
        for key, (kind, future) in list(self._in_flight.items()):
            if not future.done():
                continue
            del self._in_flight[key]
            exc = future.exception()
            if exc is not None:
                self._fail(key, kind, exc)

    def mirror(self, key: str, *, kind: str) -> MirrorStatus:
        """Dispatch ``key`` for upload, then retry any earlier failures.

        Raises:
            ArtifactKindError: ``kind`` is not in ``MIRRORABLE_KINDS``. Raised
                before any network call -- the second, independent layer of the
                egress guard.
            MirrorRefusedError: The repository is not private.
        """
        if kind not in MIRRORABLE_KINDS:
            raise ArtifactKindError(
                f"refusing to mirror {key!r}: kind {kind!r} is not in MIRRORABLE_KINDS "
                f"{sorted(MIRRORABLE_KINDS)}. Nothing was sent."
            )
        self._reap()
        status = self._attempt(key, kind)
        self.retry_pending(exclude=key)
        return status

    # -- failure record and retry ------------------------------------------------

    def pending(self) -> list[MirrorStatus]:
        """Failures not yet successfully re-dispatched, for the run manifest."""
        self._reap()
        return list(self._failed.values())

    def retry_pending(self, *, exclude: str | None = None) -> list[MirrorStatus]:
        """Re-attempt every recorded failure. Returns the new statuses."""
        self._reap()
        return [
            self._attempt(status.key, status.kind)
            for status in list(self._failed.values())
            if status.key != exclude
        ]

    def drain(self, timeout: float | None = None) -> list[MirrorStatus]:
        """Wait for in-flight uploads, then return what is still pending.

        Call at the end of a run: a session that exits with uploads in flight
        has not actually been backed up.
        """
        wait_futures([future for _, future in self._in_flight.values()], timeout=timeout)
        return self.pending()

    # -- resume ------------------------------------------------------------------

    def fetch(self, key: str) -> Path | None:
        """Download ``key`` into the local store, for resume on a fresh machine.

        Returns:
            The local path, or None when the repository has no such file -- a
            cold start, which is normal.

        Raises:
            RuntimeError: The lookup or download failed (token redacted). Raised
                rather than returning None: quietly cold-starting after a
                transient error would throw away a run's progress.
        """
        filename = self._path_in_repo(key)
        try:
            api = self._api()
            if not api.file_exists(self.repo_id, filename):
                return None
            downloaded = api.hf_hub_download(
                self.repo_id, filename, local_dir=str(self.local.root)
            )
        except Exception as exc:
            raise RuntimeError(
                f"could not fetch {filename!r} from {self.repo_id!r}: "
                + self._redact(f"{type(exc).__name__}: {exc}")
            ) from None

        target = self.local.get(key)
        downloaded = Path(downloaded)
        if downloaded.resolve() != target.resolve():
            # local_dir keeps the repo-relative layout, so a prefixed file lands
            # under <root>/<prefix>/. Move it to where the store resolves the key.
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(downloaded, target)
        return target


def resolve_mirror(cfg: Any, local: LocalStore, *, runs_root: Path | None = None) -> HFHubStore | None:
    """Build the mirror the config asks for, or None for local-only.

    Returns None -- and imports nothing from ``huggingface_hub`` -- when the
    mirror is disabled, no repository is named, or no token is present. The
    last two are warned about when the mirror IS enabled, because the user then
    believes they are backed up.

    Args:
        runs_root: Root that run directories live under; the store's path
            relative to it becomes the repository prefix. Defaults to the
            host-resolved runs root.

    Raises:
        MirrorRefusedError: The repository resolves as public.
    """
    storage = cfg.storage
    if not storage.mirror_enabled:
        return None

    missing = []
    if not storage.hub_repo_id:
        missing.append("storage.hub_repo_id is unset")
    if not os.environ.get(MIRROR_TOKEN_ENV):
        missing.append(f"${MIRROR_TOKEN_ENV} is not set (add it as a notebook secret)")
    if missing:
        print(
            "[lrfr.mirror] storage.mirror_enabled is true but "
            + " and ".join(missing)
            + ". Running LOCAL-ONLY -- nothing will be backed up.",
            file=sys.stderr,
        )
        return None

    if runs_root is None:
        from lrfr.env import resolve_env

        runs_root = resolve_env(runs_root=storage.runs_root).runs_root
    try:
        prefix = local.root.resolve().relative_to(Path(runs_root).resolve()).as_posix()
    except ValueError:
        prefix = local.root.name
    if prefix == ".":
        prefix = ""

    store = HFHubStore(local, str(storage.hub_repo_id), path_prefix=prefix)
    try:
        store.verify()
    except MirrorRefusedError:
        raise
    except Exception as exc:
        # Transient at startup: degrade, and verify again before the first upload.
        print(
            f"[lrfr.mirror] could not reach {storage.hub_repo_id!r} at startup "
            f"({store._redact(f'{type(exc).__name__}: {exc}')}); will retry at the "
            f"first checkpoint.",
            file=sys.stderr,
        )
    return store
