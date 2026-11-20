"""The egress boundary holds, and a mirror failure degrades rather than aborts.

Every test drives a FAKE Hub client that records each call it receives. No
network is contacted and no repository is created anywhere in this module.

The most important tests here are the negative ones. The failure being guarded
against is a SILENT upload of licensed imagery, not a loud one, so they assert
on the call recorder -- "zero calls reached the client" -- rather than merely
on an exception having been raised.

There is no test of uploading imagery, because there is no image-upload path
to exercise and, per the decided coverage matrix, there must never be one.
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from lrfr.mirror import (
    MIRROR_TOKEN_ENV,
    HFHubStore,
    MirrorDegradedWarning,
    MirrorRefusedError,
    resolve_mirror,
)
from lrfr.storage import LOCAL_ONLY_KINDS, MIRRORABLE_KINDS, ArtifactKindError, LocalStore

REPO_ROOT = Path(__file__).resolve().parent.parent

REPO_ID = "someone/lrfr-runs"

#: Distinctive enough that any appearance in output is unambiguous.
SENTINEL_TOKEN = "hf_SENTINELtokenVALUE0123456789"


class FakeHub:
    """An ``HfApi``-shaped recorder that can fail on demand."""

    def __init__(self, *, private: bool = True) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.private = private
        self.raise_on: dict[str, BaseException] = {}
        #: When True, uploads return futures left RUNNING, as a real background
        #: upload would be; the test completes them from ``in_flight``.
        self.hold_uploads = False
        self.in_flight: list[Future] = []
        self.remote: dict[str, bytes] = {}

    def _record(self, name: str, **kwargs) -> None:
        self.calls.append((name, kwargs))
        if name in self.raise_on:
            raise self.raise_on[name]

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def create_repo(self, repo_id, *, private=None, exist_ok=False):
        self._record("create_repo", repo_id=repo_id, private=private, exist_ok=exist_ok)

    def repo_info(self, repo_id):
        self._record("repo_info", repo_id=repo_id)
        return SimpleNamespace(private=self.private)

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, commit_message=None, run_as_future=False):
        self._record(
            "upload_file",
            path_or_fileobj=path_or_fileobj,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            run_as_future=run_as_future,
        )
        future: Future = Future()
        if self.hold_uploads:
            future.set_running_or_notify_cancel()
            self.in_flight.append(future)
        else:
            self.remote[path_in_repo] = Path(path_or_fileobj).read_bytes()
            future.set_result(None)
        return future

    def file_exists(self, repo_id, filename):
        self._record("file_exists", repo_id=repo_id, filename=filename)
        return filename in self.remote

    def hf_hub_download(self, repo_id, filename, *, local_dir):
        self._record("hf_hub_download", repo_id=repo_id, filename=filename, local_dir=local_dir)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.remote[filename])
        return str(target)


class RecordingMirror:
    """A Mirror that records calls and does nothing else."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def mirror(self, key: str, *, kind: str) -> None:
        self.calls.append((key, kind))


def _write(store: LocalStore, key: str, kind: str, data: bytes = b"payload") -> Path:
    return store.put(key, kind=kind, write_fn=lambda fh: fh.write(data))


@pytest.fixture
def hub() -> FakeHub:
    return FakeHub()


@pytest.fixture
def mirrored(tmp_path: Path, hub: FakeHub, monkeypatch) -> tuple[LocalStore, HFHubStore]:
    monkeypatch.setenv(MIRROR_TOKEN_ENV, SENTINEL_TOKEN)
    local = LocalStore(tmp_path / "run-a")
    store = HFHubStore(local, REPO_ID, path_prefix="run-a", client=hub)
    local.mirror = store
    return local, store


# ---------------------------------------------------------------------------
# The egress boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(LOCAL_ONLY_KINDS))
def test_local_only_kind_reaches_zero_mirror_calls(tmp_path, kind) -> None:
    recorder = RecordingMirror()
    store = LocalStore(tmp_path, mirror=recorder)

    path = _write(store, f"artifact.{kind}", kind)

    assert path.read_bytes() == b"payload"
    assert recorder.calls == []


@pytest.mark.parametrize("kind", sorted(LOCAL_ONLY_KINDS))
def test_local_only_kind_reaches_zero_hub_calls_through_the_real_mirror(mirrored, hub, kind) -> None:
    local, _ = mirrored
    _write(local, f"artifact.{kind}", kind)
    assert hub.calls == []


def test_unknown_kind_raises_artifact_kind_error_and_writes_nothing(tmp_path) -> None:
    recorder = RecordingMirror()
    store = LocalStore(tmp_path / "store", mirror=recorder)

    with pytest.raises(ArtifactKindError):
        _write(store, "artifact.bin", "imagery-but-misspelled")

    assert not (tmp_path / "store").exists()
    assert recorder.calls == []


@pytest.mark.parametrize("kind", sorted(LOCAL_ONLY_KINDS) + ["unclassified"])
def test_direct_mirror_call_refuses_non_mirrorable_kind_without_network(mirrored, hub, kind) -> None:
    """The second, independent layer: a caller bypassing LocalStore still cannot egress."""
    local, store = mirrored
    (local.root).mkdir(parents=True, exist_ok=True)
    (local.root / "face.jpg").write_bytes(b"not really a face")

    with pytest.raises(ArtifactKindError):
        store.mirror("face.jpg", kind=kind)

    assert hub.calls == []


def test_mirrorable_kind_is_uploaded_under_the_run_prefix(mirrored, hub) -> None:
    local, store = mirrored
    _write(local, "last.pt", "checkpoint", b"weights")

    upload = next(kwargs for name, kwargs in hub.calls if name == "upload_file")
    assert upload["path_in_repo"] == "run-a/last.pt"
    assert upload["run_as_future"] is True
    assert hub.remote["run-a/last.pt"] == b"weights"
    assert store.drain() == []


def test_repo_is_created_private_and_verified_before_the_first_upload(mirrored, hub) -> None:
    local, _ = mirrored
    _write(local, "last.pt", "checkpoint")

    assert hub.names()[:3] == ["create_repo", "repo_info", "upload_file"]
    create = hub.calls[0][1]
    assert create["private"] is True and create["exist_ok"] is True


def test_public_repo_is_refused_before_any_upload(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(MIRROR_TOKEN_ENV, SENTINEL_TOKEN)
    hub = FakeHub(private=False)
    local = LocalStore(tmp_path)
    _write(local, "last.pt", "checkpoint")
    store = HFHubStore(local, REPO_ID, client=hub)

    with pytest.raises(MirrorRefusedError):
        store.verify()
    with pytest.raises(MirrorRefusedError):
        store.mirror("last.pt", kind="checkpoint")

    assert "upload_file" not in hub.names()


# ---------------------------------------------------------------------------
# The degradation contract, one behaviour per test
# ---------------------------------------------------------------------------


def test_failure_does_not_abort_and_put_returns_the_local_path(mirrored, hub) -> None:
    local, _ = mirrored
    hub.raise_on["upload_file"] = ConnectionError("hub unreachable")

    with pytest.warns(MirrorDegradedWarning):
        path = _write(local, "last.pt", "checkpoint", b"weights")

    assert path == local.get("last.pt")
    assert path.read_bytes() == b"weights"


def test_failure_emits_warning_and_returns_failed_status(mirrored, hub, capsys) -> None:
    local, store = mirrored
    (local.root).mkdir(parents=True)
    (local.root / "last.pt").write_bytes(b"weights")
    hub.raise_on["upload_file"] = ConnectionError("hub unreachable")

    with pytest.warns(MirrorDegradedWarning) as record:
        status = store.mirror("last.pt", kind="checkpoint")

    assert status.ok is False and status.attempted is True
    assert status.error and "ConnectionError" in status.error
    assert status.repo_id == REPO_ID
    assert any(issubclass(w.category, MirrorDegradedWarning) for w in record)
    assert "NOT backed up" in capsys.readouterr().err


def test_failure_is_recorded_in_pending(mirrored, hub) -> None:
    local, store = mirrored
    hub.raise_on["upload_file"] = ConnectionError("hub unreachable")

    with pytest.warns(MirrorDegradedWarning):
        _write(local, "last.pt", "checkpoint")

    [status] = store.pending()
    assert (status.key, status.kind, status.ok) == ("last.pt", "checkpoint", False)


def test_retry_pending_succeeds_once_the_hub_recovers(mirrored, hub) -> None:
    local, store = mirrored
    hub.raise_on["upload_file"] = ConnectionError("hub unreachable")
    with pytest.warns(MirrorDegradedWarning):
        _write(local, "last.pt", "checkpoint")

    del hub.raise_on["upload_file"]
    [retried] = store.retry_pending()

    assert retried.ok is True and retried.attempts == 2
    assert store.pending() == []
    assert "run-a/last.pt" in hub.remote


def test_next_checkpoint_retries_earlier_failures_without_being_asked(mirrored, hub) -> None:
    """The mirror is never disabled after a failure: the next put re-attempts it."""
    local, store = mirrored
    hub.raise_on["upload_file"] = ConnectionError("hub unreachable")
    with pytest.warns(MirrorDegradedWarning):
        _write(local, "results.json", "results")

    del hub.raise_on["upload_file"]
    _write(local, "last.pt", "checkpoint")

    assert store.pending() == []
    assert {"run-a/results.json", "run-a/last.pt"} <= set(hub.remote)


def test_background_upload_failure_is_reaped_into_pending(mirrored, hub) -> None:
    """An upload that fails AFTER dispatch still surfaces, loudly, as pending."""
    local, store = mirrored
    hub.hold_uploads = True
    _write(LocalStore(local.root), "last.pt", "checkpoint")  # no mirror on this store

    status = store.mirror("last.pt", kind="checkpoint")
    assert status.ok is True  # dispatched, outcome not yet known
    assert store.pending() == []

    [future] = hub.in_flight
    future.set_exception(TimeoutError("upload timed out"))

    with pytest.warns(MirrorDegradedWarning):
        [failed] = store.drain()
    assert failed.key == "last.pt" and "TimeoutError" in failed.error


def test_token_never_reaches_status_or_stderr(mirrored, hub, capsys) -> None:
    local, store = mirrored
    hub.raise_on["upload_file"] = PermissionError(
        f"401 Unauthorized for /api/models/{REPO_ID}?token={SENTINEL_TOKEN} "
        f"(Authorization: Bearer {SENTINEL_TOKEN[:20]})"
    )

    with pytest.warns(MirrorDegradedWarning) as record:
        _write(local, "last.pt", "checkpoint")

    [status] = store.pending()
    err = capsys.readouterr().err
    assert SENTINEL_TOKEN not in status.error and SENTINEL_TOKEN[:20] not in status.error
    assert SENTINEL_TOKEN not in err and SENTINEL_TOKEN[:20] not in err
    assert all(SENTINEL_TOKEN[:20] not in str(w.message) for w in record)
    assert SENTINEL_TOKEN not in repr(store)


# ---------------------------------------------------------------------------
# Resolution: disabled means exactly local-only
# ---------------------------------------------------------------------------


def test_disabled_mirror_resolves_to_none_and_put_is_local_only(base_cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(MIRROR_TOKEN_ENV, SENTINEL_TOKEN)
    assert base_cfg.storage.mirror_enabled is False

    plain = LocalStore(tmp_path / "plain")
    local = LocalStore(tmp_path / "mirrored")
    local.mirror = resolve_mirror(base_cfg, local, runs_root=tmp_path)

    assert local.mirror is None
    a = _write(plain, "last.pt", "checkpoint", b"same")
    b = _write(local, "last.pt", "checkpoint", b"same")
    assert a.read_bytes() == b.read_bytes()
    assert a.relative_to(plain.root) == b.relative_to(local.root)


def test_disabled_mirror_never_imports_the_hub_client() -> None:
    """Checked in a fresh interpreter: this process may already have imported it."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from lrfr.config import load_config; from lrfr.storage import LocalStore;"
        "from lrfr.mirror import resolve_mirror;"
        "cfg = load_config(sys.argv[1] + '/configs/base.yaml');"
        "assert resolve_mirror(cfg, LocalStore('unused'), runs_root='.') is None;"
        "assert 'huggingface_hub' not in sys.modules, 'client imported'"
    )
    subprocess.run([sys.executable, "-I", "-c", code, str(REPO_ROOT)], check=True)


@pytest.mark.parametrize(
    ("overrides", "token", "expected"),
    [
        (["storage.mirror_enabled=true"], SENTINEL_TOKEN, "hub_repo_id is unset"),
        (["storage.mirror_enabled=true", f"storage.hub_repo_id={REPO_ID}"], None, MIRROR_TOKEN_ENV),
    ],
)
def test_enabled_but_unconfigured_mirror_warns_and_runs_local_only(
    tmp_path, monkeypatch, capsys, overrides, token, expected
) -> None:
    from lrfr.config import load_config

    if token is None:
        monkeypatch.delenv(MIRROR_TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(MIRROR_TOKEN_ENV, token)
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml", overrides)

    assert resolve_mirror(cfg, LocalStore(tmp_path), runs_root=tmp_path) is None
    err = capsys.readouterr().err
    assert expected in err and "LOCAL-ONLY" in err


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def test_fetch_restores_a_mirrored_file_into_a_fresh_store(mirrored, hub, tmp_path, monkeypatch) -> None:
    local, store = mirrored
    _write(local, "last.pt", "checkpoint", b"weights")
    store.drain()

    fresh = LocalStore(tmp_path / "new-session" / "run-a")
    restored = HFHubStore(fresh, REPO_ID, path_prefix="run-a", client=hub)

    path = restored.fetch("last.pt")

    assert path == fresh.get("last.pt")
    assert path.read_bytes() == b"weights"


def test_fetch_returns_none_for_a_cold_start(mirrored) -> None:
    _, store = mirrored
    assert store.fetch("last.pt") is None


def test_fetch_error_raises_with_the_token_redacted(mirrored, hub) -> None:
    _, store = mirrored
    hub.raise_on["file_exists"] = ConnectionError(f"failed with token {SENTINEL_TOKEN}")

    with pytest.raises(RuntimeError) as excinfo:
        store.fetch("last.pt")

    assert SENTINEL_TOKEN not in str(excinfo.value)


def test_allowlist_is_imported_not_restated() -> None:
    import lrfr.mirror as mirror

    assert mirror.MIRRORABLE_KINDS is MIRRORABLE_KINDS
