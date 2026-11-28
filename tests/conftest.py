"""Shared pytest fixtures.

Both fixtures here are consumed by later plans in this phase, so their shapes
are a contract rather than local convenience.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    # Match how notebooks and scripts import the package: prepend the repo root
    # rather than installing it. There is deliberately no editable install in
    # this project, so tests must resolve `lrfr` the same way every other
    # client does -- otherwise the tests would exercise an import path nothing
    # else uses.
    sys.path.insert(0, str(REPO_ROOT))

from lrfr.config import load_config  # noqa: E402
from lrfr.storage import LocalStore  # noqa: E402

#: Fixed seed for fixture-built configs, so a test's config_hash is stable.
FIXTURE_SEED = 1337


@pytest.fixture
def tmp_store(tmp_path: Path) -> LocalStore:
    """A LocalStore rooted at a per-test temporary directory.

    No mirror is injected, so the egress dispatch is inert: tests exercise the
    local atomic write without any possibility of a real upload.
    """
    return LocalStore(tmp_path)


@pytest.fixture
def base_cfg():
    """The resolved base config with a fixed seed.

    Seed is pinned via a dotlist override rather than by editing the YAML, which
    is the same resolution path a notebook or script uses.
    """
    return load_config(REPO_ROOT / "configs" / "base.yaml", [f"seed={FIXTURE_SEED}"])


@pytest.fixture(autouse=True)
def _no_dataset_download(monkeypatch):
    """No test may download the dataset. Tests run where the data must not go.

    TinyFace is licensed imagery, and the test machine is not a place the
    project puts it. Any path that falls through to a real download fails
    instead. Tests that need a download stand-in patch ``_download`` themselves,
    which overrides this.
    """
    import lrfr.data.acquire as acquire

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to download the real dataset")

    monkeypatch.setattr(acquire, "_download", refuse)
