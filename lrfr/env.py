"""Host detection, persistent-path resolution, and preinstalled-version assertion.

Detect once, resolve paths once, never re-detect at call sites. Everything
downstream asks the :class:`Env` object; no caller anywhere builds a host path
itself. The hosted-runtime root literals appear in this module and nowhere else
in the codebase -- that containment is asserted by a grep in the plan's
acceptance criteria.

HOST PRECEDENCE (deterministic, and the order matters)
------------------------------------------------------
The Kaggle signal is checked BEFORE the Colab signal. Kaggle's runtime image is
now built ``FROM`` the Colab image, so a Kaggle session can plausibly carry
Colab-shaped markers; the Kaggle marker is therefore the more specific evidence
and wins. Anything else resolves to ``local``. Checking Colab first would
misclassify Kaggle sessions as Colab as the images converge further.

This module is a thin path lookup rather than two divergent code paths, because
the durable store is host-independent. There is deliberately no Google Drive
mount branch: Drive was rejected on its FUSE mid-write truncation failure mode
and anonymous-quota fragility.

VERSION ENFORCEMENT IS HOST-SCOPED
----------------------------------
On ``colab`` or ``kaggle`` a version mismatch RAISES :class:`EnvVersionError`,
naming the expected spec and the actual value. Those runtimes ship a
torch/torchvision/CUDA pairing that must be asserted and never reinstalled, so
drift there invalidates any reproducibility claim and must stop the run rather
than warn and continue.

On ``local`` a mismatch is recorded on the returned :class:`Env` and printed to
stderr, and ``strict_versions`` is False. The local box is a test runner, not
the machine results are claimed on. This asymmetry is what makes the honesty
convention enforceable: the strict claim is asserted exactly where it holds.

Relatedly -- PyTorch guarantees no reproducibility across releases, platforms,
or CPU-to-GPU. Every :class:`Env` therefore records GPU model, driver, CUDA, and
torch version so a result can be scoped to the machine that produced it. The
claim this project may make is "reproducible on <recorded host/GPU/torch>",
never a bare "reproducible".
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import scipy
import torch
import torchvision

__all__ = [
    "Env",
    "EnvVersionError",
    "EXPECTED_VERSIONS",
    "detect_host",
    "resolve_env",
    "colab_drive_dir",
    "offer_download",
    "HOST_COLAB",
    "HOST_KAGGLE",
    "HOST_LOCAL",
    "HOSTED_HOSTS",
]

HOST_COLAB = "colab"
HOST_KAGGLE = "kaggle"
HOST_LOCAL = "local"

#: Hosts on which version drift is fatal rather than merely recorded.
HOSTED_HOSTS: frozenset[str] = frozenset({HOST_COLAB, HOST_KAGGLE})

#: Writable root per hosted runtime. These two literals are the ONLY
#: hosted-runtime paths in the codebase; every caller receives a resolved path.
_HOSTED_LOCAL_ROOTS: dict[str, str] = {
    HOST_COLAB: "/content",
    HOST_KAGGLE: "/kaggle/working",
}

#: Expected preinstalled versions on the hosted runtimes. These are asserted,
#: never installed. Specs, not bare versions: numpy tracks the 2.x series and
#: scipy needs a floor rather than an exact pin.
#:
#: Updated 2026-11-28 from torch 2.10.0 / torchvision 0.25.0 / scipy>=1.18 when
#: Colab moved to Python 3.13 with torch 2.14.1, torchvision 0.29.1, and scipy
#: 1.16.3 (googlecolab/backend-info pip-freeze.txt, 2026-11-20). Changing these
#: is a deliberate, reviewed edit: every result is scoped to the versions here.
EXPECTED_VERSIONS: dict[str, str] = {
    "torch": "==2.14.1",
    "torchvision": "==0.29.1",
    "numpy": "==2.*",
    "scipy": ">=1.16",
}


#: Where Colab mounts Google Drive. DATA SOURCE ONLY: the write-once, sha256-
#: verified TinyFace archive is kept here so a new session can skip the
#: download. Checkpoints, embeddings, and results never go to Drive (FUSE
#: mid-write truncation); they use LocalStore plus the Hub mirror.
_COLAB_DRIVE_MOUNT = "/content/drive"


def colab_drive_dir(subdir: str = "tinyface") -> Path | None:
    """Mount Google Drive on Colab and return ``MyDrive/<subdir>``, else None.

    Interactive on first call (Colab asks for authorisation). On any other host
    this returns None and the caller downloads instead.
    """
    if detect_host() != HOST_COLAB:
        return None
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount(_COLAB_DRIVE_MOUNT)
    target = Path(_COLAB_DRIVE_MOUNT) / "MyDrive" / subdir
    target.mkdir(parents=True, exist_ok=True)
    return target


def offer_download(path: Path) -> None:
    """Trigger a browser download of ``path`` on Colab, otherwise print its location."""
    if detect_host() == HOST_COLAB:
        from google.colab import files  # type: ignore[import-not-found]

        files.download(str(path))
    else:
        print(f"[lrfr.env] file is at {path}")


class EnvVersionError(RuntimeError):
    """A hosted runtime's numeric stack does not match EXPECTED_VERSIONS."""


def _release(version: str) -> tuple[int, ...]:
    """Numeric release tuple from a version string.

    Drops the local-version segment (``2.13.0+cpu`` -> ``(2, 13, 0)``) and stops
    at the first non-numeric component so pre-release suffixes like ``1.18.0rc1``
    compare on their release part.
    """
    core = version.split("+", 1)[0]
    parts: list[int] = []
    for chunk in core.split("."):
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _pad(release: tuple[int, ...], length: int) -> tuple[int, ...]:
    return release + (0,) * (length - len(release))


def _satisfies(actual: str, spec: str) -> bool:
    """Whether ``actual`` satisfies ``spec`` (``>=X.Y``, ``==X.Y.Z``, ``==X.*``)."""
    spec = spec.strip()
    if spec.startswith(">="):
        want = _release(spec[2:])
        got = _release(actual)
        width = max(len(want), len(got))
        return _pad(got, width) >= _pad(want, width)
    if spec.startswith("=="):
        wanted = spec[2:].strip()
        if wanted.endswith(".*"):
            prefix = _release(wanted[:-2])
            return _release(actual)[: len(prefix)] == prefix
        return _release(actual) == _release(wanted)
    raise ValueError(f"unsupported version spec: {spec!r}")


def _find_repo_root() -> Path:
    """Walk upward from this file for the directory holding ``pyproject.toml``.

    Falls back to the package's parent, which is correct for the in-repo layout
    this project uses (notebooks put the repo root on ``sys.path`` rather than
    installing the package).
    """
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return here.parent.parent


def detect_host() -> str:
    """Return ``"kaggle"``, ``"colab"``, or ``"local"``.

    Kaggle is tested first; see the module docstring for why the order is
    load-bearing rather than incidental.
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return HOST_KAGGLE
    if "google.colab" in sys.modules:
        return HOST_COLAB
    return HOST_LOCAL


@dataclass(frozen=True)
class Env:
    """Resolved runtime facts. Frozen: resolve once, pass it around."""

    host: str
    repo_root: Path
    local_root: Path
    runs_root: Path
    device: str
    gpu_name: str | None
    driver_version: str | None
    cuda_version: str | None
    python_version: str
    torch_version: str
    torchvision_version: str
    numpy_version: str
    scipy_version: str
    strict_versions: bool
    #: Human-readable "<pkg>: expected <spec>, found <actual>" lines. Always
    #: empty when ``strict_versions`` is True, because a mismatch would have
    #: raised. Populated on ``local``, where drift is recorded rather than fatal.
    version_mismatches: tuple[str, ...] = field(default=())

    @property
    def observed_versions(self) -> dict[str, str]:
        """The four asserted versions, keyed as in :data:`EXPECTED_VERSIONS`."""
        return {
            "torch": self.torch_version,
            "torchvision": self.torchvision_version,
            "numpy": self.numpy_version,
            "scipy": self.scipy_version,
        }


def _gpu_facts() -> tuple[str, str | None, str | None, str | None]:
    """(device, gpu_name, driver_version, cuda_version) -- all guarded."""
    if not torch.cuda.is_available():
        return "cpu", None, None, None

    try:
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover - depends on live CUDA
        gpu_name = None

    driver_version = None
    try:
        raw = torch._C._cuda_getDriverVersion()  # type: ignore[attr-defined]
        driver_version = f"{raw // 1000}.{(raw % 1000) // 10}"
    except Exception:  # pragma: no cover - private API, best effort only
        driver_version = None

    return "cuda", gpu_name, driver_version, torch.version.cuda


def resolve_env(
    *,
    runs_root: Path | None = None,
    strict_versions: bool | None = None,
) -> Env:
    """Detect the host, resolve persistent roots, and assert the numeric stack.

    Pure path resolution: this creates no directories and touches no network.
    Directories are created lazily by the storage adapter on first write, which
    keeps ``resolve_env()`` safe to call from anywhere, including a notebook's
    first cell.

    Args:
        runs_root: Override the resolved run-artifact root. Used by tests and by
            the smoke script's ``--runs-root``.
        strict_versions: Force strict (raise) or lenient (record) version
            checking. Defaults to strict on hosted runtimes, lenient on local.

    Raises:
        EnvVersionError: A version mismatch while strict checking is in effect.
    """
    host = detect_host()
    repo_root = _find_repo_root()

    hosted_root = _HOSTED_LOCAL_ROOTS.get(host)
    local_root = Path(hosted_root) if hosted_root is not None else repo_root

    resolved_runs_root = Path(runs_root) if runs_root is not None else local_root / "runs"

    strict = strict_versions if strict_versions is not None else host in HOSTED_HOSTS

    observed = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }

    mismatches = tuple(
        f"{name}: expected {EXPECTED_VERSIONS[name]}, found {actual}"
        for name, actual in observed.items()
        if not _satisfies(actual, EXPECTED_VERSIONS[name])
    )

    if mismatches:
        if strict:
            # Refuse rather than warn-and-continue. On a hosted runtime the
            # preinstalled pairing IS the reproducibility claim, so drift here
            # invalidates every number the session would produce.
            detail = "; ".join(mismatches)
            raise EnvVersionError(
                f"{host} runtime does not match EXPECTED_VERSIONS -- {mismatches[0]}"
                + (f" (also: {detail})" if len(mismatches) > 1 else "")
            )
        # Lenient path: record and say so. Warnings go to stderr so stdout stays
        # byte-identical across runs at the same seed.
        for line in mismatches:
            print(f"[lrfr.env] version drift on host={host}: {line}", file=sys.stderr)
    else:
        mismatches = ()

    device, gpu_name, driver_version, cuda_version = _gpu_facts()

    return Env(
        host=host,
        repo_root=repo_root,
        local_root=local_root,
        runs_root=resolved_runs_root,
        device=device,
        gpu_name=gpu_name,
        driver_version=driver_version,
        cuda_version=cuda_version,
        python_version=platform.python_version(),
        torch_version=observed["torch"],
        torchvision_version=observed["torchvision"],
        numpy_version=observed["numpy"],
        scipy_version=observed["scipy"],
        strict_versions=strict,
        version_mismatches=mismatches,
    )
