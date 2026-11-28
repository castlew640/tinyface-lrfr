#!/usr/bin/env python
"""Prove the notebook manifest is closed under a resolution-free install. Offline.

The notebook installs requirements.lock.txt with dependency resolution disabled,
so pip installs exactly the listed lines and nothing else. A requirement that is
neither pinned nor accounted for is therefore not a warning -- it is an
ImportError on a live hosted session. This turns that into a local failure.

For every pinned distribution, its declared requirements are read from the dev
venv's installed metadata (extras dropped, environment markers evaluated for the
hosted runtime's Python, not the local one), and
each must be one of:

  * pinned in the manifest;
  * in the "preinstalled, asserted by lrfr.env" block, which must name exactly
    the packages lrfr.env.EXPECTED_VERSIONS asserts, with the same specs;
  * in the "provided by the hosted runtime image" block WITH a `STACK.md:<line>`
    citation, where that line of .planning/research/STACK.md names the
    distribution and says it is preinstalled.

The citation rule is what stops the second block becoming an escape hatch: an
uncited or mis-cited entry counts as unaccounted, exactly as if it were absent.
Uncited entries and unaccounted requirements are reported separately so the two
failure modes are distinguishable.

    python scripts/04_check_lockfile.py requirements.lock.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lrfr.env import EXPECTED_VERSIONS  # noqa: E402

STACK_MD = REPO_ROOT / ".planning" / "research" / "STACK.md"

#: Python on the hosted runtimes: Colab moved from 3.12 to 3.13 by 2026-11
#: (googlecolab/backend-info os-info.txt: Python 3.13.18). Requirement markers are evaluated for THIS version, not
#: for whatever interpreter runs the check: the local venv may be newer, and a
#: requirement gated on `python_version < "3.13"` is real on the host while
#: invisible locally.
TARGET_PYTHON = "3.13"

QUARTET_HEADER = "[preinstalled, asserted by lrfr.env, never installed here]"
RUNTIME_HEADER = "[provided by the hosted runtime image]"

_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)\s*$")
_ENTRY_RE = re.compile(r"^#\s+-\s+([A-Za-z0-9][A-Za-z0-9._-]*)(?:\s+(\S.*?))?\s*$")
_CITATION_RE = re.compile(r"STACK\.md:(\d+)")


def parse_manifest(path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, str], list[str]]:
    """Return (pins, quartet block, runtime block, malformed lines).

    Block entries are ``#   - <name>  <rest>`` lines under a block header, up
    to the first bare ``#`` line. ``<rest>`` is the spec (quartet) or citation
    (runtime). The explicit ``- `` marker is what separates an entry from prose,
    so explanatory comment lines inside a block can never be read as entries.
    """
    pins: dict[str, str] = {}
    blocks: dict[str, dict[str, str]] = {QUARTET_HEADER: {}, RUNTIME_HEADER: {}}
    malformed: list[str] = []
    current: str | None = None

    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.rstrip()
        if line.startswith("#"):
            body = line[1:].strip()
            if body in blocks:
                current = body
            elif not body:
                current = None
            elif current is not None:
                match = _ENTRY_RE.match(line)
                if match:
                    blocks[current][canonicalize_name(match.group(1))] = match.group(2) or ""
            continue
        if not line.strip():
            continue
        match = _PIN_RE.match(line.strip())
        if match is None:
            malformed.append(f"line {number}: {line.strip()!r} is not an exact `name==version` pin")
            continue
        pins[canonicalize_name(match.group(1))] = match.group(2)

    return pins, blocks[QUARTET_HEADER], blocks[RUNTIME_HEADER], malformed


def _stack_line(number: int) -> str | None:
    lines = STACK_MD.read_text(encoding="utf-8").splitlines()
    return lines[number - 1] if 1 <= number <= len(lines) else None


def _citation_problem(name: str, note: str) -> str | None:
    """Why a runtime-block entry's citation does not hold up, or None if it does."""
    match = _CITATION_RE.search(note)
    if match is None:
        return f"{name}: no STACK.md:<line> citation"
    line = _stack_line(int(match.group(1)))
    if line is None:
        return f"{name}: STACK.md:{match.group(1)} is past the end of the file"
    lowered = line.lower()
    if "preinstalled" not in lowered:
        return f"{name}: STACK.md:{match.group(1)} does not say it is preinstalled"
    if name.replace("-", "") not in lowered.replace("-", "").replace("_", ""):
        return f"{name}: STACK.md:{match.group(1)} does not name it"
    return None


def _applies(req: Requirement, target_python: str) -> bool:
    if req.marker is None:
        return True
    return req.marker.evaluate(
        {"extra": "", "python_version": target_python, "python_full_version": f"{target_python}.0"}
    )


def check(path: Path, target_python: str = TARGET_PYTHON) -> int:
    pins, quartet, runtime, malformed = parse_manifest(path)
    problems: list[str] = list(malformed)

    expected = {canonicalize_name(k): v for k, v in EXPECTED_VERSIONS.items()}
    if set(quartet) != set(expected):
        problems.append(
            f"preinstalled block names {sorted(quartet)}, but lrfr.env.EXPECTED_VERSIONS "
            f"asserts {sorted(expected)}"
        )
    for name, spec in quartet.items():
        if name in expected and spec.replace(" ", "") != expected[name].replace(" ", ""):
            problems.append(f"preinstalled block gives {name} {spec}, lrfr.env asserts {expected[name]}")

    for name in sorted(set(pins) & (set(quartet) | set(runtime))):
        problems.append(f"{name} is both pinned and listed in a header block")
    for name in sorted(set(pins) & set(expected)):
        problems.append(f"{name} must never be installed on a hosted runtime, but is pinned")

    uncited = [p for name, note in sorted(runtime.items()) if (p := _citation_problem(name, note))]
    cited = {name for name, note in runtime.items() if _citation_problem(name, note) is None}

    accounted = set(pins) | set(quartet) | cited
    unaccounted: dict[str, set[str]] = {}
    checked = 0
    for name, version in sorted(pins.items()):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            problems.append(f"{name}=={version} is pinned but not installed in this venv; cannot verify its requirements")
            continue
        if dist.version != version:
            problems.append(f"{name} is pinned at {version} but the venv resolved {dist.version}")
        for raw in dist.requires or []:
            req = Requirement(raw)
            if not _applies(req, target_python):
                continue
            checked += 1
            required = canonicalize_name(req.name)
            if required not in accounted:
                unaccounted.setdefault(required, set()).add(name)

    for name, why in sorted(unaccounted.items()):
        problems.append(f"UNACCOUNTED: {name} (required by {', '.join(sorted(why))})")
    for problem in uncited:
        problems.append(f"UNCITED: {problem}")

    if problems:
        print(f"{path}: manifest is NOT closed ({len(problems)} problem(s))", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(
        f"{path}: closed -- {len(pins)} pinned distributions, {checked} requirements "
        f"accounted for, {len(quartet)} preinstalled (asserted by lrfr.env), "
        f"{len(cited)} cited runtime-image exemptions (markers evaluated for python {target_python})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path, help="Path to the manifest, e.g. requirements.lock.txt")
    parser.add_argument(
        "--target-python",
        default=TARGET_PYTHON,
        help=f"Python version requirement markers are evaluated for (default {TARGET_PYTHON})",
    )
    args = parser.parse_args(argv)
    return check(args.manifest, args.target_python)


if __name__ == "__main__":
    raise SystemExit(main())
