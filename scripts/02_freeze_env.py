#!/usr/bin/env python
"""Capture this session's fully resolved environment to runs/<run_id>/pip-freeze.txt.

Hosted runtimes upgrade packages underneath a project without notice. Running
this at the start of every session and diffing the result against the previous
one is how that drift becomes visible instead of becoming an unexplained change
in a number.

The first line records host, python, torch, gpu, driver, and cuda, so a diff
also shows when the MACHINE changed rather than only the packages. The file is
written through LocalStore as a ``manifest`` artifact: atomically, and eligible
for the durability mirror when one is configured.

    python scripts/02_freeze_env.py --run-id session-2026-11-20
    diff runs/<previous>/pip-freeze.txt runs/<current>/pip-freeze.txt
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lrfr.env import resolve_env  # noqa: E402
from lrfr.storage import LocalStore  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True, help="Run identifier; names the artifact dir")
    parser.add_argument("--runs-root", type=Path, default=None, help="Override the resolved runs root")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    env = resolve_env(runs_root=args.runs_root)

    # `pip freeze --all` rather than importlib.metadata: it is the format a
    # reader will recognise and diff, and --all keeps pip/setuptools in view,
    # which hosted images also upgrade.
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    header = (
        f"# host={env.host} python={env.python_version} torch={env.torch_version} "
        f"gpu={env.gpu_name} driver={env.driver_version} cuda={env.cuda_version}\n"
    )
    store = LocalStore(env.runs_root)
    path = store.put(
        f"{args.run_id}/pip-freeze.txt",
        kind="manifest",
        write_fn=lambda fh: fh.write((header + frozen).encode("utf-8")),
    )

    print(header.rstrip())
    print(f"wrote {sum(1 for line in frozen.splitlines() if line.strip())} distributions to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
