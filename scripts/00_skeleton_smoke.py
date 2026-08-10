#!/usr/bin/env python
"""End-to-end skeleton driver: env -> seed -> atomic write -> read back.

A thin argparse shim with no business logic. Everything it exercises lives in
``lrfr.*`` and is importable from a notebook cell identically -- modules are the
single source of truth; this script is one client of them.

Logging is plain stdout / JSONL by design. No third-party experiment tracker is
imported anywhere: tracking requires credentials that are opt-in, and a module
that fails to import without them is a module that breaks a fresh session.

    python scripts/00_skeleton_smoke.py --seed 1337 --run-id smoke
    python scripts/00_skeleton_smoke.py --seed 1337 --run-id smoke --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from lrfr.env import resolve_env  # noqa: E402
from lrfr.seeding import seed_everything  # noqa: E402
from lrfr.storage import LocalStore  # noqa: E402


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1337, help="RNG seed (0 is valid)")
    parser.add_argument("--run-id", default="smoke", help="Run identifier; names the artifact dir")
    parser.add_argument("--runs-root", type=Path, default=None, help="Override the resolved runs root")
    parser.add_argument("--json", action="store_true", help="Emit a key-sorted JSON summary")
    return parser.parse_args(argv)


def _digest(tensor: torch.Tensor) -> str:
    """Stable hex digest of a tensor's bytes -- purely seed-derived."""
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    env = resolve_env(runs_root=args.runs_root)
    seed = seed_everything(args.seed)

    payload = torch.randn(4, 8)
    store = LocalStore(env.runs_root)
    key = f"{args.run_id}/skeleton.pt"
    path = store.put(key, kind="checkpoint", write_fn=lambda fh: torch.save(payload, fh))

    reloaded = torch.load(store.get(key), weights_only=True)
    if not torch.equal(payload, reloaded):
        raise AssertionError("round-trip mismatch: reloaded payload differs from what was written")

    if args.json:
        # Only seed-derived and version-derived values. No timestamps, no
        # durations, no absolute paths -- two runs at one seed must be
        # byte-identical, and any of those three would break that.
        json.dump(
            {
                "device": env.device,
                "host": env.host,
                "numpy_version": env.numpy_version,
                "payload_digest": _digest(payload),
                "python_version": env.python_version,
                "run_id": args.run_id,
                "scipy_version": env.scipy_version,
                "seed": seed,
                "strict_versions": env.strict_versions,
                "torch_version": env.torch_version,
                "torchvision_version": env.torchvision_version,
            },
            sys.stdout,
            indent=2,
            sort_keys=True,
        )
        sys.stdout.write("\n")
        return 0

    print(f"host              : {env.host}")
    print(f"repo root         : {env.repo_root}")
    print(f"runs root         : {env.runs_root}")
    print(f"device            : {env.device}")
    print(f"gpu name          : {env.gpu_name}")
    print(f"driver / cuda     : {env.driver_version} / {env.cuda_version}")
    print(f"python            : {env.python_version}")
    print(f"torch             : {env.torch_version}")
    print(f"torchvision       : {env.torchvision_version}")
    print(f"numpy             : {env.numpy_version}")
    print(f"scipy             : {env.scipy_version}")
    print(f"strict versions   : {env.strict_versions}")
    print(f"seed              : {seed}")
    print(f"payload digest    : {_digest(payload)}")
    print(f"wrote             : {path}")
    print("round-trip        : OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
