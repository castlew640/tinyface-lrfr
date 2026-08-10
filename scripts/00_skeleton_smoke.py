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

from lrfr.config import config_hash, git_sha, load_config  # noqa: E402
from lrfr.env import resolve_env  # noqa: E402
from lrfr.models.heads import build_margin_head  # noqa: E402
from lrfr.seeding import capture_rng_state, seed_everything  # noqa: E402
from lrfr.storage import LocalStore  # noqa: E402
from lrfr.train.checkpoint import (  # noqa: E402
    CHECKPOINT_SLOTS,
    ENVELOPE_FIELDS,
    SLOT_PREV,
    CheckpointState,
    load_checkpoint,
    save_checkpoint,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1337, help="RNG seed (0 is valid)")
    parser.add_argument("--run-id", default="smoke", help="Run identifier; names the artifact dir")
    parser.add_argument("--runs-root", type=Path, default=None, help="Override the resolved runs root")
    parser.add_argument("--json", action="store_true", help="Emit a key-sorted JSON summary")
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Also exercise the full 13-slot checkpoint: save twice, rotate, reload",
    )
    return parser.parse_args(argv)


def _digest(tensor: torch.Tensor) -> str:
    """Stable hex digest of a tensor's bytes -- purely seed-derived."""
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()[:16]


def _exercise_checkpoint(env, run_id: str, seed: int) -> None:
    """Save a complete training state twice, prove rotation, and reload it.

    Structurally representative on purpose: a REAL margin head, a real optimizer,
    a real scheduler, and a real AMP scaler. A plain tensor payload would pass
    this check while proving nothing about the two slots that fail silently.
    """
    emb_dim, num_classes = 8, 5
    backbone = torch.nn.Sequential(torch.nn.Linear(16, emb_dim))
    head = build_margin_head("arcface", emb_dim, num_classes)
    optimizer = torch.optim.AdamW([*backbone.parameters(), *head.parameters()], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    scaler = torch.amp.GradScaler(env.device, enabled=(env.device == "cuda"))

    cfg = load_config(env.repo_root / "configs" / "base.yaml", [f"seed={seed}", f"run_id={run_id}"])
    rng = capture_rng_state()

    def _state(epoch: int, step: int) -> CheckpointState:
        return CheckpointState(
            run_id=run_id,
            git_sha=git_sha(),
            config_hash=config_hash(cfg),
            epoch=epoch,
            global_step=step,
            samples_seen=step * 64,
            backbone=backbone.state_dict(),
            margin_head=head.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            rng_torch_cpu=rng.torch_cpu,
            rng_torch_cuda=rng.torch_cuda,
            rng_numpy=rng.numpy,
            rng_python=rng.python,
            sampler={"epoch_seed": seed + epoch},
            best_metric=0.5,
            best_step=step,
        )

    store = LocalStore(env.runs_root / run_id)
    # Same epoch on both writes deliberately: rotation is positional, not
    # keyed on epoch, so two writes at one epoch must still leave the first in prev.
    save_checkpoint(_state(epoch=0, step=100), store, promote_best=True)
    save_checkpoint(_state(epoch=0, step=200), store, promote_best=True)

    previous = load_checkpoint(store, slot=SLOT_PREV)
    if previous is None or previous.global_step != 100:
        raise AssertionError(f"prev slot should hold the first write, got {previous}")

    loaded = load_checkpoint(store)
    if loaded is None or loaded.global_step != 200:
        raise AssertionError(f"last slot should hold the second write, got {loaded}")

    payload = torch.load(store.get("last.pt"), weights_only=True, map_location="cpu")
    absent = [k for k in (*CHECKPOINT_SLOTS, *ENVELOPE_FIELDS) if k not in payload]
    if absent:
        raise AssertionError(f"payload missing keys: {absent}")

    if not torch.equal(head.state_dict()["W"], loaded.margin_head["W"]):
        raise AssertionError("class-centre matrix did not round-trip exactly")

    print(f"checkpoint slots  : {len(CHECKPOINT_SLOTS)}/13 slot keys present on load")
    print(f"envelope keys     : {len(ENVELOPE_FIELDS)}/2 present on load ({', '.join(ENVELOPE_FIELDS)})")
    print(f"rotation          : prev=step{previous.global_step} last=step{loaded.global_step}")
    print(f"class centres     : round-tripped exactly {tuple(loaded.margin_head['W'].shape)}")
    print(f"config hash       : {loaded.config_hash}")
    print(f"git sha           : {loaded.git_sha}")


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

    if args.checkpoint:
        _exercise_checkpoint(env, args.run_id, seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
