#!/usr/bin/env python
"""Kill-and-resume demo: N steps, kill, N more, versus an uninterrupted 2N.

A thin argparse shim over the SAME comparison tests/test_checkpoint_roundtrip.py
asserts, for a human to watch. It imports the stub harness from ``tests.stub``
rather than re-implementing it -- two hand-written harnesses would eventually
drift, and the demo would then attest to something the test does not check.

Each arm logs through ``RunLog`` to its own run id, and both trajectories are
read back from disk with ``loss_trajectory``, so what is compared is what was
durably written, not what happened to be in memory.

The "kill" discards every in-memory object and rebuilds the stub from scratch
before loading the checkpoint. The checkpoint is loaded with the current
config_hash and git_sha, so a resume into a different configuration is refused
rather than silently continued.

    python scripts/01_kill_resume_demo.py --seed 1337 --steps 200 --device cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lrfr.config import config_hash, git_sha, load_config  # noqa: E402
from lrfr.env import resolve_env  # noqa: E402
from lrfr.storage import LocalStore  # noqa: E402
from lrfr.train.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from lrfr.train.runlog import RunLog, loss_trajectory  # noqa: E402
from tests.stub import (  # noqa: E402
    STUB_STEPS_PER_EPOCH,
    build_stub,
    checkpoint_from_bundle,
    restore_bundle,
    run_steps,
)

#: Per-step tolerance on cuda ONLY; cpu is compared exactly. Mirrors
#: GPU_LOSS_TOLERANCE in tests/test_checkpoint_roundtrip.py -- change both or neither.
GPU_LOSS_TOLERANCE = 1e-4


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1337, help="RNG seed (0 is valid)")
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help=f"Steps before the kill, and again after it. Must be a multiple of "
        f"{STUB_STEPS_PER_EPOCH} so the kill lands on an epoch boundary.",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default=None, help="Default: the detected device"
    )
    parser.add_argument("--runs-root", type=Path, default=None, help="Override the resolved runs root")
    parser.add_argument(
        "--print-every", type=int, default=20, help="Table stride; the kill boundary is always shown"
    )
    return parser.parse_args(argv)


def _fresh_log(run_dir: Path) -> RunLog:
    """A RunLog with no earlier records. RunLog appends, and a re-run of the
    demo would otherwise log every step twice -- which loss_trajectory rightly
    refuses as a replayed-work bug."""
    path = run_dir / "log.jsonl"
    path.unlink(missing_ok=True)
    return RunLog(path)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.steps <= 0 or args.steps % STUB_STEPS_PER_EPOCH:
        raise SystemExit(
            f"--steps must be a positive multiple of {STUB_STEPS_PER_EPOCH} "
            f"(checkpoints are written at epoch boundaries only); got {args.steps}"
        )

    env = resolve_env(runs_root=args.runs_root)
    device = args.device or env.device
    if device == "cuda" and env.device != "cuda":
        raise SystemExit("--device cuda requested but no cuda device is available")

    kill_at = args.steps
    total = 2 * args.steps
    cfg = load_config(env.repo_root / "configs" / "base.yaml", [f"seed={args.seed}"])
    cfg_hash = config_hash(cfg)
    sha = git_sha()

    control_id = f"kill-resume-s{args.seed}-control"
    resumed_id = f"kill-resume-s{args.seed}-resumed"
    control_dir = env.runs_root / control_id
    resumed_dir = env.runs_root / resumed_id

    # --- Control arm: uninterrupted ------------------------------------------
    with _fresh_log(control_dir) as log:
        bundle = build_stub(cfg, device, total_steps=total)
        run_steps(bundle, total, seed=args.seed, log=log)
        del bundle

    # --- Interrupted arm: first half, checkpoint, then the objects die -------
    store = LocalStore(resumed_dir)
    with _fresh_log(resumed_dir) as log:
        bundle = build_stub(cfg, device, total_steps=total)
        run_steps(bundle, kill_at, seed=args.seed, log=log)
        state = checkpoint_from_bundle(
            bundle,
            run_id=resumed_id,
            config_hash=cfg_hash,
            git_sha=sha,
            epoch=kill_at // STUB_STEPS_PER_EPOCH,
            global_step=kill_at,
            samples_seen=kill_at * int(cfg.train.batch_size),
        )
        save_checkpoint(state, store)
        del bundle, state

    # --- Resume from disk into a stub rebuilt from scratch -------------------
    loaded = load_checkpoint(store, expect_config_hash=cfg_hash, expect_git_sha=sha)
    if loaded is None:
        raise AssertionError(f"no checkpoint found under {resumed_dir}")
    if loaded.global_step != kill_at:
        raise AssertionError(f"checkpoint is at step {loaded.global_step}, expected {kill_at}")

    rebuilt = build_stub(cfg, device, total_steps=total)
    restore_bundle(rebuilt, loaded)
    with RunLog(resumed_dir / "log.jsonl") as log:
        run_steps(rebuilt, total - kill_at, seed=args.seed, start_step=kill_at, log=log)

    # --- Compare what was written to disk ------------------------------------
    control = loss_trajectory(control_dir / "log.jsonl")
    resumed = loss_trajectory(resumed_dir / "log.jsonl")
    if len(control) != total or len(resumed) != total:
        raise AssertionError(f"expected {total} steps per arm, got {len(control)} / {len(resumed)}")

    diffs = [abs(a - b) for a, b in zip(control, resumed)]
    shown = set(range(0, total, max(args.print_every, 1))) | {kill_at - 1, kill_at, total - 1}

    print(f"{'step':>6}  {'uninterrupted':>15}  {'resumed':>15}  {'|diff|':>10}")
    for step in sorted(shown):
        marker = "  <- resumed here" if step == kill_at else ""
        print(f"{step:>6}  {control[step]:>15.9f}  {resumed[step]:>15.9f}  {diffs[step]:>10.3e}{marker}")

    worst = max(diffs)
    if device == "cpu":
        passed = control == resumed
        rule = "exact equality, no tolerance"
    else:
        passed = worst <= GPU_LOSS_TOLERANCE
        rule = f"per-step |diff| <= {GPU_LOSS_TOLERANCE:.0e}"

    print()
    print(f"control log       : {control_dir / 'log.jsonl'}")
    print(f"resumed log       : {resumed_dir / 'log.jsonl'}")
    print(f"config hash       : {cfg_hash}")
    print(f"git sha           : {sha}")
    print(f"worst |diff|      : {worst:.3e}")
    print(
        f"VERDICT           : {'PASS' if passed else 'FAIL'} -- {kill_at}+kill+{total - kill_at} "
        f"vs uninterrupted {total} at seed {args.seed} ({rule})"
    )
    # Scoped, never bare: PyTorch guarantees no determinism across releases,
    # platforms, or between cpu and gpu.
    print(
        f"scope             : holds on device={device} gpu={env.gpu_name} "
        f"driver={env.driver_version} cuda={env.cuda_version} torch={env.torch_version} "
        f"host={env.host}; not claimed beyond this configuration"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
