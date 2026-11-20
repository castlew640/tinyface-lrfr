"""ROADMAP criteria 3 and 4: the resume is exact, and a killed write is harmless.

These are the two criteria in this phase that cannot be satisfied by inspection.
Everything else in the reproducibility rig can be read and believed; these two
have to be run.

THE PROCEDURE (PITFALLS.md, verbatim)
-------------------------------------
Run 200 steps, kill the process, resume, run 200 more; compare against an
uninterrupted 400-step run at the same seed.

"Kill" is simulated by DISCARDING every in-memory object and rebuilding the stub
from scratch before loading. Continuing to use the live objects would leave
restored-from-checkpoint state indistinguishable from never-lost state, and the
test would pass no matter what the checkpoint contained.

THE ASSERTION (D-09)
--------------------
On cpu: exact equality of the two float lists, with no tolerance anywhere in the
comparison. On cuda: a module-level tolerance constant, printed with the result.

Asserting the strict claim where it genuinely holds is the point. cuDNN kernel
nondeterminism makes bit-identity unattainable on gpu without forcing slower and
sometimes unavailable deterministic kernels -- but a loose comparison everywhere
could mask a genuinely wrong resume, such as a re-initialized margin head early
in training, whose loss difference is small for the first few steps.

WHY THERE ARE NEGATIVE CONTROLS
-------------------------------
A passing equality test proves the trajectories match. It does NOT prove the test
could tell if they did not. Two resumes here are deliberately sabotaged -- one
drops the margin-head slot, one drops the rng slot -- and each is asserted to
DIVERGE. Without those, weakening the stub (swapping the real margin head for a
linear layer, say) would leave every assertion in this file still green.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from lrfr.config import config_hash, load_config
from lrfr.env import resolve_env
from lrfr.seeding import seed_everything
from lrfr.storage import LocalStore
from lrfr.train.checkpoint import (
    SLOT_LAST,
    SLOT_PREV,
    ConfigDriftError,
    load_checkpoint,
    save_checkpoint,
)
from tests.stub import build_stub, checkpoint_from_bundle, restore_bundle, run_steps

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The procedure's numbers, named rather than inlined so the two arms cannot
#: drift apart: 200 steps, kill, 200 more, versus an uninterrupted 400.
KILL_AT_STEP = 200
TOTAL_STEPS = 400

#: Maximum permitted per-step absolute loss difference on cuda ONLY.
#:
#: Never applied on cpu -- see the module docstring. It is a named constant
#: rather than a literal at the call site so it is greppable, reviewable, and
#: printable alongside the result: a tolerance nobody can see is a tolerance
#: nobody can challenge.
GPU_LOSS_TOLERANCE = 1e-4

SEED = 1337


@pytest.fixture(scope="module")
def cfg():
    """Module-scoped so the 400-step arms are built once, not once per test."""
    return load_config(REPO_ROOT / "configs" / "base.yaml", [f"seed={SEED}"])


@pytest.fixture(scope="module")
def control(cfg) -> list[float]:
    """The uninterrupted 400-step reference trajectory."""
    bundle = build_stub(cfg, "cpu", total_steps=TOTAL_STEPS)
    return run_steps(bundle, TOTAL_STEPS, seed=SEED)


@pytest.fixture(scope="module")
def killed(cfg, tmp_path_factory) -> tuple[list[float], LocalStore, dict]:
    """First 200 steps, then a full 13-slot checkpoint, then the objects die.

    The store is rooted at the RUN's own directory, which is the contract
    ``save_checkpoint``/``load_checkpoint`` rely on: they use bare slot
    filenames, so a store rooted anywhere else silently writes a checkpoint the
    loader will never find.
    """
    run_dir = tmp_path_factory.mktemp("runs") / "kill-resume"
    store = LocalStore(run_dir)

    bundle = build_stub(cfg, "cpu", total_steps=TOTAL_STEPS)
    first_half = run_steps(bundle, KILL_AT_STEP, seed=SEED)

    state = checkpoint_from_bundle(
        bundle,
        run_id="kill-resume",
        config_hash=config_hash(cfg),
        git_sha="test-sha",
        epoch=KILL_AT_STEP // 100,
        global_step=KILL_AT_STEP,
        samples_seen=KILL_AT_STEP * int(cfg.train.batch_size),
    )
    save_checkpoint(state, store)

    # Fingerprint the trained class centres BEFORE the objects are discarded, so
    # the resume test can prove the rebuilt stub really did start from a
    # different place and the restore really did do work.
    centres = state.margin_head["W"].clone()

    del bundle, state
    return first_half, store, {"centres": centres}


# ---------------------------------------------------------------------------
# ROADMAP criterion 3
# ---------------------------------------------------------------------------


def test_kill_resume_matches_uninterrupted(cfg, control, killed) -> None:
    """200 + kill + 200 reproduces the uninterrupted 400, exactly, on cpu."""
    first_half, store, fingerprint = killed

    rebuilt = build_stub(cfg, "cpu", total_steps=TOTAL_STEPS)
    assert not torch.equal(rebuilt.head.state_dict()["W"], fingerprint["centres"]), (
        "the rebuilt stub already holds the trained class centres, so this test "
        "would pass without restoring anything"
    )

    loaded = load_checkpoint(store, expect_config_hash=config_hash(cfg))
    assert loaded is not None
    assert loaded.global_step == KILL_AT_STEP

    restore_bundle(rebuilt, loaded)
    assert torch.equal(rebuilt.head.state_dict()["W"], fingerprint["centres"])

    second_half = run_steps(rebuilt, TOTAL_STEPS - KILL_AT_STEP, seed=SEED, start_step=KILL_AT_STEP)

    resumed = first_half + second_half
    assert len(resumed) == len(control) == TOTAL_STEPS
    assert resumed == control


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device on this host")
def test_kill_resume_within_tolerance_on_cuda(cfg, capsys) -> None:
    """The same comparison on cuda, within a printed, named tolerance.

    Skipped rather than faked on a cpu-only host. A test that quietly passed
    without a gpu would be asserting the gpu claim on no evidence at all, which
    is precisely the dishonesty this project's core value forbids.
    """
    env = resolve_env()

    control_bundle = build_stub(cfg, "cuda", total_steps=TOTAL_STEPS)
    reference = run_steps(control_bundle, TOTAL_STEPS, seed=SEED)
    del control_bundle

    bundle = build_stub(cfg, "cuda", total_steps=TOTAL_STEPS)
    first_half = run_steps(bundle, KILL_AT_STEP, seed=SEED)
    state = checkpoint_from_bundle(
        bundle,
        run_id="cuda-kill-resume",
        config_hash=config_hash(cfg),
        git_sha="test-sha",
        epoch=KILL_AT_STEP // 100,
        global_step=KILL_AT_STEP,
        samples_seen=KILL_AT_STEP * int(cfg.train.batch_size),
    )
    del bundle

    rebuilt = build_stub(cfg, "cuda", total_steps=TOTAL_STEPS)
    restore_bundle(rebuilt, state)
    second_half = run_steps(rebuilt, TOTAL_STEPS - KILL_AT_STEP, seed=SEED, start_step=KILL_AT_STEP)

    resumed = first_half + second_half
    worst = max(abs(a - b) for a, b in zip(resumed, reference))

    with capsys.disabled():
        print(
            f"\n[cuda resume] worst per-step |diff| = {worst:.3e}, "
            f"tolerance = {GPU_LOSS_TOLERANCE:.3e} "
            f"(device={env.device} gpu={env.gpu_name} driver={env.driver_version} "
            f"cuda={env.cuda_version} torch={env.torch_version})"
        )

    assert worst <= GPU_LOSS_TOLERANCE


# ---------------------------------------------------------------------------
# Negative controls -- proving the comparison above has teeth
# ---------------------------------------------------------------------------


def test_resume_without_margin_head_diverges(cfg, control, killed) -> None:
    """Drop the margin_head slot on resume and the trajectory must NOT match.

    This is the silent failure D-06 exists for: the class-centre matrix
    re-initializes, no exception is raised, and the only symptom is a loss curve
    that stops making sense. If this test ever passes without diverging, the
    positive test above has stopped proving anything.
    """
    first_half, store, _ = killed

    sabotaged = build_stub(cfg, "cpu", total_steps=TOTAL_STEPS)
    loaded = load_checkpoint(store, expect_config_hash=config_hash(cfg))
    assert loaded is not None
    restore_bundle(sabotaged, loaded, skip={"margin_head"})

    second_half = run_steps(
        sabotaged, TOTAL_STEPS - KILL_AT_STEP, seed=SEED, start_step=KILL_AT_STEP
    )

    assert first_half + second_half != control


def test_resume_without_rng_diverges_mid_epoch(cfg) -> None:
    """Drop the rng slot and a MID-EPOCH resume must diverge.

    Deliberately run with ``steps_per_epoch=None`` so nothing re-seeds. At an
    epoch boundary the per-epoch re-seed would reconstruct the data order from
    arithmetic and mask a dropped rng slot entirely -- which is exactly why the
    slot needs its own test rather than riding on the 200/400 comparison.

    Short on purpose: divergence shows up immediately once the batches differ,
    so this needs steps, not hundreds of them.
    """
    steps, kill_at = 40, 20

    def arm(skip: set[str] | None) -> list[float]:
        bundle = build_stub(cfg, "cpu", total_steps=steps)
        seed_everything(SEED)
        head = run_steps(bundle, kill_at, seed=SEED, start_step=0, steps_per_epoch=None)
        state = checkpoint_from_bundle(
            bundle,
            run_id="rng-arm",
            config_hash=config_hash(cfg),
            git_sha="test-sha",
            epoch=0,
            global_step=kill_at,
            samples_seen=kill_at * int(cfg.train.batch_size),
        )
        del bundle

        rebuilt = build_stub(cfg, "cpu", total_steps=steps)
        restore_bundle(rebuilt, state, skip=skip or set())
        tail = run_steps(
            rebuilt, steps - kill_at, seed=SEED, start_step=kill_at, steps_per_epoch=None
        )
        return head + tail

    reference_bundle = build_stub(cfg, "cpu", total_steps=steps)
    seed_everything(SEED)
    reference = run_steps(reference_bundle, steps, seed=SEED, steps_per_epoch=None)
    del reference_bundle

    assert arm(None) == reference, "a full mid-epoch restore must reproduce the reference"
    assert arm({"rng"}) != reference, "dropping the rng slot went undetected"


def test_stub_is_structurally_representative(cfg) -> None:
    """D-08 asserted directly, not just assumed by the resume tests.

    Every claim here is a claim about the STUB, and every one of them is a thing
    whose absence would leave the resume comparison green while proving nothing.
    """
    bundle = build_stub(cfg, "cpu", total_steps=TOTAL_STEPS)

    centres = [p for p in bundle.head.parameters() if p.requires_grad and p.dim() == 2]
    assert len(centres) == 1, "expected exactly one learnable 2-D class-centre matrix"
    assert centres[0].shape == (bundle.emb_dim, bundle.num_classes)

    scaler = bundle.train_state.scaler
    assert scaler.is_enabled(), "a disabled grad scaler serializes as {} and proves nothing"
    assert scaler.state_dict(), "grad scaler carries no state to checkpoint"

    scheduler = bundle.train_state.scheduler
    assert scheduler.state_dict()

    seed_everything(SEED)
    learning_rates = [scheduler.get_last_lr()[0]]
    for _ in range(12):
        run_steps(bundle, 1, seed=SEED, start_step=0, steps_per_epoch=None)
        learning_rates.append(scheduler.get_last_lr()[0])
    assert len(set(learning_rates)) > 1, "learning rate never changed -- scheduler slot is inert"


# ---------------------------------------------------------------------------
# ROADMAP criterion 4 -- an interrupted write is harmless
# ---------------------------------------------------------------------------


def _tiny_state(cfg, *, global_step: int, config_hash_value: str = "cfg-hash", git_sha: str = "sha"):
    """A complete, small CheckpointState. No training run needed."""
    bundle = build_stub(cfg, "cpu", total_steps=8)
    return checkpoint_from_bundle(
        bundle,
        run_id="atomicity",
        config_hash=config_hash_value,
        git_sha=git_sha,
        epoch=0,
        global_step=global_step,
        samples_seen=global_step,
    )


def _tmp_leftovers(directory: Path) -> list[Path]:
    """Temporary files atomic_write should never leave behind.

    ``atomic_write`` names its temp file ``.<target>.<random>.tmp``, so a plain
    glob for ``*.tmp`` has to see dotfiles; listing the directory and filtering
    by suffix removes any doubt about that.
    """
    return [entry for entry in directory.iterdir() if entry.name.endswith(".tmp")]


def test_failed_write_leaves_the_previous_checkpoint_intact(cfg, tmp_path, monkeypatch) -> None:
    """A write that dies partway through must not damage what was already there.

    This attacks the REAL ``atomic_write`` path through the real
    ``save_checkpoint`` -- ``torch.save`` is replaced with one that emits a
    genuine PREFIX of a valid payload and then raises, which is exactly the
    shape a preemption mid-write produces.
    """
    store = LocalStore(tmp_path)
    good = _tiny_state(cfg, global_step=100)
    save_checkpoint(good, store)

    target = tmp_path / "last.pt"
    before = target.read_bytes()
    assert before

    real_save = torch.save

    def torn_save(payload, handle, *args, **kwargs):
        import io

        buffer = io.BytesIO()
        real_save(payload, buffer)
        handle.write(buffer.getvalue()[: len(buffer.getvalue()) // 2])
        raise RuntimeError("simulated preemption mid-write")

    monkeypatch.setattr("lrfr.train.checkpoint.torch.save", torn_save)

    with pytest.raises(RuntimeError, match="simulated preemption"):
        save_checkpoint(_tiny_state(cfg, global_step=200), store)

    monkeypatch.undo()

    assert target.read_bytes() == before, "the failed write damaged the previous checkpoint"
    assert _tmp_leftovers(tmp_path) == [], "a temporary file survived the failed write"

    recovered = load_checkpoint(store)
    assert recovered is not None
    assert recovered.global_step == 100


def test_truncated_last_slot_falls_back_to_prev(cfg, tmp_path) -> None:
    """A last slot cut to a prefix is skipped; prev is what a resume loads."""
    store = LocalStore(tmp_path)
    save_checkpoint(_tiny_state(cfg, global_step=100), store)
    save_checkpoint(_tiny_state(cfg, global_step=200), store)

    assert store.exists(f"{SLOT_PREV}.pt")
    last = tmp_path / f"{SLOT_LAST}.pt"
    with last.open("r+b") as handle:
        handle.truncate(64)

    recovered = load_checkpoint(store)
    assert recovered is not None
    assert recovered.global_step == 100, "a truncated last slot became the resumed state"


def test_config_drift_is_refused_and_overridable(cfg, tmp_path) -> None:
    """Resuming into a different configuration must raise, not continue."""
    store = LocalStore(tmp_path)
    save_checkpoint(
        _tiny_state(cfg, global_step=10, config_hash_value="c0", git_sha="sha0"), store
    )

    with pytest.raises(ConfigDriftError):
        load_checkpoint(store, expect_config_hash="c1")

    with pytest.raises(ConfigDriftError):
        load_checkpoint(store, expect_config_hash="c0", expect_git_sha="sha1")

    matched = load_checkpoint(store, expect_config_hash="c0", expect_git_sha="sha0")
    assert matched is not None and matched.global_step == 10

    overridden = load_checkpoint(store, expect_config_hash="c1", allow_config_drift=True)
    assert overridden is not None and overridden.global_step == 10
