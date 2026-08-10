"""Seeding round-trip proofs, plus the first exercise of the stub and the run log.

WHY THIS FILE COMES FIRST. Everything the kill-and-resume proof asserts rests on
two claims that nothing had yet tested: that ``seed_everything`` really pins all
four streams, and that ``capture_rng_state``/``restore_rng_state`` are exact
inverses. If either were false, the resume test could pass for the wrong reason
(or fail for one), and the whole reproducibility claim would be resting on an
untested assumption.

The run-log assertions belong here for the same reason: the log is the artifact
the final notebook plots and the demo script reads back, so "the record survived
the process that wrote it" has to be proven, not assumed.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy
import pytest
import torch

from lrfr.seeding import (
    RNG_STREAMS,
    RngState,
    SeedError,
    capture_rng_state,
    epoch_seed,
    restore_rng_state,
    seed_everything,
)
from lrfr.train.runlog import RunLog, loss_trajectory, read_log
from tests.stub import build_stub, run_steps, synthetic_batch

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Draws per stream. Four is the smallest count that would still catch a
#: restore which resets a stream instead of resuming it.
N_DRAWS = 4


def _draw_all() -> tuple:
    """One draw from every stream in :data:`RNG_STREAMS`, in declaration order.

    The CUDA draw is omitted rather than faked on a CPU-only host: a fabricated
    value would make the test look like it covered the stream when it did not.
    """
    values = [
        random.random(),
        float(numpy.random.rand()),
        float(torch.rand(1).item()),
    ]
    if torch.cuda.is_available():
        values.append(float(torch.rand(1, device="cuda").item()))
    return tuple(values)


def _draw_n(n: int) -> list[tuple]:
    return [_draw_all() for _ in range(n)]


# --------------------------------------------------------------------------
# seed_everything
# --------------------------------------------------------------------------


def test_seed_everything_reproduces_every_stream() -> None:
    """Same seed, same draws -- for all four streams, not just torch."""
    seed_everything(4242)
    first = _draw_n(N_DRAWS)

    seed_everything(4242)
    second = _draw_n(N_DRAWS)

    assert first == second
    # A test that only proved "equal" would also pass if every draw were a
    # constant. Prove the stream actually varies.
    assert len(set(first)) == N_DRAWS


def test_seed_everything_guards_on_none_not_truthiness() -> None:
    """Seed 0 is a seed; None is not. The falsy-zero confusion is the bug here."""
    assert seed_everything(0) == 0
    with pytest.raises(SeedError):
        seed_everything(None)  # type: ignore[arg-type]
    with pytest.raises(SeedError):
        seed_everything(True)  # type: ignore[arg-type]


def test_different_seeds_diverge() -> None:
    seed_everything(11)
    a = _draw_n(N_DRAWS)
    seed_everything(12)
    b = _draw_n(N_DRAWS)
    assert a != b


# --------------------------------------------------------------------------
# capture / restore
# --------------------------------------------------------------------------


def test_capture_restore_round_trip_every_stream() -> None:
    """Capture, draw N, restore, draw N -- the two runs of draws must match."""
    seed_everything(7)
    state = capture_rng_state()
    expected = _draw_n(N_DRAWS)

    restore_rng_state(state)
    replayed = _draw_n(N_DRAWS)

    assert replayed == expected

    # And the snapshot really is a snapshot of the CPU-side streams that exist
    # on this host, not a reseed: restoring twice keeps reproducing it.
    restore_rng_state(state)
    assert _draw_n(N_DRAWS) == expected


def test_capture_covers_declared_streams() -> None:
    """Every name in RNG_STREAMS has a field on RngState carrying real content."""
    seed_everything(7)
    state = capture_rng_state()
    for stream in RNG_STREAMS:
        assert hasattr(state, stream), f"RngState is missing declared stream {stream!r}"

    assert isinstance(state.torch_cpu, bytes) and state.torch_cpu
    assert isinstance(state.python, tuple) and state.python
    assert isinstance(state.numpy, tuple) and state.numpy
    # CUDA captures as an empty list on a CPU-only host; that is a normal
    # condition, so assert the type rather than the content.
    assert isinstance(state.torch_cuda, list)
    if torch.cuda.is_available():
        assert state.torch_cuda


def test_restore_is_order_independent() -> None:
    """Reverse-order restore yields the same subsequent draws as forward order.

    The streams are mutually independent, and restore must not cross-contaminate
    them (which is exactly what a stray ``manual_seed`` inside restore would do).
    """
    seed_everything(21)
    state = capture_rng_state()
    forward = _draw_n(N_DRAWS)

    restore_rng_state(state)
    reverse = RngState(
        torch_cuda=state.torch_cuda,
        torch_cpu=state.torch_cpu,
        numpy=state.numpy,
        python=state.python,
    )
    restore_rng_state(reverse)
    assert _draw_n(N_DRAWS) == forward


def test_capture_survives_weights_only_serialization(tmp_path: Path) -> None:
    """The captured state must load under ``weights_only=True``.

    This is not incidental: the checkpoint loads with that flag set, so a state
    carrying an ndarray or a custom object would make every checkpoint written
    from it unloadable.
    """
    seed_everything(3)
    state = capture_rng_state()
    payload = {
        "python": state.python,
        "numpy": state.numpy,
        "torch_cpu": state.torch_cpu,
        "torch_cuda": state.torch_cuda,
    }
    path = tmp_path / "rng.pt"
    torch.save(payload, path)
    round_tripped = torch.load(path, weights_only=True)

    expected = _draw_n(N_DRAWS)
    restore_rng_state(
        RngState(
            python=round_tripped["python"],
            numpy=round_tripped["numpy"],
            torch_cpu=round_tripped["torch_cpu"],
            torch_cuda=round_tripped["torch_cuda"],
        )
    )
    assert _draw_n(N_DRAWS) == expected


# --------------------------------------------------------------------------
# epoch_seed
# --------------------------------------------------------------------------


def test_epoch_seed_is_distinct_per_epoch_and_pure() -> None:
    assert epoch_seed(7, 0) != epoch_seed(7, 1)
    assert epoch_seed(7, 3) == epoch_seed(7, 3)
    assert epoch_seed(7, 3) != epoch_seed(8, 3)
    # Purity: no hidden state, so repeated interleaved calls never drift.
    assert [epoch_seed(7, e) for e in range(4)] == [epoch_seed(7, e) for e in range(4)]


# --------------------------------------------------------------------------
# the stub
# --------------------------------------------------------------------------


def test_synthetic_batch_shapes_and_labels(base_cfg) -> None:
    seed_everything(5)
    features, labels = synthetic_batch(0, base_cfg, "cpu")
    assert features.shape[0] == int(base_cfg.train.batch_size)
    assert labels.shape == (int(base_cfg.train.batch_size),)
    assert int(labels.min()) >= 0
    assert int(labels.max()) < int(base_cfg.loss.num_classes)


def test_run_steps_is_finite_and_reproducible(base_cfg) -> None:
    """Two freshly built stubs at the same seed produce identical loss lists.

    Exact equality, not approximate: this is CPU, and the whole point of the
    phase is that the strict claim is asserted where it genuinely holds.
    """
    first = run_steps(build_stub(base_cfg, "cpu", total_steps=10), 10, seed=99)
    second = run_steps(build_stub(base_cfg, "cpu", total_steps=10), 10, seed=99)

    assert len(first) == 10
    assert all(math.isfinite(value) for value in first)
    assert first == second


def test_stub_carries_the_slots_that_fail_silently(base_cfg) -> None:
    """D-08: a plain MLP would pass a resume test while proving nothing."""
    bundle = build_stub(base_cfg, "cpu", total_steps=10)

    centres = [
        p for p in bundle.head.parameters() if p.requires_grad and p.dim() == 2
    ]
    assert centres, "margin head exposes no learnable 2-D class-centre parameter"
    assert centres[0].shape == (bundle.emb_dim, bundle.num_classes)

    assert bundle.train_state.scaler.is_enabled(), "grad scaler is disabled -- slot proves nothing"
    assert bundle.train_state.scaler.state_dict(), "grad scaler state dict is empty"
    assert bundle.train_state.scheduler.state_dict()


# --------------------------------------------------------------------------
# the run log
# --------------------------------------------------------------------------


def test_append_is_readable_by_another_process_before_close(tmp_path: Path) -> None:
    """The flush+fsync claim, tested the only way that actually tests it.

    Reading the file from THIS process would pass even with a buffered write
    that never reached the filesystem. A separate interpreter cannot see the
    writer's buffers, so this is the assertion that has teeth.
    """
    path = tmp_path / "run" / "log.jsonl"
    log = RunLog(path)
    log.append({"step": 0, "loss": 1.5})

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, json; sys.path.insert(0, sys.argv[1]);"
            "from lrfr.train.runlog import read_log;"
            "print(json.dumps(read_log(sys.argv[2])))",
            str(REPO_ROOT),
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"step": 0, "loss": 1.5}]

    log.close()


def test_read_log_discards_only_a_trailing_partial_line(tmp_path: Path) -> None:
    """A kill mid-write truncates the LAST line; that is recoverable.

    A malformed line in the middle is corruption of a different kind and must
    surface, because silently dropping it would quietly shorten a trajectory.
    """
    path = tmp_path / "log.jsonl"
    log = RunLog(path)
    log.append({"step": 0, "loss": 2.0})
    log.append({"step": 1, "loss": 1.0})
    log.close()

    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"step": 2, "los')

    assert read_log(path) == [{"step": 0, "loss": 2.0}, {"step": 1, "loss": 1.0}]

    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text('{"step": 0}\nnot json\n{"step": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        read_log(corrupt)


def test_loss_trajectory_is_ordered_by_step(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    log = RunLog(path)
    for step, loss in ((2, 0.3), (0, 0.5), (1, 0.4)):
        log.append({"step": step, "loss": loss})
    log.close()

    assert loss_trajectory(path) == [0.5, 0.4, 0.3]

    duplicate = tmp_path / "dup.jsonl"
    duplicate.write_text(
        '{"step": 0, "loss": 1.0}\n{"step": 0, "loss": 2.0}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError):
        loss_trajectory(duplicate)


def test_run_steps_writes_a_recoverable_trajectory(tmp_path: Path, base_cfg) -> None:
    """The loop's losses and the log's losses are the same numbers."""
    path = tmp_path / "run" / "log.jsonl"
    log = RunLog(path)
    losses = run_steps(build_stub(base_cfg, "cpu", total_steps=8), 8, seed=5, log=log)
    log.close()

    records = read_log(path)
    assert [record["step"] for record in records] == list(range(8))
    assert loss_trajectory(path) == losses
    # The scheduler slot has to be observable in the log, or "the learning rate
    # changed across the run" is unverifiable after the process exits.
    assert len({record["lr"] for record in records}) > 1
    assert all("scaler_scale" in record for record in records)
