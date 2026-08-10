"""The D-08 structurally representative stub: tiny backbone, REAL everything else.

This is the harness the kill-and-resume proof drives, and its composition is the
whole reason that proof means anything.

A plain multilayer perceptron with a linear classifier would pass a resume test
while proving nothing, because the two checkpoint slots that fail SILENTLY would
not be present to fail:

  * the margin head's class-centre matrix -- a separate module with its own
    learnable ``W``. A resume that drops it re-initializes every class centre.
    No error, no traceback, just a loss curve that stops making sense.
  * the AMP grad scaler's loss scale -- a resume that drops it restarts the scale
    at 65536, producing a burst of skipped/inf steps after every single resume.

So the backbone here is deliberately tiny (structural fidelity is the point, not
capacity) while the head, the optimizer, the scheduler, and the grad scaler are
the real objects built by ``lrfr.train.schedule``, from the real config. Inputs
are synthetic tensors, so the entire proof runs inside Phase 1 with no dataset,
no download, and no alignment step.

WHY THIS LIVES UNDER ``tests/`` AND NOT UNDER ``lrfr/``. It is scaffolding for a
proof, not a component of the pipeline. Shipping it inside the package would
invite a later phase to import a toy backbone into a real run.

``scripts/01_kill_resume_demo.py`` imports this module on purpose: the demo must
perform the SAME comparison the test performs, and two separately written
harnesses would eventually drift, leaving the demo asserting something the test
does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn

from lrfr.seeding import (
    RngState,
    capture_rng_state,
    epoch_seed,
    restore_rng_state,
    seed_everything,
)
from lrfr.train.checkpoint import CheckpointState
from lrfr.train.schedule import TrainState, build_train_state

__all__ = [
    "STUB_HIDDEN_DIM",
    "STUB_INPUT_DIM",
    "STUB_STEPS_PER_EPOCH",
    "StubBundle",
    "TinyBackbone",
    "build_stub",
    "checkpoint_from_bundle",
    "restore_bundle",
    "run_steps",
    "synthetic_batch",
]

#: Width of the synthetic input vector. Stands in for an image encoder's input
#: without needing an image.
STUB_INPUT_DIM = 64

#: Hidden width. Small on purpose.
STUB_HIDDEN_DIM = 128

#: Steps per stub "epoch". 100 divides both 200 and 400, so the kill in the
#: 200/kill/200-vs-400 procedure lands exactly on an epoch boundary -- which is
#: the only cadence D-10 commits to checkpointing at.
STUB_STEPS_PER_EPOCH = 100


class TinyBackbone(nn.Module):
    """Two linear layers and a batch norm, mapping a vector to an embedding.

    The batch norm is not decoration: its running mean and variance are BUFFERS,
    not parameters, so they ride in ``state_dict`` but not in the optimizer. That
    is a third way a resume can silently differ, and including it here costs one
    line and covers it.
    """

    def __init__(self, in_dim: int, hidden_dim: int, emb_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.norm(self.fc1(x))))


@dataclass
class StubBundle:
    """Everything a stub run needs, plus the two dimensions tests assert on.

    ``cfg`` is carried rather than re-derived. Every value the step loop needs --
    batch size, class count -- must come from the SAME config object that was
    hashed into ``config_hash``, or a resume could restore state built under one
    batch size into a loop running another and nothing would say so.
    """

    backbone: nn.Module
    head: nn.Module
    train_state: TrainState
    emb_dim: int
    num_classes: int
    device: str
    cfg: Any


def build_stub(cfg: Any, device: str = "cpu", *, total_steps: int | None = None) -> StubBundle:
    """Build the stub deterministically from ``cfg``.

    Seeds from ``cfg.seed`` BEFORE constructing anything, so two builds of the
    same config produce bit-identical initial weights. That is what lets the
    resume test rebuild the stub from scratch after discarding the originals and
    still have a meaningful comparison: any difference in the resumed trajectory
    is attributable to the restore, never to a different initialization.

    Args:
        total_steps: Length of the learning-rate schedule, in scheduler steps.
            The two arms of a kill-and-resume comparison must pass the same
            value; see :func:`lrfr.train.schedule.build_scheduler`.
    """
    seed_everything(int(cfg.seed))

    emb_dim = int(cfg.model.emb_dim)
    num_classes = int(cfg.loss.num_classes)

    backbone = TinyBackbone(STUB_INPUT_DIM, STUB_HIDDEN_DIM, emb_dim).to(device)

    # The REAL margin head, from the real factory. Substituting nn.Linear here
    # is the single change that would make every test in this phase pass while
    # proving nothing -- see the module docstring.
    from lrfr.models.heads import build_margin_head

    head = build_margin_head(
        str(cfg.loss.margin_head),
        emb_dim,
        num_classes,
        margin=float(cfg.loss.margin),
        scale=float(cfg.loss.scale),
    ).to(device)

    train_state = build_train_state(backbone, head, cfg, device, total_steps=total_steps)

    return StubBundle(
        backbone=backbone,
        head=head,
        train_state=train_state,
        emb_dim=emb_dim,
        num_classes=num_classes,
        device=device,
        cfg=cfg,
    )


def synthetic_batch(step: int, cfg: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of feature vectors and integer labels, drawn from the GLOBAL RNG.

    Drawing from the global stream rather than from a per-step generator is
    deliberate and load-bearing. A batch that were a pure function of ``step``
    would be reproduced correctly on resume even if the ``rng`` checkpoint slot
    were dropped entirely -- so the test would pass without exercising the four
    RNG states at all. Sourcing the batch from the global stream is what gives
    that slot teeth.

    ``step`` is part of the signature so call sites read positionally and so a
    future implementation can change the sourcing without a signature change; it
    is validated rather than used to seed, for the reason above.
    """
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")

    batch_size = int(cfg.train.batch_size)
    features = torch.randn(batch_size, STUB_INPUT_DIM, device=device)
    labels = torch.randint(0, int(cfg.loss.num_classes), (batch_size,), device=device)
    return features, labels


def run_steps(
    bundle: StubBundle,
    n_steps: int,
    *,
    seed: int,
    start_step: int = 0,
    log: Any | None = None,
    steps_per_epoch: int | None = STUB_STEPS_PER_EPOCH,
) -> list[float]:
    """Run ``n_steps`` full training steps and return the per-step losses.

    Each step is a real one: forward through the backbone, margin-head loss,
    SCALED backward, ``scaler.step(optimizer)``, ``scaler.update()``, and a
    scheduler step. Nothing is stubbed out inside the step itself.

    Args:
        start_step: Global step of the first step run. A resumed arm passes the
            step it was killed at, so the epoch arithmetic and the logged step
            numbers continue rather than restart.
        steps_per_epoch: Re-seed at every multiple of this, using
            ``epoch_seed(seed, epoch)``. This is what makes D-10's
            epoch-boundary-only checkpoint cadence EXACT rather than merely
            adequate: the data order of epoch N is reconstructable from
            arithmetic, so no sampler state has to be persisted.

            Pass ``None`` to disable re-seeding entirely, in which case the
            caller owns the seeding and the trajectory depends purely on RNG
            continuity -- which is the configuration that puts the ``rng``
            checkpoint slot on trial.

    Returns:
        The loss at each step, in order.
    """
    cfg = bundle.cfg
    state = bundle.train_state
    losses: list[float] = []

    state.backbone.train()
    state.head.train()

    for offset in range(n_steps):
        step = start_step + offset
        epoch = step // steps_per_epoch if steps_per_epoch else 0

        if steps_per_epoch and step % steps_per_epoch == 0:
            seed_everything(epoch_seed(seed, epoch))

        features, labels = synthetic_batch(step, cfg, bundle.device)

        state.optimizer.zero_grad(set_to_none=True)
        embeddings = state.backbone(features)
        loss = state.head(embeddings, labels)
        state.scaler.scale(loss).backward()
        state.scaler.step(state.optimizer)
        state.scaler.update()
        state.scheduler.step()

        value = float(loss.detach())
        losses.append(value)

        if log is not None:
            log.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": value,
                    "lr": float(state.scheduler.get_last_lr()[0]),
                    "scaler_scale": float(state.scaler.get_scale())
                    if state.scaler.is_enabled()
                    else None,
                }
            )

    return losses


# ---------------------------------------------------------------------------
# Checkpoint plumbing shared by the test and the demo script.
#
# These two helpers are NOT part of the declared stub interface; they exist so
# tests/test_checkpoint_roundtrip.py and scripts/01_kill_resume_demo.py restore
# state through exactly the same code. Two hand-written restore paths would
# eventually disagree, and the demo would then be attesting to something the
# test does not check.
# ---------------------------------------------------------------------------


def checkpoint_from_bundle(
    bundle: StubBundle,
    *,
    run_id: str,
    config_hash: str,
    git_sha: str,
    epoch: int,
    global_step: int,
    samples_seen: int,
) -> CheckpointState:
    """Snapshot every learned and stochastic slot the bundle owns."""
    rng = capture_rng_state()
    state = bundle.train_state
    return CheckpointState(
        run_id=run_id,
        git_sha=git_sha,
        config_hash=config_hash,
        epoch=epoch,
        global_step=global_step,
        samples_seen=samples_seen,
        backbone=state.backbone.state_dict(),
        margin_head=state.head.state_dict(),
        optimizer=state.optimizer.state_dict(),
        scheduler=state.scheduler.state_dict(),
        scaler=state.scaler.state_dict(),
        rng_torch_cpu=rng.torch_cpu,
        rng_torch_cuda=rng.torch_cuda,
        rng_numpy=rng.numpy,
        rng_python=rng.python,
        sampler=None,
    )


#: Slot names :func:`restore_bundle` knows how to put back.
_RESTORABLE: tuple[str, ...] = (
    "backbone",
    "margin_head",
    "optimizer",
    "scheduler",
    "scaler",
    "rng",
)


def restore_bundle(
    bundle: StubBundle,
    state: CheckpointState,
    *,
    skip: Sequence[str] | Iterable[str] = (),
) -> None:
    """Restore a checkpoint into a freshly built bundle.

    Args:
        skip: Slot names to deliberately NOT restore. Used only by the negative
            control, which drops ``margin_head`` to prove the resume comparison
            can actually detect the silent failure it exists to catch. An unknown
            name raises rather than being ignored -- a typo'd skip would silently
            restore everything and turn the negative control into a second copy
            of the positive one.
    """
    skipped = set(skip)
    unknown = skipped - set(_RESTORABLE)
    if unknown:
        raise ValueError(f"unknown slot(s) to skip: {sorted(unknown)}; expected {_RESTORABLE}")

    train_state = bundle.train_state

    if "backbone" not in skipped:
        train_state.backbone.load_state_dict(state.backbone)
    if "margin_head" not in skipped:
        train_state.head.load_state_dict(state.margin_head)
    if "optimizer" not in skipped:
        train_state.optimizer.load_state_dict(state.optimizer)
    if "scheduler" not in skipped:
        train_state.scheduler.load_state_dict(state.scheduler)
    if "scaler" not in skipped and state.scaler:
        # Guarded on truthiness: a DISABLED scaler serializes as {} and
        # load_state_dict rejects an empty dict outright.
        train_state.scaler.load_state_dict(state.scaler)
    if "rng" not in skipped:
        restore_rng_state(
            RngState(
                python=state.rng_python,
                numpy=state.rng_numpy,
                torch_cpu=state.rng_torch_cpu,
                torch_cuda=state.rng_torch_cuda,
            )
        )
