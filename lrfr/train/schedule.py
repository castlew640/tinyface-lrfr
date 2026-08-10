"""Optimizer, scheduler, and AMP grad-scaler construction, from config alone.

WHY A FACTORY RATHER THAN INLINE CONSTRUCTION. Three of the thirteen checkpoint
slots -- ``optimizer``, ``scheduler``, ``scaler`` -- are only restorable onto an
object that was built the same way it was built before the kill. If the training
loop, the resume path, and the test each constructed their own optimizer, a
divergence between them would surface as a subtly wrong resume with no error
message. One factory, called by all three, makes that divergence impossible to
express.

CLOSED OVER ITS INPUTS. Nothing here reads the environment, a global, or a file.
Every value comes from the passed ``cfg``, which is the same object whose
resolved rendering is hashed into ``config_hash`` and recorded in the
checkpoint. That is what makes "resuming into a different configuration is
refused" a claim about the actual optimizer, not just about a string.

THE GRAD SCALER IS ENABLED ON BOTH DEVICES
------------------------------------------
``torch.amp.GradScaler`` supports a CPU device with real state, so this module
builds an ENABLED scaler on cpu as well as cuda whenever ``cfg.train.amp`` is
set. A disabled scaler returns an EMPTY ``state_dict()``, which would make the
``scaler`` checkpoint slot carry nothing at all on the only device this project's
test host has -- and that slot exists precisely because the loss scale restarts
at 65536 on a resume that drops it, producing a burst of skipped steps. A slot
proven to round-trip an empty dict proves nothing. Enabled on cpu, the scaler
carries a live scale and growth tracker that the resume test can actually check.

Loss scaling is exact in float32 for the power-of-two scales the scaler uses, so
enabling it on cpu does not perturb the bit-identical CPU determinism claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

__all__ = [
    "TrainState",
    "WARMUP_FRACTION",
    "build_optimizer",
    "build_scaler",
    "build_scheduler",
    "build_train_state",
]

#: Fraction of the schedule spent warming up before the cosine decay begins.
#: A module constant rather than a config field on purpose: it is a property of
#: the schedule SHAPE, and adding it to the config would change ``config_hash``
#: for every existing run without changing anything a run means.
WARMUP_FRACTION = 0.05


@dataclass
class TrainState:
    """The five objects that must be rebuilt identically to resume a run.

    Frozen in SHAPE rather than in value -- the objects are mutated in place by
    every step. What must not vary is the set of things a resume has to restore,
    which is why this is a dataclass and not a loose tuple.
    """

    backbone: nn.Module
    head: nn.Module
    optimizer: Optimizer
    scheduler: LRScheduler
    scaler: torch.amp.GradScaler


def build_optimizer(params: Iterable[nn.Parameter], cfg: Any) -> Optimizer:
    """AdamW over ``params`` at the configured learning rate and weight decay.

    ``params`` is passed in rather than derived from a model because the margin
    head's class-centre matrix is a separate module with its own parameters. An
    optimizer built from ``backbone.parameters()`` alone would leave the class
    centres frozen at their initialization -- which looks like slow convergence,
    not like a bug, and is the same silent-failure family the margin-head
    checkpoint slot exists to defend against.
    """
    return torch.optim.AdamW(
        list(params),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
    )


def build_scheduler(
    optimizer: Optimizer,
    cfg: Any,
    *,
    total_steps: int | None = None,
) -> LRScheduler:
    """Warmup-then-cosine schedule, as a ``LambdaLR``.

    Args:
        total_steps: Length of the schedule in ``scheduler.step()`` calls.
            Defaults to ``cfg.train.epochs``, i.e. one scheduler step per epoch.
            Callers that step per batch pass the total batch count instead; the
            two arms of a kill-and-resume comparison MUST pass the same value,
            since a schedule of a different length is a different experiment.

    ``LambdaLR`` is chosen over ``SequentialLR`` for the state dict: it stores
    plain floats and ints (the lambda itself is stored as ``None`` and supplied
    again at construction), so the scheduler slot deserializes under
    ``torch.load(..., weights_only=True)`` with nothing allowlisted.
    """
    total = int(total_steps) if total_steps is not None else int(cfg.train.epochs)
    total = max(1, total)
    warmup = max(1, int(round(total * WARMUP_FRACTION)))

    def _factor(step: int) -> float:
        # Linear warmup. Step 0 gets 1/warmup rather than 0.0 -- a zero first
        # learning rate makes the first update a no-op, which silently discards
        # a step and shifts the whole trajectory by one.
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _factor)


def build_scaler(cfg: Any, device: str) -> torch.amp.GradScaler:
    """An AMP grad scaler for ``device``, enabled per ``cfg.train.amp``.

    Enabled on cpu as well as cuda -- see the module docstring. The returned
    object always has a real ``state_dict``; when ``cfg.train.amp`` is false it
    is a real but disabled scaler rather than ``None``, so the checkpoint slot is
    never conditionally absent.
    """
    return torch.amp.GradScaler(device, enabled=bool(cfg.train.amp))


def build_train_state(
    backbone: nn.Module,
    head: nn.Module,
    cfg: Any,
    device: str,
    *,
    total_steps: int | None = None,
) -> TrainState:
    """Bundle backbone, head, optimizer, scheduler, and scaler.

    The optimizer spans BOTH modules' parameters; see :func:`build_optimizer`.
    """
    params = [*backbone.parameters(), *head.parameters()]
    optimizer = build_optimizer(params, cfg)
    return TrainState(
        backbone=backbone,
        head=head,
        optimizer=optimizer,
        scheduler=build_scheduler(optimizer, cfg, total_steps=total_steps),
        scaler=build_scaler(cfg, device),
    )
