"""Margin-head factory. Owns the learnable class-centre matrix.

WHY THIS EXISTS IN THE REPRODUCIBILITY PHASE, before any training. The head
returned here is a separate ``nn.Module`` holding a learnable class-centre
matrix of shape ``(emb_dim, num_classes)`` with its own ``state_dict``. That
parameter is a checkpoint slot in its own right, and it is one of the two slots
that fail SILENTLY when omitted: a resume that does not restore it quietly
re-initializes every class centre, producing a nonsense loss curve with no error
message and no traceback to follow. Building the head now is what makes that
slot real enough to test.

Margin losses are taken from an established library rather than reimplemented.
Hand-rolling them is explicitly out of scope for this project, and a subtly
wrong margin implementation is another silent failure.

PURITY. This module imports torch and the margin-loss library and NOTHING
project-local -- no I/O, no config globals, no filesystem. That keeps it
trivially unit-testable and is asserted by a grep in the plan's acceptance
criteria.
"""

from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn
from pytorch_metric_learning.losses import ArcFaceLoss, CosFaceLoss

__all__ = ["MARGIN_HEADS", "MarginHeadError", "build_margin_head"]


class MarginHeadError(ValueError):
    """An unknown margin-head name was requested."""


#: Name -> constructor. Both take ``num_classes`` and ``embedding_size`` and
#: expose the class-centre matrix as parameter ``W``.
MARGIN_HEADS: dict[str, Callable[..., nn.Module]] = {
    "arcface": ArcFaceLoss,
    "cosface": CosFaceLoss,
}


def build_margin_head(name: str, emb_dim: int, num_classes: int, **kwargs) -> nn.Module:
    """Construct a margin head by name.

    Args:
        name: Key in :data:`MARGIN_HEADS`, case-insensitive.
        emb_dim: Embedding dimensionality (the library calls this ``embedding_size``).
        num_classes: Number of identities; sets the class-centre matrix width.
        **kwargs: Passed through, e.g. ``margin=`` and ``scale=``.

    Raises:
        MarginHeadError: ``name`` is not registered. Raised rather than falling
            back to a default, because silently substituting a different margin
            loss would change the result while looking like it worked.
    """
    key = name.lower().strip()
    if key not in MARGIN_HEADS:
        raise MarginHeadError(
            f"unknown margin head {name!r}; expected one of {sorted(MARGIN_HEADS)}"
        )
    return MARGIN_HEADS[key](num_classes=num_classes, embedding_size=emb_dim, **kwargs)
