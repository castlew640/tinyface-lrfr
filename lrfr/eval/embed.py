"""The Embedder interface and flip-test feature fusion.

Evaluation depends on exactly one thing: something that maps an image batch to
``(embedding, norm)``. An off-the-shelf checkpoint, a fine-tuned one, or an
SR-front-end wrapper all satisfy it, and the same scorer scores each of them.
The extraction loop that drives an Embedder over the image cache needs the
Phase 2 cache layout, so it lands in Phase 4.

Flip-test and the fusion method both change the reported number and default
silently in the reference script (``--use_flip_test True``,
``--fusion_method pre_norm_vector_add``). They are therefore explicit
:class:`EvalFlags` fields, recorded in every run manifest. The fusion arithmetic
is a port of the reference ``fuse_features_with_norm``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

import torch

__all__ = ["FUSION_METHODS", "EvalFlags", "Embedder", "fuse_flip", "l2_normalize"]

#: Fusion methods the reference script offers and this port implements.
FUSION_METHODS: tuple[str, ...] = ("pre_norm_vector_add", "norm_weighted_avg", "average", "concat")


@dataclass(frozen=True)
class EvalFlags:
    """Every evaluation switch that moves the number without raising an error.

    Defaults match the reference script, so a run with default flags is the
    comparable run.
    """

    flip_test: bool = True
    fusion_method: str = "pre_norm_vector_add"
    similarity: str = "inner_product_l2"
    tie_rule: str = "optimistic"
    gallery: str = "match+distractor"

    def __post_init__(self) -> None:
        if self.fusion_method not in FUSION_METHODS:
            raise ValueError(f"fusion_method must be one of {FUSION_METHODS}")
        if self.similarity != "inner_product_l2" or self.tie_rule != "optimistic":
            raise ValueError("only inner_product_l2 similarity and optimistic ties are implemented")
        if self.gallery not in ("match+distractor", "match_only"):
            raise ValueError("gallery must be 'match+distractor' or 'match_only'")

    def as_dict(self) -> dict:
        return asdict(self)


@runtime_checkable
class Embedder(Protocol):
    """Maps a (B, 3, H, W) batch to ``(embedding (B, D), norm (B, 1) or None)``."""

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]: ...


def l2_normalize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x / ||x||, ||x||)`` along dim 1."""
    norm = torch.norm(x, 2, 1, True)
    return x / norm, norm


def fuse_flip(
    emb: torch.Tensor,
    norm: torch.Tensor | None,
    emb_flip: torch.Tensor,
    norm_flip: torch.Tensor | None,
    method: str = "pre_norm_vector_add",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse an embedding with its horizontally-flipped twin, as the reference does.

    Inputs are the backbone's unit embeddings and their pre-normalisation
    norms. Returns ``(fused unit embedding, fused norm)``.
    """
    if method not in FUSION_METHODS:
        raise ValueError(f"unknown fusion method {method!r}")
    stacked = torch.stack([emb, emb_flip], dim=0)
    norms = None if norm is None else torch.stack([norm, norm_flip], dim=0)
    if norms is None and method in ("norm_weighted_avg", "pre_norm_vector_add"):
        raise ValueError(f"{method} needs the embedding norms")

    if method == "norm_weighted_avg":
        weights = norms / norms.sum(dim=0, keepdim=True)
        fused, _ = l2_normalize((stacked * weights).sum(dim=0))
        fused_norm = norms.mean(dim=0)
    elif method == "pre_norm_vector_add":
        fused, fused_norm = l2_normalize((stacked * norms).sum(dim=0))
    elif method == "average":
        fused, _ = l2_normalize(stacked.sum(dim=0))
        fused_norm = torch.ones((len(fused), 1)) if norms is None else norms.mean(dim=0)
    else:  # concat
        # The reference does NOT renormalise after concatenation, so the result
        # has norm sqrt(2) and is not unit length. Renormalised here, because the
        # scorer requires unit vectors; scores scale by 1/2, ranks unchanged.
        fused, _ = l2_normalize(torch.cat([stacked[0], stacked[1]], dim=-1))
        fused_norm = torch.ones((len(fused), 1)) if norms is None else norms.mean(dim=0)
    return fused, fused_norm
