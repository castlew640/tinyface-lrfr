"""Four-stream seeding, plus RNG capture/restore feeding the checkpoint slots.

One ``seed_everything()``, four RNG streams, and capture/restore symmetry. The
capture half is the direct source of the checkpoint's ``rng`` slot group: a
resume that does not restore these draws different data order and different
augmentations than the run it claims to continue.

SERIALIZATION SHAPE. Everything :func:`capture_rng_state` returns is plain
bytes, tuples, lists, ints, floats, and strings -- no tensors, no ndarrays. That
is deliberate: the checkpoint loads under ``torch.load(..., weights_only=True)``,
which refuses to reconstruct arbitrary objects, so a state carrying an ndarray
would force the loader to allowlist a global and reopen the deserialization
hole that setting is there to close.

HONESTY. Seeding makes a run repeatable on the SAME host, GPU, driver, and torch
build. PyTorch guarantees nothing across releases, platforms, or CPU-to-GPU, so
every claim this project makes must be scoped to the facts recorded on
:class:`lrfr.env.Env`, never stated bare.
"""

from __future__ import annotations

import os
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy
import torch

__all__ = [
    "RNG_STREAMS",
    "RngState",
    "SeedError",
    "capture_rng_state",
    "epoch_seed",
    "restore_rng_state",
    "seed_everything",
    "worker_init_fn_factory",
]

#: The four seeded streams, in declaration order. Restoring is order-independent
#: (the streams are mutually independent), which is asserted by test.
RNG_STREAMS: tuple[str, ...] = ("python", "numpy", "torch_cpu", "torch_cuda")

#: numpy's legacy seeding accepts only [0, 2**32).
_NUMPY_SEED_MODULUS = 2**32

#: Required by some cuBLAS kernels before ``use_deterministic_algorithms`` will
#: permit them. Must be set before the CUDA context initializes to take effect.
_CUBLAS_WORKSPACE_CONFIG = ":4096:8"


class SeedError(ValueError):
    """An absent or unusable seed was supplied."""


def seed_everything(seed: int, *, deterministic: bool = True) -> int:
    """Seed all four RNG streams and pin deterministic kernel selection.

    Args:
        seed: The seed to apply. Guarded on ``is None``, never on truthiness --
            seed 0 is a perfectly good seed and must not be mistaken for "no
            seed given". That falsy-zero confusion is the exact bug this guard
            exists to prevent.
        deterministic: Also disable cuDNN autotuning and demand deterministic
            algorithms. Left on by default; turning it off trades the
            reproducibility claim for speed.

    Returns:
        The seed actually applied, so callers can record it.

    Raises:
        SeedError: ``seed`` is None or is not an integer. Refusing beats
            silently drawing a random seed, which would produce a run that
            cannot be reproduced and does not know it.
    """
    if seed is None:
        raise SeedError(
            "seed_everything() requires an explicit seed; got None. "
            "Silently choosing a random seed would produce an unreproducible run."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SeedError(f"seed must be an int, got {type(seed).__name__}: {seed!r}")

    random.seed(seed)
    numpy.random.seed(seed % _NUMPY_SEED_MODULUS)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", _CUBLAS_WORKSPACE_CONFIG)
        torch.use_deterministic_algorithms(True)

    return seed


def epoch_seed(base_seed: int, epoch: int) -> int:
    """Per-epoch sampler seed.

    Deriving the epoch's shuffle from the base seed is what makes
    epoch-boundary-only checkpointing EXACT rather than merely adequate: a
    resume at epoch N reconstructs epoch N's data order from arithmetic instead
    of needing sampler state that PyTorch does not expose.
    """
    return base_seed + epoch


def worker_init_fn_factory(base_seed: int, epoch: int) -> Callable[[int], None]:
    """Build a DataLoader ``worker_init_fn`` seeded from (base_seed, epoch, worker_id).

    Each worker gets a distinct, reproducible stream. Without this, forked
    workers inherit one parent state and either duplicate augmentations across
    workers or vary with worker scheduling -- both silently unreproducible.

    Pair this with an explicit ``generator=`` on the DataLoader; the two cover
    different halves of the ordering.
    """
    base = epoch_seed(base_seed, epoch)

    def _worker_init(worker_id: int) -> None:
        derived = (base * 1_000_003 + worker_id) % _NUMPY_SEED_MODULUS
        random.seed(derived)
        numpy.random.seed(derived)
        torch.manual_seed(derived)

    return _worker_init


@dataclass(frozen=True)
class RngState:
    """A point-in-time snapshot of all four streams, in serializable form."""

    python: tuple
    numpy: tuple
    torch_cpu: bytes
    torch_cuda: list


def _numpy_state_to_plain(state: tuple) -> tuple:
    """('MT19937', ndarray[624], pos, has_gauss, cached) -> all-plain tuple."""
    name, keys, pos, has_gauss, cached = state
    return (str(name), tuple(int(k) for k in keys), int(pos), int(has_gauss), float(cached))


def _plain_to_numpy_state(plain: tuple) -> tuple:
    name, keys, pos, has_gauss, cached = plain
    return (name, numpy.array(keys, dtype=numpy.uint32), pos, has_gauss, cached)


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(tensor.to(torch.uint8).cpu().numpy().tobytes())


def _bytes_to_tensor(raw: bytes) -> torch.Tensor:
    # frombuffer over a mutable copy: the ByteTensor must own writable storage,
    # and torch warns (or fails) when handed an immutable buffer.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()


def capture_rng_state() -> RngState:
    """Snapshot all four streams.

    On a CPU-only host the CUDA stream captures as an empty list -- absence of a
    GPU is a normal condition here, not an error.
    """
    return RngState(
        python=random.getstate(),
        numpy=_numpy_state_to_plain(numpy.random.get_state()),
        torch_cpu=_tensor_to_bytes(torch.get_rng_state()),
        torch_cuda=[_tensor_to_bytes(t) for t in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    )


def restore_rng_state(state: RngState) -> None:
    """Restore all four streams.

    Order-independent: the streams are mutually independent, so restoring them
    in any order yields the same subsequent draws. Nothing here calls
    ``manual_seed``, which would cross-contaminate the CPU and CUDA streams.

    A CUDA state captured on a GPU host restores as a no-op on a CPU-only host
    rather than raising, so a checkpoint stays loadable for CPU-side analysis.
    """
    random.setstate(state.python)
    numpy.random.set_state(_plain_to_numpy_state(state.numpy))
    torch.set_rng_state(_bytes_to_tensor(state.torch_cpu))

    if state.torch_cuda and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([_bytes_to_tensor(raw) for raw in state.torch_cuda])
