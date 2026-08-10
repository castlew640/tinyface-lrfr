"""Full 13-slot checkpoint: atomic save, three-slot rotation, guarded load.

The schema is built COMPLETE now, before any training phase exists to consume
it. That is deliberate and settled: the slots that matter most fail SILENTLY
when omitted, so discovering them later means debugging a mysterious loss curve
rather than reading an error message.

  * ``margin_head`` holds the learned class-centre matrix. Omit it and a resume
    re-initializes every class centre -- nonsense loss, wasted epochs, no error.
  * ``scaler`` holds the AMP loss scale. Omit it and the scale restarts at 65536,
    producing a burst of skipped/inf steps after every single resume.

Neither announces itself. Both are cheap to carry and expensive to discover.

WRITE CADENCE -- epoch boundaries only
--------------------------------------
Justified, not compromised. The training split is roughly 7,800 images and an
epoch is about a minute on a T4, so the worst case a preemption can cost is one
epoch. It also sidesteps a real gap rather than papering over it: PyTorch
samplers expose no native ``state_dict``, so a correct mid-epoch resume would
need custom data-order restoration that the dataset size does not justify. The
``sampler`` slot exists in the schema and accepts a dict; its state-dict hook
stays unimplemented until an epoch actually gets long enough to matter.

THREE RETENTION SLOTS
---------------------
``last``, ``prev``, ``best``. ``prev`` is not redundancy for its own sake -- it
is what makes the atomic guarantee MEANINGFUL. Atomicity alone says a write
either lands or does not; ``prev`` is what guarantees that a killed write still
leaves a loadable earlier state to resume from. Rotation therefore copies
``last`` to ``prev`` BEFORE the new ``last`` is written, never after.

``best`` is selected on a validation mini-protocol, NEVER on the test protocol.
Selecting a retention slot on test data is test-set leakage and would silently
invalidate the headline number this project exists to report.

DESERIALIZATION
---------------
Loads under ``torch.load(..., weights_only=True)``. Every RNG state is stored as
plain bytes, lists, ints, and tuples specifically so no custom global has to be
allowlisted -- a checkpoint is a file that arrives from a previous session,
possibly a different host, and unpickling it arbitrarily is a code-execution
path.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch

from lrfr.storage import LocalStore

__all__ = [
    "CHECKPOINT_SLOTS",
    "CheckpointLoadError",
    "CheckpointSchemaError",
    "CheckpointState",
    "ConfigDriftError",
    "ENVELOPE_FIELDS",
    "SLOT_BEST",
    "SLOT_FIELDS",
    "SLOT_LAST",
    "SLOT_PREV",
    "load_checkpoint",
    "save_checkpoint",
]

#: Retention slot names. These name FILES on disk. Note that ``SLOT_BEST`` and
#: the ``"best"`` entry in CHECKPOINT_SLOTS are different things sharing a word:
#: one is a retention file, the other is a payload key carrying best-metric
#: bookkeeping. Every retention file contains every payload key.
SLOT_LAST = "last"
SLOT_PREV = "prev"
SLOT_BEST = "best"

#: The artifact kind every checkpoint is written under. Mirrorable.
ARTIFACT_KIND = "checkpoint"

#: The 13 slots, in order. This is the recorded slot inventory read literally:
#: the four RNG states counted as the single group the decision names them as,
#: the epoch/step/samples-seen counters counted separately as listed, and
#: best-metric bookkeeping as one group. Do not re-derive, collapse, or expand
#: it, and do not try to reach 13 by some other grouping.
CHECKPOINT_SLOTS: tuple[str, ...] = (
    "backbone",
    "margin_head",
    "optimizer",
    "scheduler",
    "scaler",
    "epoch",
    "global_step",
    "samples_seen",
    "rng",
    "sampler",
    "best",
    "config_hash",
    "git_sha",
)

#: Slot name -> the CheckpointState fields it carries. Fixed, not a judgement call.
SLOT_FIELDS: dict[str, tuple[str, ...]] = {
    "backbone": ("backbone",),
    "margin_head": ("margin_head",),
    "optimizer": ("optimizer",),
    "scheduler": ("scheduler",),
    "scaler": ("scaler",),
    "epoch": ("epoch",),
    "global_step": ("global_step",),
    "samples_seen": ("samples_seen",),
    "rng": ("rng_torch_cpu", "rng_torch_cuda", "rng_numpy", "rng_python"),
    "sampler": ("sampler",),
    "best": ("best_metric", "best_step"),
    "config_hash": ("config_hash",),
    "git_sha": ("git_sha",),
}

#: Envelope identity rather than training state, which is why these two are not
#: among the 13. They are NOT thereby exempt from the completeness guarantee:
#: they are written as payload keys alongside the 13 and required on load
#: exactly as the 13 are.
ENVELOPE_FIELDS: tuple[str, ...] = ("run_id", "format_version")


class CheckpointSchemaError(RuntimeError):
    """A checkpoint payload is missing one or more required slot or envelope keys."""


class ConfigDriftError(RuntimeError):
    """A checkpoint's recorded config_hash or git_sha differs from what was expected."""


class CheckpointLoadError(RuntimeError):
    """Every candidate retention slot was unreadable."""


@dataclass
class CheckpointState:
    """Everything required to resume a run exactly where it stopped."""

    # --- identity / guards ---
    run_id: str
    git_sha: str
    config_hash: str
    format_version: int = 1
    # --- position ---
    epoch: int = 0
    global_step: int = 0
    samples_seen: int = 0
    # --- learned state ---
    backbone: dict | None = None
    margin_head: dict | None = None
    optimizer: dict | None = None
    scheduler: dict | None = None
    scaler: dict | None = None
    # --- stochastic state ---
    rng_torch_cpu: bytes | None = None
    rng_torch_cuda: list | None = None
    rng_numpy: tuple | None = None
    rng_python: tuple | None = None
    sampler: dict | None = None
    # --- selection ---
    best_metric: float = float("-inf")
    best_step: int = -1


def _validate_schema() -> None:
    """Prove the schema is self-consistent, at import time.

    Pure computation over dataclass fields -- no I/O, so this respects the
    nothing-executes-at-import rule.

    A bare ``len(CHECKPOINT_SLOTS) == 13`` check would pass under ANY 13-name
    grouping, including one that quietly dropped the config_hash or git_sha
    guards. That is not the guarantee this schema exists to buy. Instead:
    every slot maps to fields, and the union of those fields with the envelope
    covers the dataclass exactly. Adding a field without assigning it to a slot
    therefore fails HERE, at import, rather than producing checkpoints that are
    silently missing it.
    """
    slot_names = set(CHECKPOINT_SLOTS)
    if set(SLOT_FIELDS) != slot_names:
        raise RuntimeError(
            "SLOT_FIELDS does not cover CHECKPOINT_SLOTS; symmetric difference: "
            f"{sorted(set(SLOT_FIELDS) ^ slot_names)}"
        )
    if len(CHECKPOINT_SLOTS) != len(slot_names):
        raise RuntimeError(f"CHECKPOINT_SLOTS contains duplicates: {CHECKPOINT_SLOTS}")

    covered = {name for group in SLOT_FIELDS.values() for name in group} | set(ENVELOPE_FIELDS)
    declared = {f.name for f in fields(CheckpointState)}
    if covered != declared:
        raise RuntimeError(
            "CheckpointState fields are not fully reachable from SLOT_FIELDS + "
            f"ENVELOPE_FIELDS; symmetric difference: {sorted(covered ^ declared)}. "
            "Every field must be assigned to a slot or to the envelope, or a "
            "checkpoint could be written silently missing it."
        )


_validate_schema()


def _slot_key(slot: str) -> str:
    return f"{slot}.pt"


def _state_to_payload(state: CheckpointState) -> dict:
    """Every one of the 13 slots plus both envelope fields, present even when None.

    Writing None explicitly rather than omitting the key is what makes a partial
    checkpoint impossible: absence on load always means corruption or a schema
    change, never "this field just happened to be empty".
    """
    payload: dict = {}
    for slot in CHECKPOINT_SLOTS:
        names = SLOT_FIELDS[slot]
        if len(names) == 1:
            payload[slot] = getattr(state, names[0])
        else:
            payload[slot] = {name: getattr(state, name) for name in names}
    for name in ENVELOPE_FIELDS:
        payload[name] = getattr(state, name)
    return payload


def _payload_to_state(payload: dict, source: Path | str) -> CheckpointState:
    """Rebuild a CheckpointState, refusing anything incomplete."""
    if not isinstance(payload, dict):
        raise CheckpointSchemaError(f"{source}: payload is {type(payload).__name__}, expected dict")

    required = (*CHECKPOINT_SLOTS, *ENVELOPE_FIELDS)
    missing = [key for key in required if key not in payload]
    if missing:
        raise CheckpointSchemaError(
            f"{source}: checkpoint payload is missing required key(s): "
            f"{', '.join(missing)}. Expected all {len(CHECKPOINT_SLOTS)} slot keys "
            f"and both envelope keys."
        )

    kwargs: dict = {}
    for slot in CHECKPOINT_SLOTS:
        names = SLOT_FIELDS[slot]
        if len(names) == 1:
            kwargs[names[0]] = payload[slot]
            continue
        group = payload[slot]
        if not isinstance(group, dict):
            raise CheckpointSchemaError(
                f"{source}: slot {slot!r} should be a dict of {list(names)}, "
                f"got {type(group).__name__}"
            )
        group_missing = [name for name in names if name not in group]
        if group_missing:
            raise CheckpointSchemaError(
                f"{source}: slot {slot!r} is missing field(s): {', '.join(group_missing)}"
            )
        for name in names:
            kwargs[name] = group[name]

    for name in ENVELOPE_FIELDS:
        kwargs[name] = payload[name]

    return CheckpointState(**kwargs)


def _read_payload(path: Path) -> dict:
    return torch.load(path, weights_only=True, map_location="cpu")


def _incumbent_best_metric(store: LocalStore) -> float | None:
    """best_metric currently held in the best slot, or None if there is none."""
    key = _slot_key(SLOT_BEST)
    if not store.exists(key):
        return None
    try:
        payload = _read_payload(Path(store.get(key)))
    except Exception:
        # An unreadable best slot must not block promotion of a good candidate.
        return None
    group = payload.get("best")
    if isinstance(group, dict) and "best_metric" in group:
        return group["best_metric"]
    return None


def save_checkpoint(
    state: CheckpointState,
    store: LocalStore,
    *,
    promote_best: bool = False,
) -> Path:
    """Write ``state`` to the last slot, rotating the previous last into prev.

    The store must be rooted at the run's own directory: keys are bare slot
    filenames, which is what lets :func:`load_checkpoint` find them without
    being told a run id.

    Writes go through ``store.put(kind="checkpoint")`` and therefore through the
    atomic writer. This never calls ``torch.save`` on a final path -- doing so
    is precisely how a preempted session leaves a truncated file under a name
    that claims to be a complete checkpoint.

    Args:
        promote_best: Replace the best slot if ``state.best_metric`` STRICTLY
            improves on the incumbent. Ties retain the incumbent, so the best
            slot cannot churn between equally-good states.

    Returns:
        Path of the written last-slot file.
    """
    payload = _state_to_payload(state)

    # Rotate BEFORE overwriting. Copying last -> prev after writing the new last
    # would mean a kill between the two leaves prev holding a duplicate of last
    # and no earlier state at all.
    last_key = _slot_key(SLOT_LAST)
    if store.exists(last_key):
        previous_bytes = Path(store.get(last_key)).read_bytes()
        store.put(
            _slot_key(SLOT_PREV),
            kind=ARTIFACT_KIND,
            write_fn=lambda fh: fh.write(previous_bytes),
        )

    path = store.put(last_key, kind=ARTIFACT_KIND, write_fn=lambda fh: torch.save(payload, fh))

    if promote_best:
        incumbent = _incumbent_best_metric(store)
        if incumbent is None or state.best_metric > incumbent:
            store.put(
                _slot_key(SLOT_BEST),
                kind=ARTIFACT_KIND,
                write_fn=lambda fh: torch.save(payload, fh),
            )

    return path


def _assert_no_drift(
    state: CheckpointState,
    expect_config_hash: str | None,
    expect_git_sha: str | None,
    allow_config_drift: bool,
) -> None:
    if allow_config_drift:
        return
    drift = []
    if expect_config_hash is not None and state.config_hash != expect_config_hash:
        drift.append(f"config_hash: expected {expect_config_hash!r}, found {state.config_hash!r}")
    if expect_git_sha is not None and state.git_sha != expect_git_sha:
        drift.append(f"git_sha: expected {expect_git_sha!r}, found {state.git_sha!r}")
    if drift:
        raise ConfigDriftError(
            "refusing to resume into a different configuration -- "
            + "; ".join(drift)
            + ". Silent config drift is the worst reproducibility bug precisely "
            "because nothing errors; pass allow_config_drift=True to override "
            "deliberately."
        )


def load_checkpoint(
    store: LocalStore,
    *,
    slot: str = SLOT_LAST,
    expect_config_hash: str | None = None,
    expect_git_sha: str | None = None,
    allow_config_drift: bool = False,
) -> CheckpointState | None:
    """Load a checkpoint, falling back from last to prev when last is unusable.

    Returns:
        The state, or ``None`` when no checkpoint exists at all. A cold start is
        a normal condition, not an error -- the first run of any experiment hits
        it, and raising would force every caller to wrap the call.

    Raises:
        CheckpointSchemaError: A payload parsed but is missing required keys.
            Not a fallback condition: a structurally incomplete checkpoint is a
            real problem and must surface rather than be silently skipped.
        ConfigDriftError: Recorded config_hash or git_sha differs from expected.
        CheckpointLoadError: Every present slot was unreadable. Raised rather
            than returning a partially populated state, which would resume into
            a subtly wrong run.
    """
    candidates = [slot]
    if slot == SLOT_LAST:
        candidates.append(SLOT_PREV)

    present = [name for name in candidates if store.exists(_slot_key(name))]
    if not present:
        return None

    failures: list[str] = []
    for candidate in present:
        path = Path(store.get(_slot_key(candidate)))
        try:
            payload = _read_payload(path)
        except Exception as exc:
            # Zero-length, truncated, or otherwise undeserializable -- exactly
            # what a kill mid-write produces. Try the next slot.
            failures.append(f"{candidate}: {type(exc).__name__}: {exc}")
            continue

        state = _payload_to_state(payload, path)
        _assert_no_drift(state, expect_config_hash, expect_git_sha, allow_config_drift)
        return state

    raise CheckpointLoadError(
        "no usable checkpoint: " + "; ".join(failures) + ". Both the requested slot "
        "and its fallback failed to deserialize."
    )
