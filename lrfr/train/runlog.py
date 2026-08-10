"""Append-and-flush JSONL run log: the reproducibility artifact, not a convenience.

``runs/<run_id>/log.jsonl``, one JSON object per line, one line per step.

WHY FLUSH AND FSYNC ON EVERY APPEND. A free-tier session is preempted as a
matter of course, not as an edge case. Python's default buffering holds several
kilobytes -- hundreds of steps -- so a hard kill on a buffered log silently
discards the most recent and most interesting part of the trajectory: the part
right before the thing that killed it. The per-append fsync costs a syscall per
step, which is nothing next to a forward-backward pass, and it is what lets the
final notebook plot a curve that is actually complete.

The corollary is the one worth stating: because every record is already on the
device, this file is readable by ANOTHER process while the writer is still
running, and it survives the writer being killed. That is tested by spawning a
separate interpreter -- reading it from the writing process would pass even with
a fully buffered write that never reached the filesystem.

W&B IS OPT-IN AND ABSENT HERE
-----------------------------
No experiment-tracking client is imported at module scope, no credential is
read, and nothing fails when no tracking service is configured. No tracking
credentials have been confirmed for this project, so the plain JSONL log is the
default and the ground truth. A tracking integration, if one is ever added, is
an additional sink alongside this file -- never a replacement for it, because a
remote sink cannot be reread by a CPU-only session with no network.

RECOVERY SEMANTICS
------------------
A kill mid-``write`` can leave the LAST line truncated. :func:`read_log` discards
exactly that -- a trailing line that is not valid JSON -- and says so on stderr.
A malformed line anywhere else is a different failure: it means the file was
corrupted rather than merely cut short, and silently skipping it would quietly
shorten a trajectory while the plot still looked plausible. That raises.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["RunLog", "loss_trajectory", "read_log"]


class RunLog:
    """An append-only JSONL log that is durable after every single append.

    Args:
        path: Destination file. Parent directories are created on construction;
            this is the one place in the package that creates a directory
            eagerly, because a log that cannot be opened must fail at the top of
            a run rather than at the first step.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Line buffering is not enough on its own (it does not fsync), but it
        # keeps the flush cheap by ensuring at most one line is ever pending.
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)
        self._closed = False

    def append(self, record: dict[str, Any]) -> None:
        """Serialize ``record`` as one line, then flush AND fsync it.

        Raises:
            ValueError: ``record`` is not JSON-serializable. Refused rather than
                coerced with ``default=str``: a tensor silently rendered as
                ``"tensor(0.51)"`` would produce a log that parses and plots but
                whose numbers are strings.
        """
        if self._closed:
            raise ValueError(f"{self.path}: append after close()")
        try:
            line = json.dumps(record, sort_keys=True)
        except TypeError as exc:
            raise ValueError(
                f"{self.path}: record is not JSON-serializable ({exc}). Convert "
                f"tensors with float()/int() at the call site rather than letting "
                f"the log stringify them."
            ) from exc

        self._handle.write(line + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        """Idempotent, so a ``finally:`` block never masks the real exception."""
        if not self._closed:
            self._handle.close()
            self._closed = True

    def __enter__(self) -> RunLog:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def read_log(path: Path | str) -> list[dict[str, Any]]:
    """Parse a JSONL log, tolerating exactly one truncated trailing line.

    Raises:
        ValueError: A line other than the last is not a JSON object. See the
            module docstring for why this is not tolerated.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if not text:
        return []

    lines = text.split("\n")
    # A well-formed file ends with a newline, so the final split element is "".
    trailing = lines.pop() if lines else ""

    records: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path}: line {number} is not valid JSON ({exc}). Only a "
                f"truncated FINAL line is recoverable; a malformed line in the "
                f"middle means the file is corrupt, and skipping it would "
                f"silently shorten the trajectory."
            ) from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}: line {number} is a {type(record).__name__}, expected object")
        records.append(record)

    if trailing.strip():
        # Exactly the shape a kill mid-write leaves behind.
        print(
            f"[lrfr.runlog] {path}: discarded a truncated trailing line; "
            f"kept {len(records)} record(s). This is the expected residue of a "
            f"killed process, not corruption.",
            file=sys.stderr,
        )

    return records


def loss_trajectory(path: Path | str) -> list[float]:
    """The ``loss`` field of every record, ordered by ``step``.

    Ordered by the recorded step rather than by file order because a resumed run
    appends its second half to the same file, and trusting file order would make
    the trajectory depend on how the halves happened to be interleaved.

    Raises:
        ValueError: A record lacks ``step`` or ``loss``, or two records claim the
            same step. Duplicate steps mean a resume replayed work it had already
            logged; picking one silently would hide exactly the double-counting
            bug a kill-and-resume test exists to catch.
    """
    path = Path(path)
    by_step: dict[int, float] = {}
    for record in read_log(path):
        if "step" not in record or "loss" not in record:
            raise ValueError(
                f"{path}: record {record!r} lacks 'step' or 'loss'; a trajectory "
                f"cannot be ordered from it."
            )
        step = int(record["step"])
        if step in by_step:
            raise ValueError(
                f"{path}: step {step} is logged more than once. A resume that "
                f"replays already-logged steps is a real bug, not a formatting "
                f"detail."
            )
        by_step[step] = float(record["loss"])

    return [by_step[step] for step in sorted(by_step)]
