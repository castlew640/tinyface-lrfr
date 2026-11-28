"""Test-protocol run budget: an append-only, fsynced log (EVAL-10).

TinyFace has no validation split, so every look at the test protocol is a
chance to select on it. The budget makes the number of looks finite, declared
in advance, and published.

A run is charged when it is RESERVED, before scoring starts, not when it
completes. A run that crashed after its score matrix existed could still have
been seen, so it counts. Each reservation is followed by a ``complete`` record
carrying the metrics; a reservation without one is a crashed run, and it stays
in the published log.

Only protocols named in ``charged_protocols`` are counted. Runs on the
validation mini-protocol are free, because that is where model selection is
supposed to happen.

WHERE THE LOG LIVES MATTERS. A budget in an ephemeral session directory resets
whenever a fresh session starts, which would make it decorative. The caller
passes a path that persists across sessions (the Hub-mirrored results tree,
pulled before a test run). This module enforces the count; it cannot enforce
that the caller passed the real log.

This module duplicates the small fsync-per-append pattern of
``lrfr.train.runlog`` rather than importing it: ``lrfr.eval`` must not import
``lrfr.train``.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

__all__ = ["DEFAULT_TEST_BUDGET", "BudgetExhausted", "TestBudget"]

#: Declared number of official test-protocol runs for the whole project: one
#: zero-training baseline, one adapted model, one final. Changing it is a
#: reviewed commit, and the writeup states the value it shipped with.
DEFAULT_TEST_BUDGET = 3


class BudgetExhausted(RuntimeError):
    """The declared number of test-protocol runs has already been spent."""


class TestBudget:
    """Counts and logs runs against charged protocols.

    Args:
        path: The persistent JSONL log.
        declared: Maximum number of reservations across all charged protocols.
        charged_protocols: Protocol names that count against the budget.
    """

    __test__ = False  # not a pytest test class, despite the name

    def __init__(
        self,
        path: Path | str,
        *,
        declared: int = DEFAULT_TEST_BUDGET,
        charged_protocols: Iterable[str] = ("tinyface_test",),
    ) -> None:
        self.path = Path(path)
        self.declared = int(declared)
        self.charged = frozenset(charged_protocols)

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for lineno, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                # A torn line is NOT skipped. Skipping it could hide a charged
                # reservation and give back a run that was already spent.
                raise ValueError(f"{self.path}:{lineno} is not valid JSON") from exc
        return out

    def spent(self) -> int:
        return sum(1 for r in self.records() if r.get("event") == "reserve")

    def remaining(self) -> int:
        return self.declared - self.spent()

    def _append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def reserve(self, protocol_name: str, run_id: str, manifest: dict[str, Any]) -> int | None:
        """Charge a run before it scores. Returns its run number, or None if free.

        Raises:
            BudgetExhausted: No runs left on a charged protocol.
        """
        if protocol_name not in self.charged:
            return None
        spent = self.spent()
        if spent >= self.declared:
            raise BudgetExhausted(
                f"test budget exhausted: {spent}/{self.declared} runs already reserved in "
                f"{self.path}. Use the validation mini-protocol for selection."
            )
        number = spent + 1
        self._append(
            {
                "event": "reserve",
                "n": number,
                "declared": self.declared,
                "protocol": protocol_name,
                "run_id": run_id,
                "utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
                "manifest": manifest,
            }
        )
        return number

    def complete(self, number: int, run_id: str, metrics: dict[str, Any]) -> None:
        self._append(
            {
                "event": "complete",
                "n": number,
                "run_id": run_id,
                "utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
                "metrics": metrics,
            }
        )
