#!/usr/bin/env python
"""Run the frozen evaluation harness end to end with no real data.

Builds a synthetic protocol with TinyFace's exact shape (3,728 probes; 4,443
gallery mates + 153,428 distractors; 2,569 identities), scores it through
``lrfr.eval.runner.evaluate``, and then shows that corrupting the gallery aborts
instead of returning a number. Thin shim: all logic lives in ``lrfr.eval``.

    python scripts/05_eval_synthetic_demo.py --dim 512 --runs-root /tmp/demo
"""

from __future__ import annotations

import argparse
import dataclasses
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lrfr.eval.budget import TestBudget  # noqa: E402
from lrfr.eval.protocol import TINYFACE_EXPECTED, ProtocolError, build_protocol  # noqa: E402
from lrfr.eval.runner import evaluate  # noqa: E402
from lrfr.eval.synthetic import make_synthetic  # noqa: E402
from lrfr.storage import LocalStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-root", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    syn = make_synthetic(TINYFACE_EXPECTED, dim=args.dim, noise=args.noise, seed=args.seed)
    proto = build_protocol(
        syn.bank_keys, syn.lists, expected=syn.counts, name="synthetic_tinyface",
        train_identities=syn.train_identities,
    )
    print(proto.summary())
    t1 = time.perf_counter()

    store = LocalStore(args.runs_root)
    budget = TestBudget(args.runs_root / "test_budget.jsonl", charged_protocols=())
    evaluate(syn.embeddings, proto, run_id="synthetic_demo", store=store, budget=budget,
             model=f"synthetic(dim={args.dim}, noise={args.noise})")
    t2 = time.perf_counter()

    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"build {t1 - t0:.1f}s  score {t2 - t1:.1f}s  peak RSS {peak_gb:.2f} GB")

    for label, lists in (
        ("distractor-free gallery", dataclasses.replace(syn.lists, distractor=())),
        ("one gallery mate dropped", dataclasses.replace(syn.lists, match=syn.lists.match[1:])),
    ):
        try:
            build_protocol(syn.bank_keys, lists, expected=syn.counts)
        except ProtocolError as exc:
            print(f"corruption [{label}] -> aborted: {exc}")
        else:  # pragma: no cover - this would be a harness defect
            print(f"corruption [{label}] -> NOT CAUGHT")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
