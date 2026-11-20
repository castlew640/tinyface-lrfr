---
schema_version: 1
open_count: 0
waived_count: 1
fixed_count: 1
total_count: 2
last_updated: 2026-11-20
---

# Broken Windows Ledger

> Cross-phase defect register: known stubs and defects that must be fixed or explicitly waived (with a reason) before results are reported.
> Update rows and the front-matter counts by hand.

| id | phase | kind | file | line | description | status | reason | recorded_at | resolved_at |
|----|-------|------|------|------|-------------|--------|--------|-------------|-------------|
| 1 | 01 | stub | lrfr/storage.py |  | Mirror protocol has no implementation; seam is inert until plan 01-04 | fixed | lrfr/mirror.py HFHubStore plugs into the seam (plan 01-04) | 2026-08-10T19:28:22.764Z | 2026-11-20 |
| 2 | 01 | stub | lrfr/train/checkpoint.py |  | sampler slot accepts a dict but no sampler state-dict hook exists (deferred per D-10) | waived | Checkpoints are written at epoch boundaries only, and each epoch's data order is re-derived from epoch_seed(seed, epoch), so no sampler state needs persisting; the kill-and-resume test proves this exactly on cpu. Revisit only if mid-epoch checkpointing is ever added | 2026-08-10T19:28:22.951Z | 2026-11-20 |

````json
[
  {
    "id": 1,
    "kind": "stub",
    "phase": "01",
    "file": "lrfr/storage.py",
    "line": null,
    "description": "Mirror protocol has no implementation; seam is inert until plan 01-04",
    "status": "open",
    "reason": "",
    "recorded_at": "2026-08-10T19:28:22.764Z",
    "resolved_at": null
  },
  {
    "id": 2,
    "kind": "stub",
    "phase": "01",
    "file": "lrfr/train/checkpoint.py",
    "line": null,
    "description": "sampler slot accepts a dict but no sampler state-dict hook exists (deferred per D-10)",
    "status": "open",
    "reason": "",
    "recorded_at": "2026-08-10T19:28:22.951Z",
    "resolved_at": null
  }
]
````
