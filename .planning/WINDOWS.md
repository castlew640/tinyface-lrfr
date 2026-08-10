---
schema_version: 1
open_count: 2
waived_count: 0
fixed_count: 0
total_count: 2
last_updated: 2026-08-10T19:28:22.951Z
---

# Broken Windows Ledger

> Cross-phase defect register. With `workflow.windows_enforce` enabled, `/gsd-ship` blocks while `open_count > 0`.
> Waive with `gsd-tools windows waive <id> "<reason>"` (reason required).
> Mark fixed with `gsd-tools windows fixed <id>`.

| id | phase | kind | file | line | description | status | reason | recorded_at | resolved_at |
|----|-------|------|------|------|-------------|--------|--------|-------------|-------------|
| 1 | 01 | stub | lrfr/storage.py |  | Mirror protocol has no implementation; seam is inert until plan 01-04 | open |  | 2026-08-10T19:28:22.764Z |  |
| 2 | 01 | stub | lrfr/train/checkpoint.py |  | sampler slot accepts a dict but no sampler state-dict hook exists (deferred per D-10) | open |  | 2026-08-10T19:28:22.951Z |  |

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
