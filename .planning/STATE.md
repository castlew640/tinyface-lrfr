---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
current_phase: 01
current_phase_name: reproducibility-rig
status: executing
stopped_at: Completed 01-01-PLAN.md
last_updated: "2026-08-10T19:28:22.388Z"
last_activity: 2026-08-10
last_activity_desc: Phase 01 execution started
progress:
  total_phases: 1
  completed_phases: 0
  total_plans: 4
  completed_plans: 1
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-07-30)

**Core value:** A reproducible, honestly-measured identification accuracy on a published low-resolution face recognition protocol, with a clear explanation of *why* the chosen approach works.
**Current focus:** Phase 01 — reproducibility-rig

## Current Position

Phase: 01 (reproducibility-rig) — EXECUTING
Plan: 2 of 4
Status: Ready to execute
Last activity: 2026-08-10 — Phase 01 execution started

Progress: [███░░░░░░░] 25%

## Performance Metrics

**Velocity:**

- Total plans completed: 0
- Average duration: —
- Total execution time: 0.0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**

- Last 5 plans: —
- Trend: —

*Updated after each plan completion*
**Per-Plan Metrics:**

| Plan | Duration | Tasks | Files |
|------|----------|-------|-------|
| Phase 01 P01 | 25m | 4 tasks | 17 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- [Roadmap]: Evaluation harness is built and externally validated **before** any model work; Phase 4 is a known-answer calibration gate against a published figure. All four research streams converged on this independently.
- [Roadmap]: Phase 3 depends only on Phase 1, not Phase 2 — the harness is testable against a synthetic protocol of identical shape, so data-acquisition delay costs nothing on the critical path.
- [Roadmap]: Checkpoint/resume lives in Phase 1, not in a training phase — free-tier preemption is the normal case, and retrofitting resume is the named failure mode.
- [Roadmap]: LoRA adaptation and the SR ablation are v2 scope and excluded from this roadmap. Full fine-tuning is published to *reduce* accuracy; SR front-ends are confirmed to hurt from the benchmark's own founding paper.
- [Research]: Data-access assumption corrected — TinyFace is a public ~141 MB Drive download requiring no data-use agreement. SCFace removed as fallback; QMUL-SurvFace is the sole fallback.
- [Phase ?]: D-03 egress gate: as-decided — MIRRORABLE_KINDS = checkpoint, embeddings, results, manifest; imagery local-only. Phase 6 ethics note must state embeddings are mirrored.
- [Phase ?]: lrfr/storage.py sits at package root, not lrfr/train/, so eval/ can use the adapter without crossing the forbidden eval->train boundary.
- [Phase ?]: Local dev venv is Python 3.14 with torch 2.13 (cp314 wheel exists); this deliberately differs from EXPECTED_VERSIONS (torch 2.10) because version enforcement is host-scoped.

### Pending Todos

[From .planning/todos/pending/ — ideas captured during sessions]

None yet.

### Blockers/Concerns

[Issues that affect future work]

- **Metric definition unresolved (highest-severity open item).** Closed-set CMC vs open-set DIR@FAR, and distractor handling, must be pinned against the official evaluation code and `.mat` files shipped in the download — not inferred from papers. Researchers explicitly disagreed. Resolve in Phase 3; until then carry both a regime column and a with/without-distractors column on every number.
- **Exact probe / gallery-match / distractor counts conflict across sources.** Read authoritative values out of the `.mat` files in Phase 2 and update the Phase 3 assertions to match.
- **Pre-aligned TinyFace release availability unknown** (Google Form, unknown turnaround). Submit day one; design Phase 2 to work either way.
- **Silent upward-biased evaluation failure is the dominant project risk.** Broken gallery construction removes probes from the denominator and *raises* reported accuracy with no error. An off-the-shelf backbone scoring unusually high is a missing distractor set, not a good result.

## Deferred Items

Items acknowledged and carried forward from previous milestone close:

| Category | Item | Status | Deferred At |
|----------|------|--------|-------------|
| *(none)* | | | |

## Session Continuity

Last session: 2026-08-10T19:28:05.198Z
Stopped at: Completed 01-01-PLAN.md
Resume file: None
