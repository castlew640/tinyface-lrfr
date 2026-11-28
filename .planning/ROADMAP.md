# Roadmap: Low-Resolution Face Recognition (TinyFace)

## Overview

This project is a benchmark reproduction study, not a model-building exercise. The journey runs from an empty repository to a defensible, honestly-reported Rank-1/5/10/20 result on the official TinyFace 1:N identification protocol, explained in an annotated notebook.

The spine of the plan — converged on independently by all four research streams — is **evaluation before model work, with a published-number calibration gate between them**. The project's one fatal failure mode is a subtly wrong protocol that produces a plausible but fictional number, and it fails *upward*: broken gallery construction silently shrinks the probe denominator and raises reported accuracy with no error and no warning. So the harness is built and frozen first (Phase 3), then validated as a known-answer test against public weights with a published figure (Phase 4). That single check validates alignment, embedding extraction, gallery construction, and metric computation simultaneously — at the cheapest possible moment, before a single training hour is spent.

Phase 1 establishes the reproducibility rig, including checkpoint/resume, which is designed in from the start because free-tier session preemption is the normal case rather than an edge case. Phase 2 acquires and prepares the data. Phase 3 is deliberately decoupled from Phase 2 — the harness is fully testable against a synthetic protocol of the same shape, so a data-acquisition delay costs nothing and the two can run in parallel. Phase 5 produces the analyses the published literature omits (CMC curve, resolution stratification, distractor ablation), all near-free once the embedding bank is cached. Phase 6 turns the result into the annotated notebook that is the project's demo artifact.

Adaptation experiments (LoRA, full-fine-tune control) and the super-resolution ablation are v2 scope and deliberately absent from this roadmap. If the timeline holds, they are the natural next milestone; if it slips, the project still ships a complete, credible result without them.

## Phases

**Phase Numbering:**

- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Reproducibility Rig** - Pinned, seeded, host-aware project skeleton that survives preemption
- [ ] **Phase 2: Data Acquisition & Preparation** - TinyFace imagery and official protocol files, verified and turned into an auditable manifest and cache
- [ ] **Phase 3: Frozen Evaluation Harness** - Protocol, scorer, and metrics that fail loudly rather than silently inflating accuracy
- [ ] **Phase 4: Calibration Gate & Zero-Training Baseline** - Known-answer test: published weights through the harness must land on the published figure
- [ ] **Phase 5: Zero-Training Analysis** - The analyses published work omits, computed from the cached embedding bank
- [ ] **Phase 6: Annotated Notebook & Writeup** - The result made legible, honestly scoped, and reproducible from a clean clone

## Phase Details

### Phase 1: Reproducibility Rig

**Goal**: The project runs identically across sessions and hosts, and survives a mid-run kill without losing work
**Mode:** mvp
**Depends on**: Nothing (first phase)
**Requirements**: INFRA-01, INFRA-02, INFRA-03, INFRA-04, INFRA-05, INFRA-06, INFRA-07, INFRA-08
**Success Criteria** (what must be TRUE):

  1. A fresh Colab/Kaggle session bootstraps from the pinned lockfile against the preinstalled torch build, prints the detected host and the resolved persistent-storage paths, and the install log shows no torch reinstall.
  2. Two runs of the same entry point at the same seed produce identical results, and each run records the seed it used across all four RNG streams.
  3. A toy training run killed mid-flight resumes from its checkpoint and follows the same loss trajectory as an uninterrupted run with the same seed.
  4. A checkpoint write interrupted before completion leaves the previous checkpoint intact and loadable — no truncated file can destroy a run.
  5. A notebook staged with populated cell outputs commits with outputs stripped, and every pipeline step in it is a call into the importable package rather than inline logic.

**Plans**: 4/4 plans executed

Plans:
**Wave 1**

- [x] 01-01-PLAN.md — Tracer: walking-skeleton spine (package, host detection, four-stream seeding, config, atomic local storage, full 13-slot checkpoint)

**Wave 2** *(blocked on Wave 1 completion)*

- [x] 01-02-PLAN.md — Kill-and-resume proof against a structurally representative stub, plus torn-write atomicity
- [x] 01-03-PLAN.md — Pinned notebook manifest, imagery containment, output-stripping hook, and the thin-client bootstrap notebook
- [x] 01-04-PLAN.md — Private HuggingFace Hub mirror behind the one-way artifact-kind egress allowlist

### Phase 2: Data Acquisition & Preparation

**Goal**: TinyFace imagery and its official protocol files are on persistent storage, verified, and turned into an auditable manifest and cache that preserve protocol composition exactly
**Mode:** mvp
**Depends on**: Phase 1
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05, DATA-06, DATA-07
**Notes**: `phases/02-data-acquisition/02-NOTES.md`
**Success Criteria** (what must be TRUE):

  1. The TinyFace archive is on persistent storage with a recorded SHA256 that re-verifies from a second, later session.
  2. The official protocol `.mat` files load, and the probe / gallery-match / distractor counts printed are read out of the files themselves — these printed counts, not literature figures, become the assertion values used downstream.
  3. A manifest table covers every extracted image with path, split, identity label, and protocol role, and basename key uniqueness is asserted against the total image count.
  4. Images decode once into a cached array at native resolution, so changing the interpolation method requires no re-decode and interpolation remains an experimental variable.
  5. Alignment produces exactly one output per input with zero dropped images, the per-image failure rate is logged and reported, and a visual grid of sample aligned crops has been inspected and recorded.

**Plans**: TBD

### Phase 3: Frozen Evaluation Harness

**Goal**: A frozen, training-independent evaluation harness that aborts loudly on protocol violations rather than reporting a silently inflated number
**Mode:** mvp
**Depends on**: Phase 1 (deliberately NOT Phase 2 — testable against a synthetic protocol of identical shape, so it can run in parallel with data acquisition)
**Requirements**: EVAL-01, EVAL-02, EVAL-03, EVAL-04, EVAL-05, EVAL-06, EVAL-07, EVAL-08, EVAL-09, EVAL-10, INFRA-09
**Notes**: `phases/03-frozen-evaluation-harness/03-NOTES.md` (metric sentence, reference-code findings, open items)
**Success Criteria** (what must be TRUE):

  1. The operative metric definition — closed-set CMC versus open-set DIR@FAR, and how distractors are handled — is resolved against the official evaluation code shipped with the dataset and written down in one unambiguous sentence.
  2. The harness runs end to end against a synthetic protocol of the same shape with no real data present, and deliberately corrupting gallery composition, probe/mate counts, or train/test identity disjointness makes it abort instead of returning a number.
  3. Rank-1, Rank-5, Rank-10, and Rank-20 computed by the harness match hand-computed values on small fixture cases, and the scorer completes over full-protocol-shaped inputs within free-tier memory.
  4. Scoring a checkpoint requires no import from the training module — enforced by a test — and the full score matrix plus per-probe top-K persist so downstream analysis never re-runs extraction.
  5. A committed validation mini-protocol carved from training identities exists, and every test-protocol run appends to a budget-counted log alongside a manifest recording config, git SHA, seed, and the evaluation flags that silently affect results.

**Plans**: TBD

### Phase 4: Calibration Gate & Zero-Training Baseline

**Goal**: A published checkpoint scored through the harness reproduces the published figure within a stated tolerance, converting harness correctness from an assumption into a measurement
**Mode:** mvp
**Depends on**: Phase 2, Phase 3
**Requirements**: BASE-01, BASE-02, BASE-03, BASE-04
**Success Criteria** (what must be TRUE):

  1. A published pretrained checkpoint loads and is evaluated end to end on the real protocol with zero training.
  2. The reproduced Rank-1 lands within a tolerance stated before the run against the published figure; a shortfall halts downstream work and is investigated as a preprocessing defect rather than accepted as a model result.
  3. The embedding bank is cached such that every rank metric recomputes on CPU in seconds with no re-extraction and no GPU.
  4. A results table exists with its first row populated, carrying regime and pretraining-corpus columns, with the asserted gallery shape printed alongside the figure.

**Plans**: TBD

### Phase 5: Zero-Training Analysis

**Goal**: The analyses the published literature omits, computed from the cached embedding bank with no further training and no further extraction
**Mode:** mvp
**Depends on**: Phase 4
**Requirements**: ANLY-01, ANLY-02, ANLY-03, ANLY-04
**Success Criteria** (what must be TRUE):

  1. A CMC curve is plotted across ranks 1 through 100.
  2. Rank-1 accuracy is reported stratified by native probe pixel area, binned into resolution bands.
  3. A distractor-count ablation reports Rank-1 across increasing gallery sizes and states, in points, how much a distractor-free evaluation would have inflated the headline number.
  4. A leaderboard table of published results carries per-row citations, with any figure that could not be verified at a primary source explicitly flagged as such.

**Plans**: TBD

### Phase 6: Annotated Notebook & Writeup

**Goal**: The result is legible, honestly scoped, and reproducible by a reader from a clean clone
**Mode:** mvp
**Depends on**: Phase 5
**Requirements**: DOC-01, DOC-02, DOC-03, DOC-04, DOC-05, DOC-06
**Success Criteria** (what must be TRUE):

  1. Every reported number carries a regime column (zero-shot vs fine-tuned) and a distractor column (with vs without).
  2. The notebook restarts-and-runs-all successfully in a fresh session from a clean clone.
  3. The notebook explains the reasoning behind each design decision, not merely the steps taken, and publishes the test-run log.
  4. A gap analysis compares the achieved result against the verified leaderboard using matching protocol variants and explains the remaining gap.
  5. A protocol-pitfalls section documents each comparability failure mode and how it was prevented, and a data-and-ethics note states the research-only license, confirms no redistribution of images or derived weights, and scopes the accuracy claim honestly with respect to possible pretraining identity overlap.

**Plans**: TBD

## Notes

**Parallelization opportunity.** Phase 3 depends only on Phase 1, not Phase 2. The evaluation harness is buildable and fully testable against a synthetic protocol of the same shape (~3.7K probes, ~158K gallery, 2,569 test identities, `-100` distractor label), so Phases 2 and 3 can proceed concurrently. This converts the one genuinely external risk — dataset link rot or Drive download quota — into work that costs nothing on the critical path.

**Phase 4 is a gate, not a target.** Its criterion is calibration — reproducing a published figure within a stated tolerance — not achieving a performance number. If the reproduced figure falls short, the correct response is to debug preprocessing, not to accept the result. No phase in this roadmap is named or motivated by a target accuracy.

**Research flags** (from `research/SUMMARY.md`):

- **Phase 3 — highest priority.** The exact protocol variant (closed-set CMC vs open-set DIR@FAR, distractor handling, flip-fusion convention, exact probe/match counts) must be pinned against the official evaluation code and `.mat` files shipped in the download, not inferred from papers. Researchers explicitly disagreed on this point.
- **Phase 2 — light flag,** contingent on the alignment path. If the pre-aligned release arrives, alignment risk collapses; otherwise research the self-alignment integration path.
- Phases 1, 4, 5, and 6 follow standard patterns — no extra research needed.

**Deferred to v2** (tracked in REQUIREMENTS.md, not in this roadmap): LoRA adaptation arm and full-fine-tune control (ADAPT-01..03), extended analysis (XANLY-01..04), and the super-resolution ablation (SR-01..03).

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5 → 6 (Phases 2 and 3 may run concurrently)

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Reproducibility Rig | 4/4 | Complete | 2026-11-20 |
| 2. Data Acquisition & Preparation | built | Code + Colab notebook ready; awaiting first real-data run; alignment deferred | - |
| 3. Frozen Evaluation Harness | built | Harness done on synthetic data; 3 items close with real data | - |
| 4. Calibration Gate & Zero-Training Baseline | 0/TBD | Not started | - |
| 5. Zero-Training Analysis | 0/TBD | Not started | - |
| 6. Annotated Notebook & Writeup | 0/TBD | Not started | - |
