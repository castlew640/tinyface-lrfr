# Phase 1: Reproducibility Rig - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-07-30
**Phase:** 1-Reproducibility Rig
**Areas discussed:** Persistent storage backend, Checkpoint scope

**Areas offered but not selected:** Repo layout & identity, Config & experiment tracking

---

## Persistent Storage Backend

### Q1 — Where should checkpoints and cached artifacts actually live?

| Option | Description | Selected |
|--------|-------------|----------|
| HF Hub, local-first | Atomic local write then mirror to a private HuggingFace repo. Behaves identically on Colab and Kaggle, reducing host detection to a path lookup. Needs an API token. | ✓ |
| Google Drive mount | Colab-native and familiar, no extra account. FUSE unstable mid-write (truncation), quota issues, slow with many small files. | |
| Kaggle Datasets | Versioned and fast on Kaggle, survives session death cleanly. Clunky mid-run (each save is a version), awkward from Colab. | |
| Local + defer sync | Clean adapter interface, local-only default, defer the remote choice. Lowest setup friction, adds a decision later. | |

**User's choice:** HF Hub, local-first
**Notes:** Host-independence was the deciding factor — it collapses INFRA-03 from two code paths to one. Drive's mid-write truncation failure mode was the specific disqualifier.

### Q2 — What's allowed to leave your machine and mirror to HF Hub?

| Option | Description | Selected |
|--------|-------------|----------|
| Checkpoints + embeddings + results | Imagery never leaves. Embeddings are derived vectors that can't reconstruct a face; mirroring them makes Phase 5 analysis re-runnable on CPU. ~166 MB. | ✓ |
| Checkpoints + results only | Most conservative license reading. Costs a re-extraction (minutes of GPU) in any fresh session. | |
| Everything including cached images | Fastest resume, but puts licensed imagery on a third-party host. | |

**User's choice:** Checkpoints + embeddings + results
**Notes:** Raised proactively because TinyFace carries a research-only no-redistribution condition and HF Hub is a third-party host. The chosen middle position is a considered stance and needs stating in the Phase 6 ethics note.

### Q3 — What should happen when the HF Hub mirror fails mid-run?

| Option | Description | Selected |
|--------|-------------|----------|
| Degrade to local + loud warning | Run continues on the local atomic write, prints an unmissable warning, records mirror status in the manifest, retries next checkpoint. | ✓ |
| Fail fast — abort the run | Stop rather than continue under a false durability assumption. Costs the session's GPU time to a transient hiccup. | |
| Best-effort, log quietly | Mirror when possible, don't interrupt. The failure mode research warns about — you learn the mirror was dead when you need it. | |

**User's choice:** Degrade to local + loud warning
**Notes:** Free-tier GPU time is the resource that can't be bought back, so aborting on a transient blip is the worse trade. The loudness and manifest record are what prevent the quiet-failure trap.

### Q4 — How many checkpoints should be retained?

| Option | Description | Selected |
|--------|-------------|----------|
| Last + previous + best | Three slots. `previous` is what makes the atomic-write guarantee real; `best` selected on the val mini-protocol, never test. | ✓ |
| Last + previous only | Two slots, simplest. Sufficient for v1 (no training, no model selection) but v2's LoRA arm would need `best` back. | |
| Keep every epoch | Full history for post-hoc analysis. Costs storage and upload bandwidth, needs a cleanup story. | |

**User's choice:** Last + previous + best

---

## Checkpoint Scope

### Q1 — How much of the checkpoint schema should Phase 1 actually build?

| Option | Description | Selected |
|--------|-------------|----------|
| Full 13 slots now | Build complete against the toy model. The critical slots fail *silently* when missing, so deferring means debugging a nonsense loss curve in v2 rather than reading an error. | ✓ |
| Extensible core, stubs for the rest | Build what a toy model exercises; declare training-specific slots but leave unpopulated and asserted-absent. Honest about what's tested. | |
| Minimal now, extend at v2 | Only what v1 exercises. Smallest Phase 1, but defers the silent-failure slots to when they're hardest to notice. | |

**User's choice:** Full 13 slots now
**Notes:** Presented alongside the roadmapper's explicit flag that this schema has no v1 consumer. The user chose to build it complete with that cost visible — so this is a settled decision, not an unexamined default.

### Q2 — What should the toy model in the kill-and-resume test be?

| Option | Description | Selected |
|--------|-------------|----------|
| Structurally representative stub | Tiny random-weight backbone + real margin head + AMP + scheduler on synthetic tensors. Exercises the two silent-failure slots. Needs no data. | ✓ |
| Real small backbone (IR18) | Closer to eventual training, realistic BatchNorm and AMP. Heavier, pulls in a model dependency early. | |
| Minimal MLP on synthetic data | Fastest to write, but exercises none of the slots that fail silently — a pass would give false confidence. | |

**User's choice:** Structurally representative stub
**Notes:** The point of the test is the silent slots; a toy that skips the margin head and AMP would pass while proving nothing.

### Q3 — How strict should the resume check be?

| Option | Description | Selected |
|--------|-------------|----------|
| Bit-identical on CPU, tolerance on GPU | Exact equality where determinism is achievable, tight tolerance where cuDNN nondeterminism makes it unattainable. | ✓ |
| Tight numerical tolerance everywhere | One code path, simpler. But a tolerance can mask a genuinely wrong resume (e.g. re-initialized margin head). | |
| Bit-identical everywhere | Strongest claim, forces full cuDNN determinism. Slower, and some ops have no deterministic implementation. | |

**User's choice:** Bit-identical on CPU, tolerance on GPU
**Notes:** Resolves ROADMAP criterion 3's phrase "the same loss trajectory" into an assertable number, which it did not previously have.

### Q4 — When should checkpoints be written?

| Option | Description | Selected |
|--------|-------------|----------|
| Epoch boundary | Sufficient because an epoch is ~1 minute at this dataset size. Sidesteps PyTorch samplers having no native `state_dict`. | ✓ |
| Epoch boundary + time-based floor | Hedges against a future phase with longer epochs. Complexity now for insurance possibly not needed. | |
| Mid-epoch (step interval) | Finest recovery, but needs sampler-state restoration; research calls it unwarranted at this scale. | |

**User's choice:** Epoch boundary

---

## Claude's Discretion

Offered for discussion and explicitly declined — following research defaults in `ARCHITECTURE.md` and `STACK.md`:

- Package name and internal directory structure
- Notebook-to-module import mechanism (research is prescriptive: `sys.path` + `%autoreload`, not `pip install -e`)
- Config expression format (dataclass + YAML + OmegaConf recommended; Hydra called overkill)
- Dependency pinning mechanics around the preinstalled torch build
- Notebook output hygiene mechanism (`nbstripout`)
- Experiment tracking — defaulting to CSV/JSONL only, since W&B needs credentials not confirmed

## Deferred Ideas

- **Weights & Biases integration** — recommended by research but needs unconfirmed credentials. Opt-in; revisit if a v2 training arm activates.
- **Repository publication and LICENSE** — raised but not settled. Affects `.gitignore` strictness and secrets handling. Do not publish without asking.
- **Jupytext `py:percent` pairing** — a reviewable-diff option; `nbstripout` alone may suffice for INFRA-05.
- **Repo layout and config format** — offered and declined; revisit only if planning surfaces a concrete conflict.
