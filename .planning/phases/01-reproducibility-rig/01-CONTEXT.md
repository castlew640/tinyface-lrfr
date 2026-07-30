# Phase 1: Reproducibility Rig - Context

**Gathered:** 2026-07-30
**Status:** Ready for planning

<domain>
## Phase Boundary

This phase delivers the project skeleton: a pinned environment that builds on the preinstalled Colab/Kaggle torch stack, seeded runs that reproduce identically, host-aware persistent-storage resolution, a checkpoint/resume mechanism that survives free-tier preemption, and the module-versus-notebook split that keeps logic importable rather than trapped in cells.

No data is acquired, no model is loaded, no evaluation is computed. Those are Phases 2, 4, and 3 respectively. The only model in this phase is a stub used to prove the checkpoint machinery works.

Covers INFRA-01 through INFRA-08. INFRA-09 (per-run manifest) belongs to Phase 3, because the flags it must record — flip-test, fusion method — do not exist until the evaluation harness does.

</domain>

<decisions>
## Implementation Decisions

### Persistent Storage

- **D-01:** Artifacts are written locally with an atomic sequence (temp file → flush → fsync → `os.replace`), then mirrored to a **private HuggingFace Hub repository**. Local-first is what makes the atomic guarantee real; the Hub is the durability layer. — **Reversibility:** costly — the storage adapter interface is local, but the choice determines how INFRA-03 host detection is written and what credentials the bootstrap cell expects. Swapping backends later means revisiting every call site that resolves a persistent path, plus the notebook bootstrap.
- **D-02:** HF Hub was chosen over Google Drive and Kaggle Datasets specifically because it behaves identically on Colab and Kaggle. This reduces INFRA-03 to a thin path lookup instead of two divergent code paths. Google Drive was rejected on the FUSE mid-write truncation failure mode and anonymous-quota fragility; Kaggle Datasets was judged a reasonable data *source* but a poor checkpoint *sink* because each save is a dataset version.
- **D-03:** **Face imagery never leaves the machine.** Checkpoints, embeddings, and results mirror to the Hub; raw and cached image arrays do not. Embeddings are derived feature vectors that cannot meaningfully reconstruct a face, and mirroring them is what allows Phase 5 analysis to re-run on CPU in a fresh session with zero GPU. This is a deliberate reading of the TinyFace research-only no-redistribution condition and must be stated in the Phase 6 ethics note. — **Reversibility:** one-way — once licensed imagery has been uploaded to a third-party host it cannot be un-published in any meaningful sense, and the project's license-compliance claim in DOC-06 would no longer be truthfully assertable. Treat the imagery-stays-local boundary as a hard constraint, not a default.
- **D-04:** When the Hub mirror fails (transient network, rate limit, expired token), the run **degrades to local-only, prints an unmissable warning, records mirror status in the run manifest, and retries at the next checkpoint.** It must never abort the run over a transient blip — free-tier GPU time is the one resource that cannot be bought back — and it must never fail quietly, because silently believing you are backed up is the actual danger.
- **D-05:** Three retention slots: **last, previous, and best.** The `previous` slot is not redundancy for its own sake — it is what makes the atomic-write guarantee meaningful, since an interrupted write leaves a loadable prior state. `best` is selected on the validation mini-protocol built in Phase 3, **never** on the test protocol.

### Checkpoint Scope

- **D-06:** Build the **full 13-slot checkpoint schema in Phase 1**, despite v1 having no training phase and the real consumer (the v2 LoRA arm) not existing yet. The slots that matter most fail *silently* when omitted: the margin head owns the learned class-centre matrix, so dropping it re-initializes learned parameters and yields a nonsense loss on resume; the AMP `GradScaler` restarts its loss scale at 65536, producing a burst of skipped steps after every resume. Discovering these during v2 training means debugging a mysterious loss curve rather than reading an error message. — **Reversibility:** costly — extending the schema later is mechanically easy, but any checkpoint written under the older schema becomes unloadable or silently incomplete, so retrofitting means invalidating prior runs.
- **D-07:** The full slot inventory is: backbone weights, margin head, optimizer, scheduler, AMP `GradScaler`, epoch / step / samples-seen counters, four RNG states (Python, NumPy, torch-CPU, torch-CUDA), sampler state, best-metric bookkeeping, and `config_hash` plus `git_sha` guards against silently resuming into a different configuration.
- **D-08:** The kill-and-resume test uses a **structurally representative stub**: a tiny random-weight backbone plus a *real* margin head, AMP, and a scheduler, running on synthetic tensors. This is deliberate — a plain MLP without a margin head or AMP would pass the test while proving nothing about the two slots that fail silently. The stub needs no data, so the test runs entirely within Phase 1.
- **D-09:** ROADMAP criterion 3's phrase "the same loss trajectory" resolves to: **bit-identical equality asserted on CPU, tight numerical tolerance asserted on GPU.** cuDNN kernel nondeterminism makes bit-identity unattainable on GPU without forcing deterministic kernels that are slower and unavailable for some ops. Testing the strict claim where it genuinely holds is more useful than asserting a loose claim everywhere, and a tolerance alone could mask a genuinely wrong resume such as a re-initialized margin head early in training.
- **D-10:** Checkpoints are written at **epoch boundaries only.** This is sufficient rather than a compromise: the training split is roughly 7,800 images and an epoch is about a minute on a T4, so worst-case loss from preemption is one epoch. It also sidesteps a real gap — PyTorch samplers have no native `state_dict`, so correct mid-epoch resume would require custom data-order restoration that the dataset size does not justify.

### Claude's Discretion

The user explicitly declined to discuss these; follow the research defaults in `.planning/research/ARCHITECTURE.md` and `.planning/research/STACK.md` unless a concrete conflict emerges during planning:

- Package name and internal directory structure (research suggests an importable package with thin notebook clients)
- Notebook-to-module import mechanism — research is prescriptive here: `sys.path.insert()` plus `%autoreload 2`, **not** `pip install -e .`, which commonly requires a runtime restart on Colab before the package imports and breaks a demo notebook's narrative flow
- Config expression (research recommends dataclass + YAML + OmegaConf; full Hydra is called overkill and its working-directory rewriting fights notebooks)
- Experiment tracking — research recommends Weights & Biases alongside a plain CSV/JSONL, with the CSV as the reproducibility artifact. W&B requires an account and API key that the user has not confirmed; **default to CSV/JSONL only and treat W&B as opt-in** rather than assuming credentials exist.
- Dependency pinning mechanics around the preinstalled torch build
- Notebook output hygiene mechanism (research names `nbstripout`; Jupytext `py:percent` pairing is mentioned as a reviewable-diff option)
- Whether the repository is public — not settled. Do not add a LICENSE or publish anything without asking.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Phase scope and requirements
- `.planning/ROADMAP.md` §"Phase 1: Reproducibility Rig" — goal, dependencies, and the five success criteria this phase is judged against
- `.planning/REQUIREMENTS.md` §"Infrastructure & Reproducibility" — INFRA-01 through INFRA-08 (INFRA-09 is Phase 3, not this phase)
- `.planning/PROJECT.md` — core value, constraints, and the Key Decisions table

### Architecture and implementation specifics
- `.planning/research/ARCHITECTURE.md` — **primary reference for this phase.** Contains the 13-slot checkpoint inventory, the atomic-write sequence, the module-versus-notebook duality argument, the `sys.path` vs `pip install -e` finding, and the memory arithmetic. Research flags Phase 1 as needing no further research because this file already specifies it.
- `.planning/research/STACK.md` — preinstalled Colab/Kaggle environment versions, the never-reinstall-torch constraint, and libraries to explicitly avoid
- `.planning/research/PITFALLS.md` — reproducibility landmines (unseeded runs, nondeterministic cuDNN, unpinned dependencies) and free-tier compute pitfalls (silent checkpoint loss, incomplete checkpoint state, mount instability)
- `.planning/research/SUMMARY.md` §"Implications for Roadmap" → Phase 1 — the consolidated phase brief

### Cross-phase constraints originating here
- `.planning/STATE.md` §"Blockers/Concerns" — carries the unresolved metric-definition question and the dominant silent-evaluation-failure risk. Not Phase 1 work, but the storage and manifest decisions made here feed the Phase 3 harness.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets

None. The repository contains only `.planning/` and `.claude/` — there is no source code, no codebase map, and no prior phase output. This is a true greenfield phase.

### Established Patterns

None from code. The binding patterns come from research rather than existing source:
- Modules are the single source of truth; notebooks import them and contain no logic
- `eval/` must never import `train/` — enforced by a test in Phase 3, but the package layout created here must make that boundary natural rather than awkward
- Storage access goes through an adapter so host differences never leak into calling code

### Integration Points

Everything built here is consumed downstream:
- The storage adapter is used by Phase 2 (dataset staging and cache) and Phase 4 (embedding bank)
- The seeding and config plumbing feed Phase 3's per-run manifest (INFRA-09)
- The checkpoint schema has no v1 consumer at all — its consumer is the deferred v2 LoRA arm. This is deliberate and decided (D-06); do not scope it down on the grounds that nothing currently uses it.

</code_context>

<specifics>
## Specific Ideas

- The user was shown and explicitly accepted the roadmapper's flag that the 13-slot schema has no v1 consumer, and chose to build it complete anyway. This decision was made with full knowledge of the cost — treat any later proposal to trim it as contradicting a settled decision.
- The licensing boundary in D-03 came from the user choosing the middle of three options after the tradeoff was laid out. It is a considered position, not a default.

</specifics>

<deferred>
## Deferred Ideas

- **Weights & Biases integration** — research recommends it alongside CSV logging, but it requires credentials the user has not confirmed. Opt-in, not assumed. Revisit if a training arm is activated in v2.
- **Repository publication and LICENSE** — the project is intended as a portfolio artifact, but whether the repo goes public was raised and not settled. Affects `.gitignore` strictness and secrets handling. Ask before publishing anything.
- **Jupytext `py:percent` pairing** — mentioned in research as a way to get reviewable notebook diffs. Not decided; `nbstripout` alone may suffice for INFRA-05.
- **Repo layout and config format** — offered for discussion and declined. Following research defaults; revisit only if planning surfaces a concrete conflict.

</deferred>

---

*Phase: 1-Reproducibility Rig*
*Context gathered: 2026-07-30*
