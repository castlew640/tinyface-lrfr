# Low-Resolution Face Recognition (TinyFace)

## What This Is

A low-resolution facial recognition system built and evaluated against the TinyFace benchmark (QMUL) — native low-resolution face imagery scraped from real web and surveillance sources, averaging roughly 20×16 pixels, rather than artificially down-sampled high-resolution photos. The project produces a reproducible Rank-1/Rank-20 identification result on a published protocol, alongside an annotated notebook that explains the reasoning behind each design decision.

Built as a learning and portfolio project for a single developer working on free-tier cloud notebooks.

## Core Value

A reproducible, honestly-measured identification accuracy on a published low-resolution face recognition protocol, with a clear explanation of *why* the chosen approach works.

If the accuracy number is not reproducible or not honestly reported, the project has failed regardless of how high it is.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Obtain the TinyFace dataset and its official `.mat` evaluation protocol (QMUL-SurvFace as the sole fallback)
- [ ] Build a frozen evaluation harness with loud assertions on gallery composition, probe/mate counts, and basename uniqueness
- [ ] Validate the harness by reproducing a published zero-training result with published weights (the known-answer calibration gate)
- [ ] Report Rank-1/5/10/20 with an explicit regime column (zero-shot vs fine-tuned) and distractor column (with vs without)
- [ ] Produce the analyses published work omits: CMC curve, resolution-stratified accuracy, distractor-count ablation, backbone/pretraining-scale sweep
- [ ] Compare viable LR face recognition approaches as executable measurements rather than literature paraphrase
- [ ] Support checkpoint and resume within free-tier notebook session limits, verified by a kill-and-resume test
- [ ] Produce an annotated notebook walkthrough that explains the pipeline and results
- [ ] Document the gap between achieved results and published state-of-the-art, with analysis of why

### Out of Scope

- Hand-implementing backbones, margin losses, or training loops from scratch — the goal is understanding the mechanics, not reinventing them; established libraries do the heavy lifting
- Beating published state-of-the-art — rigor and reproducibility are prioritized over score chasing
- A deployed web service or hosted demo — the demo is an annotated notebook, not a production application
- Real-time video or multi-face detection pipelines — scope is identification from still low-resolution face crops
- Training on paid cloud GPU — the project must work within free-tier notebook constraints
- Face verification (1:1) as the primary metric — the target protocol is 1:N identification

## Context

**Domain characteristics.** TinyFace is a native low-resolution benchmark: faces come from real uncontrolled web/surveillance imagery rather than down-sampled high-resolution photos. This distinction is central — methods that perform well on synthetically degraded data often fail on native LR data, because real degradation includes motion blur, compression artifacts, poor lighting, and extreme pose that down-sampling does not reproduce. The dataset covers roughly 5,139 labelled identities.

**Counterintuitive prior — CONFIRMED (2026-07-30).** Super-resolution front-ends do not improve recognition and measurably hurt it. The TinyFace founding paper's own Table 5 reports a 32.1 baseline dropping to 28.8 (SRCNN), 29.4 (DRRN), and 26.0 (VDSR), concluding that all SR methods degrade deep-learning face recognition. Upscaling hallucinates plausible detail that is not identity-preserving — perceptual quality improves while identity accuracy falls. SR is therefore an optional ablation with a bicubic control, never a pipeline stage.

**The project is a reproduction study, not a model-building exercise.** A published, MIT-licensed, ungated checkpoint (AdaFace IR-101 / WebFace4M via CVLface) scores ~72.0 Rank-1 on TinyFace with zero training, against a claimed SOTA of ~76.18. The entire recent research frontier sits in a ~4-point band above a downloadable model. Consequently: fine-tuning is not the path to a result (full fine-tuning is published to *reduce* accuracy), pretraining corpus dominates method choice (+10.8 points from data scale alone at fixed architecture, vs ~1 point for swapping the margin loss), and the project's differentiation lies in evaluation rigor and analysis rather than in modelling. Notably, none of CVLface, AdaFace, or PETALface publishes a CMC curve, resolution-stratified results, or a distractor ablation — all three are cheap once embeddings are cached.

**The dominant risk is silent evaluation failure biased upward.** The reference evaluation function averages only over probes that have a gallery mate, so broken gallery construction removes probes from the denominator and *raises* the reported accuracy with no error and no warning. Similarly, omitting the 153,428-image distractor set moves Rank-1 from ~71–73 to ~75–77 while remaining silently non-comparable to every published figure. Assertions on probe/mate counts and score-matrix shape are load-bearing, not defensive decoration.

**Working style.** The developer wants to explore and discuss strategies rather than execute a predetermined plan, and wants a solid conceptual understanding of what is happening under the hood without writing low-level implementations by hand. The research and comparison work is therefore a genuine deliverable, not a formality.

**Expected accuracy range.** Published TinyFace Rank-1 results span roughly 44% (original 2018 baseline) to the low 70s for recent methods using large-scale pretrained backbones. Exact figures to be confirmed during research. A credible result well short of SOTA, honestly reported and clearly explained, satisfies the project goal.

## Constraints

- **Compute**: Free-tier Colab/Kaggle notebooks only — no paid GPU rental. Session timeouts, preemption, and limited VRAM (typically T4/P100 class) are hard limits. Training must be checkpointed and resumable from persistent storage from the start, not retrofitted.
- **Timeline**: A few weeks of steady evening and weekend work — room to explore and iterate, but not open-ended.
- **Data access**: *(Corrected 2026-07-30 by research — the original assumption was wrong.)* TinyFace requires **no data-use agreement**. It is a ~141 MB public Google Drive download (`tinyface.zip`) behind Google's large-file virus-scan interstitial, not an auth wall; the ACCV'18 paper states it was released publicly. The residual risk is link rot or Drive anonymous-download quota on a 2018 link, mitigated in minutes via "Add shortcut to My Drive" → mount → copy. Acquisition is a day-one task, not a multi-day gate. The optional *pre-aligned* derivative does require a short Google Form — submit day one, in parallel, and design around it not arriving.
- **Data licensing**: TinyFace and QMUL-SurvFace are released under research-only licenses with no-redistribution conditions. This restricts publishing sample images or derived weights publicly — relevant because this is intended as a portfolio artifact.
- **Implementation depth**: Established libraries and pretrained backbones for the heavy lifting; effort concentrated on adaptation, tuning, evaluation, and explanation.
- **Reproducibility**: Results must be reproducible — fixed seeds, pinned dependencies, documented protocol adherence. An unreproducible high score is a project failure.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Target native LR data (TinyFace) rather than down-sampled HR data | Native low-resolution degradation is the real problem; synthetic down-sampling produces misleadingly optimistic results | — Pending |
| Research and compare approaches before committing | Developer wants to understand tradeoffs; the LR literature contains counterintuitive results worth knowing before building | — Pending |
| Assemble from libraries and pretrained backbones rather than build from scratch | Goal is understanding and a credible result within a few weeks on free compute, not reimplementation | — Pending |
| Prioritize rigor and reproducibility over peak accuracy | Portfolio value comes from demonstrable sound methodology, not from an unverifiable score | — Pending |
| Annotated notebook as the demo artifact | Doubles as portfolio writeup and explanation of the pipeline — serves both the demo and understanding goals | — Pending |
| Fallback dataset is QMUL-SurvFace only — **not** SCFace | Access risk turned out to be minimal (TinyFace is a public download), so the fallback is unlikely to be needed. SCFace is removed regardless: it requires a cover letter on institutional letterhead signed by full-time staff, and explicitly states a student signature is not acceptable — effectively blocked for a solo unaffiliated developer | ✓ Good — corrected by research before any work was committed |
| Evaluation harness is built and externally validated **before** any training | All four research streams independently converged on this. A published checkpoint with a published TinyFace number turns harness correctness into a known-answer test, validating alignment + embedding + gallery construction + metric simultaneously. Directly serves the Core Value: a wrong protocol is the only failure mode that silently destroys the result | — Pending |
| Super-resolution front-ends are demoted to an optional ablation, not a candidate approach | **Decision resolved by research.** The TinyFace founding paper's own Table 5 shows every SR front-end scoring *below* doing nothing (32.1 baseline → 28.8 SRCNN / 29.4 DRRN / 26.0 VDSR), and no SR stage appears anywhere in the 2022–2026 SOTA band | ✓ Good — prior confirmed from primary source |
| Parameter-efficient adaptation (LoRA) over full fine-tuning, if any training is done | Full fine-tuning is *published to reduce* accuracy (73.31 → 71.11; corroborated independently by two papers), while LoRA recovers to ~75.4 — and LoRA is also the option that fits free-tier VRAM. Evidence and compute constraint point the same way | — Pending |
| Checkpoint/resume designed in from the start | Free-tier session timeouts make interrupted training the normal case, not an edge case | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-07-30 after initialization and domain research (dataset-access and SCFace assumptions corrected; SR prior confirmed and closed)*
