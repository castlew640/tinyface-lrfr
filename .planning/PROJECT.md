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

- [ ] Obtain a native low-resolution face recognition dataset with a published evaluation protocol (TinyFace preferred; SCFace or QMUL-SurvFace as fallbacks)
- [ ] Compare viable LR face recognition approaches with documented tradeoffs before committing to one
- [ ] Implement the chosen recognition pipeline using established libraries and pretrained backbones
- [ ] Train/adapt the model within free-tier notebook session limits, with checkpoint and resume support
- [ ] Evaluate against the dataset's official 1:N identification protocol and report Rank-1 and Rank-20 accuracy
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

**Counterintuitive prior.** The literature is notably skeptical that super-resolution front-ends improve recognition — upscaling can hallucinate plausible facial detail that is not identity-preserving, improving perceptual quality while degrading recognition accuracy. This is a finding the research phase should confirm or refute before the approach is chosen.

**Working style.** The developer wants to explore and discuss strategies rather than execute a predetermined plan, and wants a solid conceptual understanding of what is happening under the hood without writing low-level implementations by hand. The research and comparison work is therefore a genuine deliverable, not a formality.

**Expected accuracy range.** Published TinyFace Rank-1 results span roughly 44% (original 2018 baseline) to the low 70s for recent methods using large-scale pretrained backbones. Exact figures to be confirmed during research. A credible result well short of SOTA, honestly reported and clearly explained, satisfies the project goal.

## Constraints

- **Compute**: Free-tier Colab/Kaggle notebooks only — no paid GPU rental. Session timeouts, preemption, and limited VRAM (typically T4/P100 class) are hard limits. Training must be checkpointed and resumable from persistent storage from the start, not retrofitted.
- **Timeline**: A few weeks of steady evening and weekend work — room to explore and iterate, but not open-ended.
- **Data access**: TinyFace typically requires a data-use agreement with QMUL, which may take days to clear or may not be granted. Dataset acquisition carries genuine risk and needs a decision gate rather than an assumption.
- **Data licensing**: TinyFace and QMUL-SurvFace are released under research-only licenses. This may restrict publishing sample images or trained weights publicly — relevant because this is intended as a portfolio artifact.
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
| Accept fallback datasets if TinyFace access stalls | Access risk is real and outside the developer's control; SCFace and QMUL-SurvFace offer comparable LR protocols | — Pending |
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
*Last updated: 2026-07-30 after initialization*
