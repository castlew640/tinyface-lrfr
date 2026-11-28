# Requirements: Low-Resolution Face Recognition (TinyFace)

**Defined:** 2026-07-30
**Core Value:** A reproducible, honestly-measured identification accuracy on a published low-resolution face recognition protocol, with a clear explanation of *why* the chosen approach works.

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### Infrastructure & Reproducibility

- [x] **INFRA-01**: Project runs from a pinned dependency lockfile using the preinstalled Colab/Kaggle torch build, never reinstalling torch
- [x] **INFRA-02**: A single `seed_everything` call fixes Python, NumPy, torch-CPU, and torch-CUDA RNG state, and every run records its seed
- [x] **INFRA-03**: Host detection identifies Colab vs Kaggle vs local and resolves persistent-storage paths accordingly
- [x] **INFRA-04**: Core logic lives in an importable package; notebooks are thin clients that import it rather than duplicating logic
- [x] **INFRA-05**: Notebook outputs are stripped before commit so embedded base64 face images never enter git history
- [x] **INFRA-06**: Training checkpoints capture model, margin head, optimizer, scheduler, AMP scaler, epoch/step counters, all four RNG streams, and a config hash
- [x] **INFRA-07**: Checkpoints are written atomically (temp → fsync → replace) so a preemption mid-write cannot truncate and destroy a run
- [x] **INFRA-08**: A kill-and-resume test demonstrates that an interrupted run resumes to the same loss trajectory as an uninterrupted run with the same seed
- [x] **INFRA-09**: Every run emits a manifest recording config, git SHA, seed, and the evaluation flags that silently affect results (flip-test, fusion method)

### Data Acquisition & Preparation

- [ ] **DATA-01**: TinyFace archive is downloaded to persistent storage and verified by recorded SHA256 before use
- [x] **DATA-02**: Official protocol `.mat` files load successfully and their authoritative counts are read from the files themselves rather than assumed from literature
- [x] **DATA-03**: A manifest table records path, split, identity label, and protocol role for every image
- [x] **DATA-04**: Images are decoded once into a cached array at native resolution, so interpolation choice remains an experimental variable rather than being baked into the cache
- [ ] **DATA-05**: Alignment never silently drops an image — failures fall back to centre-crop so protocol composition is preserved, and the per-image failure rate is logged and reported
- [ ] **DATA-06**: A visual audit grid of sample aligned crops is inspected before any accuracy number is trusted
- [x] **DATA-07**: Extraction avoids basename collisions between training and testing sets, verified by asserting key uniqueness against total image count

### Evaluation Harness

- [x] **EVAL-01**: The gallery is constructed as the official match set unioned with the full distractor set; its exact shape is asserted and printed alongside every accuracy figure
- [x] **EVAL-02**: Probe/mate counts are asserted, not merely printed, so broken gallery construction cannot silently shrink the denominator and inflate accuracy
- [x] **EVAL-03**: Train and test identity sets are asserted disjoint
- [x] **EVAL-04**: The operative metric definition (closed-set CMC vs open-set DIR@FAR, and distractor handling) is resolved against the official evaluation code shipped with the dataset and written down in one unambiguous sentence
- [x] **EVAL-05**: Rank computation uses a counting reduction rather than a full sort, chunked over probes, keeping peak memory well below free-tier limits
- [x] **EVAL-06**: The full similarity score matrix and per-probe top-K results are retained so downstream analyses never require re-running extraction
- [x] **EVAL-07**: Rank-1, Rank-5, Rank-10, and Rank-20 are computed together and validated against hand-computed cases
- [x] **EVAL-08**: The evaluation module never imports from the training module, enforced by a test, so any checkpoint including an off-the-shelf one can be scored
- [x] **EVAL-09**: A validation mini-protocol carved from training identities exists for all model selection, generated once and committed
- [x] **EVAL-10**: Test-protocol runs are counted against a declared budget in an append-only log that is published in the final writeup

### Baseline & Calibration

- [ ] **BASE-01**: A published pretrained checkpoint is loaded and evaluated with zero training
- [ ] **BASE-02**: The reproduced Rank-1 lands within a stated tolerance of the published figure, gating all further work — a shortfall is treated as a preprocessing defect, not a model result
- [ ] **BASE-03**: The embedding bank is cached so all subsequent metric work runs on CPU in seconds without re-extraction
- [ ] **BASE-04**: The baseline result is recorded as the first row of a results table carrying regime and pretraining-corpus columns

### Analysis

- [ ] **ANLY-01**: A CMC curve is plotted across ranks 1 through 100
- [ ] **ANLY-02**: Rank-1 accuracy is reported stratified by native probe pixel area, binned into resolution bands
- [ ] **ANLY-03**: A distractor-count ablation reports Rank-1 across increasing gallery sizes, quantifying how much a distractor-free evaluation would have inflated the headline number
- [ ] **ANLY-04**: A leaderboard table of published results carries per-row citations and explicit provenance flags marking any figure that could not be verified at a primary source

### Documentation & Reporting

- [ ] **DOC-01**: Every reported number carries a regime column (zero-shot vs fine-tuned) and a distractor column (with vs without)
- [ ] **DOC-02**: An annotated notebook explains the reasoning behind each design decision, not merely the steps taken
- [ ] **DOC-03**: The notebook restarts-and-runs-all successfully in a fresh session from a clean clone
- [ ] **DOC-04**: Gap analysis compares the achieved result against the verified leaderboard using matching protocol variants, and explains the remaining gap
- [ ] **DOC-05**: A protocol-pitfalls section documents the comparability failure modes and how each was prevented
- [ ] **DOC-06**: A data and ethics note states the research-only license, confirms no redistribution of images or derived weights, and scopes the accuracy claim honestly with respect to possible pretraining identity overlap

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Adaptation Experiments

*Decision deferred to after the calibration gate passes, per explicit user choice. Published evidence favours LoRA over full fine-tuning on both accuracy and free-tier VRAM.*

- **ADAPT-01**: LoRA adaptation arm trained on the official training split, with all model selection performed on the validation mini-protocol
- **ADAPT-02**: A deliberate full-fine-tune control arm replicating the published counterintuitive ablation, where a result below baseline is a successful outcome
- **ADAPT-03**: Seed-variance reporting across the training arms, with an explicit note that zero-shot evaluation is deterministic and needs none

### Extended Analysis

- **XANLY-01**: Backbone-scale sweep across model capacities and pretraining corpora, isolating capacity from method with zero training
- **XANLY-02**: Failure-case gallery of misidentified probes tagged by apparent cause
- **XANLY-03**: mAP reported alongside rank metrics
- **XANLY-04**: Feature-norm versus image-quality plot, probing whether the chosen model's stated mechanism holds on native low-resolution data

### Super-Resolution Ablation

*Decision deferred, per explicit user choice. The underlying finding is already confirmed from primary sources.*

- **SR-01**: Three-arm comparison — no-SR control, bicubic control, and a modern learned SR front-end — with all else held constant
- **SR-02**: Perceptual metrics reported adjacent to Rank-1 so the divergence between perceptual gain and identity loss is the finding
- **SR-03**: Prediction pre-registered in the notebook before the arm is run

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| Super-resolution as a default pipeline stage | Measured to hurt in the benchmark's own founding paper (32.1 baseline → 26.0–29.4 with SR front-ends); no 2022–2026 state-of-the-art method includes one. Permitted only as an isolated ablation, never on the critical path |
| Full fine-tuning as the primary approach | Published to reduce accuracy (73.31 → 71.11), corroborated independently by two papers, and more VRAM-expensive than the alternative that works better |
| Training a backbone from scratch | Ceiling is roughly 48 Rank-1 at the achievable data scale — weeks of free-tier compute to land far below a free download |
| Reimplementing margin losses by hand | Explicitly ruled out by the user. Understanding comes from reading and explaining the loss geometry, not retyping it |
| Building a custom face detection/alignment pipeline | Landmark detection is unreliable at ~20×16 pixels, and rolling a custom one breaks comparability with published numbers |
| Web demo, Gradio, FastAPI, or Docker deployment | The annotated notebook is the demo artifact. Adds no evidence of ML competence and the research-only license likely forbids serving the data |
| Real-time video or multi-face detection pipelines | Different problem (detection plus tracking); scope is 1:N identification from still crops |
| Chasing state-of-the-art accuracy | Published leaders require 8×A5000-class training runs. Structurally impossible on free tier and explicitly not the goal |
| Selecting any checkpoint or threshold by test-set accuracy | Leakage. Silently converts the headline into a max-over-trials — the most common way portfolio ML becomes dishonest without intent |
| Reporting on a self-made random split | Not TinyFace, and incomparable to every published result |
| Adding further benchmarks (IJB-S, XQLFW, SCFace) | Multiplies protocol-correctness surface area. Depth on one protocol beats shallow breadth across four |
| Publishing trained weights or sample face images | Research-only license with no-redistribution conditions. Publish code, metrics, and plots instead |
| Large hyperparameter sweeps | Free-tier budget is better spent on analysis artifacts; sweeps on a preemptible GPU mostly produce partial runs |
| Custom experiment-tracking framework or MLflow rig | Classic portfolio-ML time sink — the infrastructure gets reviewed instead of the science |
| Distillation-from-scratch reproduction | Requires large-scale student training for a ceiling far below the free zero-shot baseline. Covered as a literature comparison row instead |
| SCFace as a fallback dataset | Requires a cover letter on institutional letterhead signed by full-time staff; explicitly states a student signature is not acceptable — effectively blocked for a solo unaffiliated developer |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| INFRA-01 | Phase 1 | Complete |
| INFRA-02 | Phase 1 | Complete |
| INFRA-03 | Phase 1 | Complete |
| INFRA-04 | Phase 1 | Complete |
| INFRA-05 | Phase 1 | Complete |
| INFRA-06 | Phase 1 | Complete |
| INFRA-07 | Phase 1 | Complete |
| INFRA-08 | Phase 1 | Complete |
| INFRA-09 | Phase 3 | Complete |
| DATA-01 | Phase 2 | sha recorded + cross-host match; auto re-verified next session |
| DATA-02 | Phase 2 | Complete |
| DATA-03 | Phase 2 | Complete |
| DATA-04 | Phase 2 | Complete |
| DATA-05 | Phase 2 | Pending |
| DATA-06 | Phase 2 | Pending |
| DATA-07 | Phase 2 | Complete |
| EVAL-01 | Phase 3 | Complete |
| EVAL-02 | Phase 3 | Complete |
| EVAL-03 | Phase 3 | Complete |
| EVAL-04 | Phase 3 | Complete (confirmed vs official MATLAB code) |
| EVAL-05 | Phase 3 | Complete |
| EVAL-06 | Phase 3 | Complete |
| EVAL-07 | Phase 3 | Complete |
| EVAL-08 | Phase 3 | Complete |
| EVAL-09 | Phase 3 | Complete (protocols/tinyface_val.json) |
| EVAL-10 | Phase 3 | Complete |
| BASE-01 | Phase 4 | Pending |
| BASE-02 | Phase 4 | Pending |
| BASE-03 | Phase 4 | Pending |
| BASE-04 | Phase 4 | Pending |
| ANLY-01 | Phase 5 | Pending |
| ANLY-02 | Phase 5 | Pending |
| ANLY-03 | Phase 5 | Pending |
| ANLY-04 | Phase 5 | Pending |
| DOC-01 | Phase 6 | Pending |
| DOC-02 | Phase 6 | Pending |
| DOC-03 | Phase 6 | Pending |
| DOC-04 | Phase 6 | Pending |
| DOC-05 | Phase 6 | Pending |
| DOC-06 | Phase 6 | Pending |

**Coverage:**

- v1 requirements: 40 total
- Mapped to phases: 40 ✓
- Unmapped: 0 ✓

**Per-phase distribution:**

| Phase | Requirements | Count |
|-------|--------------|-------|
| Phase 1 — Reproducibility Rig | INFRA-01 … INFRA-08 | 8 |
| Phase 2 — Data Acquisition & Preparation | DATA-01 … DATA-07 | 7 |
| Phase 3 — Frozen Evaluation Harness | EVAL-01 … EVAL-10, INFRA-09 | 11 |
| Phase 4 — Calibration Gate & Zero-Training Baseline | BASE-01 … BASE-04 | 4 |
| Phase 5 — Zero-Training Analysis | ANLY-01 … ANLY-04 | 4 |
| Phase 6 — Annotated Notebook & Writeup | DOC-01 … DOC-06 | 6 |

v2 requirements (ADAPT-01…03, XANLY-01…04, SR-01…03) are tracked but deliberately
excluded from the v1 roadmap.

---
*Requirements defined: 2026-07-30*
*Last updated: 2026-11-28 after Phase 3 harness build (see phases/03-frozen-evaluation-harness/03-NOTES.md)*
