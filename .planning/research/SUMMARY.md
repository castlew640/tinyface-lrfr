# Project Research Summary

**Project:** Low-Resolution Face Recognition (TinyFace)
**Domain:** Native low-resolution face recognition — 1:N identification benchmark reproduction (TinyFace/QMUL)
**Researched:** 2026-07-30
**Confidence:** MEDIUM-HIGH

## Executive Summary

This is a **benchmark reproduction study**, not a model-building project — and all four research streams converged independently on that reframing. The decisive fact: a published, MIT-licensed, ungated checkpoint (AdaFace IR-101 pretrained on WebFace4M, distributed via CVLface on HuggingFace) scores **Rank-1 ≈ 72.0–72.4 on TinyFace with zero training**, against a claimed SOTA of **76.18**. The entire research frontier of the last several years occupies a ~4-point band above a model you can download and run in an afternoon on a free T4. Feature extraction over all ~161,600 test images is roughly 2 PFLOP — minutes of GPU compute, I/O-bound in practice.

The naive project plan is therefore **inverted**. Fine-tuning is not the path to a result; it is a published *regression*. PETALface (WACV 2025 Oral) reports the same Swin-B/WebFace4M model at **73.31 frozen → 71.11 after full fine-tuning** on the TinyFace training split, with LoRA recovering to ~75.4; AdaFace's own ablation shows 72.74 → 71.32 → 75.37 on the same axis; FaceMoE independently confirms the effect. Separately, **pretraining corpus dominates method choice**: at fixed IR-50 architecture, TinyFace Rank-1 moves 59.44 (CASIA) → 64.99 (MS1MV2) → 70.20 (WebFace4M) — +10.8 points from data alone, versus ~1 point for swapping the margin loss. Distillation-from-CASIA papers top out at 47.91. You cannot out-method a pretraining-data deficit on free compute.

The spine of the plan is consequently the **known-answer test**: build the evaluation harness first, then reproduce the published ~72.0 with the published weights. That single check simultaneously validates alignment, embedding extraction, gallery construction, and metric computation — converting the project's one fatal risk (a subtly wrong protocol producing a plausible but fictional number) from unmeasurable into measured, at the cheapest possible moment and before a single training hour is spent. The dominant risk is *not* compute and *not* dataset access; it is **silent evaluation failure that biases the number upward**. The most dangerous instance is documented in Pitfall 1 below and deserves a single assertion line that is arguably the most important line of code in the project.

## Key Findings

### Recommended Stack

Use the **preinstalled** Colab/Kaggle environment (Python 3.12, torch 2.10.0 + torchvision 0.25.0, NumPy 2.x, SciPy 1.18) and never `pip install torch`. **Do not build on the `mk-minchul/AdaFace` repo** — it is ~2 years stale, pins PyTorch 1.8, and its `tinyface_helper.py` uses `np.object`/`np.bool` (removed in NumPy ≥1.24), so it hard-crashes on current Colab. Its successor **CVLface** (same author, MIT, 14 ungated HF checkpoints, ships the canonical TinyFace R1/R5 board) is the correct base. Port the ~40-line evaluation helper by hand rather than cloning it — porting it is also the fastest way to actually understand the protocol, which is an explicit project goal.

**Core technologies:**

- **CVLface + `transformers` `AutoModel.from_pretrained(..., trust_remote_code=True)`** — pretrained IR/ViT backbones and the reference TinyFace evaluator. Highest-leverage dependency; simultaneously the tooling, the baseline, and the ground truth for the reproduction check.
- **`scipy.io.loadmat`** — non-negotiable. The official TinyFace protocol ships only as MATLAB `.mat` files; there is no JSON/CSV alternative.
- **`gdown`** — fetches the 141 MB `tinyface.zip` past Google Drive's large-file virus-scan interstitial.
- **`minchul/cvlface_DFA_mobilenet` (primary) / `insightface` RetinaFace (cross-check)** — alignment. Prefer the AdaFace/CVLface **pre-aligned** release (Google Forms, submit day one) to remove alignment as a confound entirely.
- **W&B + a plain CSV/JSONL on Drive, both on** — the CSV is the reproducibility artifact; W&B is the live view and survives preemption.

**Explicitly avoid:** anything MXNet-based (dead), FaceX-Zoo (`NOASSERTION` licence), `deepface` for the core pipeline (abstracts away the mechanics the developer wants to understand), and Partial FC / DALI / RecordIO scale machinery (solves a million-identity problem this project does not have).

### Expected Features

The "user" is a technical reviewer reading the repo. "Features" means capabilities and artifacts that make the result credible.

**Must have (table stakes):**

- Dataset acquisition with SHA256 + printed counts, and the official `.mat` protocol harness (gallery = `Gallery_Match` ∪ 153,428 distractors) — a hand-rolled split is not TinyFace.
- **Protocol assertions that fail loudly** — gallery size, probe/mate counts, basename uniqueness, train/test ID disjointness.
- **Zero-shot baseline reproducing a published number** — the anchor result *and* the unit test for the harness.
- Rank-1/5/10/20 reported together (the superset costs nothing), with a **regime column** (zero-shot vs fine-tuned) and a **pretraining-data column** on every table row.
- Retained score/rank artifacts, CMC curve, pinned environment + fixed seeds + one-command re-run, checkpoint/resume, honest gap analysis, annotated notebook, licence/ethics note.

**Should have (competitive) — these are where the differentiation actually lives:**

- **Resolution-stratified Rank-1** (bin probes by native pixel area). The single most on-topic analysis for an LR project; published papers almost never do it. Highest value per hour in the entire corpus.
- **Distractor-count ablation** (4K / 20K / 60K / 157K) — quantifies exactly how much a naive eval would have inflated the number.
- **Backbone-scale sweep** (IR18 66.07 → IR50 70.20 → IR101 72.0+), zero training, three inference runs.
- **LoRA adaptation arm** — mirrors the actual SOTA recipe, cheap, best effort-to-insight ratio of any training work.
- **Full-fine-tune-vs-LoRA head-to-head** replicating the published counterintuitive ablation; **verified leaderboard with provenance flags**; failure-case analysis; mAP.

Notably: **none of CVLface, AdaFace, or PETALface ships a CMC curve, resolution-stratified results, or a distractor ablation.** That gap is small, cheap, achievable, and exactly where a rigour-first portfolio project should aim.

**Defer / never:** SOTA chasing (structurally impossible — FaceMoE/PETALface need 8× A5000-class training), training a backbone from scratch (~48 Rank-1 ceiling), a distillation-from-scratch arm, benchmark sprawl, web demo/Gradio/Docker, hand-reimplementing margin losses, large hyperparameter sweeps, publishing weights or face images.

### Architecture Approach

Three facts shape everything: the compute host is unreliable (so training is a **resumable state machine** whose durable state lives outside the session); the artifact is doubled (so **modules are the single source of truth and notebooks are thin clients** importing them via `sys.path`, not `pip install -e`); and the dataset is tiny in bytes but huge in count (~150–200 MB, **fits entirely in RAM** — no LMDB, no WebDataset, no Drive I/O in the loop). The hard structural rule is **`eval/` never imports `train/`**, enforced by a test. That boundary is what makes eval-first possible and makes "score any checkpoint, including an off-the-shelf one" true by construction.

**Major components:**

1. **Acquisition + manifest + cache (L0/L1)** — idempotent fetch/verify; authoritative `(path, split, label, role)` table; decode once into a contiguous `uint8` array at *native* size (pre-resizing to 112×112 would produce a 6.1 GB cache and bake in the interpolation choice, which is itself a legitimate experimental variable).
2. **`eval/protocol.py` — FROZEN and tested.** Indices, labels, roles, the `-100` distractor convention. The credibility keystone; gets its own test file and is not edited casually.
3. **`Embedder` protocol (`images → L2-normalized vectors`)** — the load-bearing seam. A pretrained backbone satisfies it (zero-training baseline day one); a fine-tuned checkpoint satisfies it; an SR front-end + backbone satisfies it, making "does SR help?" a config flag and one eval run rather than a separate pipeline.
4. **Chunked scorer** — see memory arithmetic below.
5. **`CheckpointState`** — 13 slots, atomic write.
6. **Typed config (dataclass + YAML + OmegaConf) + per-run manifest** — reproducibility as a data structure. Full Hydra is overkill and its working-directory rewriting fights notebooks.

**Memory arithmetic (this is where the project can actually break).** Training *cannot* OOM: 7,804 training images, ~294 MB even at 112×112, epoch ≈1 minute on a T4 — which is precisely why epoch-boundary checkpointing is sufficient and mid-epoch resume is unwarranted complexity. **Evaluation can OOM**, and it does so right when you are producing the headline number: P × G = 3,728 × 157,871 float32 ≈ **2.35 GB**, and `argsort` of that adds **+4.7 GB**. The fix is that Rank-N does not require a sort — `rank = 1 + count(gallery_scores > best_mate_score)`, chunked over probes, drops peak to ~**0.4 GB**. **This must be in v1 of the scorer, not added after the first crash.** Also save per-probe top-K (K=50, ~1.5 MB) to keep qualitative failure analysis available.

**Checkpoint state — 13 slots, not just model weights.** Backbone, **margin head** (owns the learned class-centre matrix — omitting it silently re-initializes learned parameters and produces a nonsense loss on resume), optimizer, scheduler, **AMP `GradScaler`** (omitting it restarts the loss scale at 65536, causing a burst of skipped/overflowed steps after *every* resume), epoch/step/samples_seen, four RNG states (python/numpy/torch-CPU/torch-CUDA), sampler state, best-metric bookkeeping, and `config_hash` + `git_sha` guards. **Atomic write is mandatory**: local temp → `flush` + `fsync` → `os.replace`, then async mirror to Drive/HF Hub; keep `prev.pt`. A preemption mid-write to a Drive FUSE mount produces a truncated file that loses the entire run. Test the kill-and-resume path on day one against an uninterrupted run with the same seed.

### Critical Pitfalls

1. **Silently dropped probes inflating the mean — the highest-severity silent failure.** The reference `DIR_FAR()` averages only over probes with a gallery mate (`match_indices = label_mat.any(axis=1)`). If gallery construction is broken (wrong label parsing, missing images, alignment failures dropping files), those probes are removed from the **denominator**, the survivors are the well-represented ones, and **accuracy goes up with no error and no warning**. Fix: turn the reference code's diagnostic print into `assert n_nonmate == 0 and n_mate == 3728`. **This is the single most important line in the project.**
2. **Reporting a distractor-free number as a TinyFace result.** Dropping `Gallery_Distractor` (153,428 images, ~97% of the gallery) moves Rank-1 from ~71–73 to ~75–77 and is silently non-comparable to everything you will cite. REE reports both columns explicitly: 73.06 with distractors vs **77.22 without** — a ~4-point swing from gallery construction alone. Assert `score_mat.shape == (3728, 157871)` and print it next to every accuracy. Warning sign: an off-the-shelf backbone scoring above 75 is a *missing distractor set*, not a good result.
3. **Model selection on the test protocol.** TinyFace ships **no validation split** — 2,570 train IDs, 2,569 test IDs, and that is all. The natural iterate-and-keep-the-best loop turns the headline into a max over N noisy evaluations, invisibly. Fix: carve an identity-disjoint val mini-protocol out of the *training* identities (~2,050 fit / ~520 val, plus a fixed 20K distractor subsample seeded once and committed to git), do all selection there, and enforce a **declared test-run budget** (≤3) with an append-only run log published in the notebook. A visible run-count log is what makes the honesty claim *verifiable* rather than asserted.
4. **Full fine-tuning and SR front-ends both make it worse — and both are published.** 73.31 → 71.11 for full fine-tuning (catastrophic forgetting from large gradient updates); 32.1 → 28.8/29.4/26.0 for SRCNN/DRRN/VDSR front-ends in the TinyFace paper's own Table 5 ("All SR methods degrade the performance of a deep learning FR model"). Both belong in the results table as **pre-registered ablations with controls**, never on the critical path. Reproducing a counterintuitive published negative result is a stronger portfolio statement than any positive number.
5. **Garbage alignment, especially soft failure.** MTCNN detects only 479/700 faces at 15–32 px (~32% hard failure); the worse mode is landmarks returned but *wrong*, mis-canonicalizing every crop with no diagnostic signal. ARoFace measured >50% TAR drop at FAR=1e-5 on low-quality faces under alignment perturbation (IJB-C 95.31 → 16.17) while high-quality faces stayed robust. Mitigations: prefer the pre-aligned release; **never silently drop a failed image** (centre-crop fallback preserves protocol composition — and report the failure rate, which is one of the most interesting numbers in the project); visually audit ~100 aligned crops in a grid; treat a shortfall against the known ~72 as *your preprocessing*, not the model.
6. **Basename collision.** The reference harness indexes features by filename stem into a dict. Extracting `Training_Set` into the same tree as `Testing_Set`, or leaving an old aligned directory in place, silently overwrites entries and mismaps embeddings to identities. `assert len(set(keys)) == len(keys) == 161599`.
7. **Reproducibility landmines.** `--use_flip_test` and `--fusion_method` (default `pre_norm_vector_add`) each move the number and default silently — record both in every run manifest. AdaFace expects **BGR**, 112×112, `mean=0.5, std=0.5`; wrong channel order silently costs many points and looks like a modelling failure. Notebook outputs store images as inline base64 and **bypass `.gitignore`** — install `nbstripout` before any data exists.

### Corrections to PROJECT.md

Three PROJECT.md statements are contradicted by the research and should be updated when the roadmap is written:

- **"TinyFace typically requires a data-use agreement with QMUL, which may take days to clear or may not be granted."** Largely **false**. The stack researcher probed the links live: `tinyface.zip` is a **141 MB public Google Drive file** behind a large-file virus-scan interstitial, not an auth wall, and the ACCV'18 paper states the dataset was "released publicly." The pitfalls researcher independently agrees. The real risk is **link rot / Drive anonymous-download quota on a 2018 link** — mitigated in minutes by "Add shortcut to My Drive" → `drive.mount()` → copy. Treat acquisition as a **day-one spike**, not a multi-day planning gate. (The *pre-aligned* derivative does require a short Google Form — submit it day one, in parallel.)
- **"SCFace or QMUL-SurvFace as fallbacks."** SCFace is **effectively blocked** for a solo unaffiliated developer: it requires a cover letter on institutional letterhead and a signature from a full-time staff member, and the site states explicitly that a student signature is not acceptable. **QMUL-SurvFace is the real fallback** (also a public Drive zip, 389 MB, ships its own open-set protocol and test code). Remove SCFace from the fallback list.
- **"Counterintuitive prior [on super-resolution] … the research phase should confirm or refute."** **Resolved — confirmed**, from the TinyFace founding paper's own Table 5, and corroborated by the absence of any SR stage in the 2022–2026 SOTA band. This decision is closed. SR is demoted from a candidate approach to an **optional time-boxed ablation with a bicubic control arm**.

### Unresolved Disagreement: which metric is the headline

The researchers did **not** converge here, and the roadmap should carry this forward as an open item rather than assume a resolution.

- The reference `tinyface_helper.py` computes `DIR_FAR()` — an open-set detection-and-identification-rate function with distractors labelled `-100`. Its docstring names the switch: `FARs: false alarm rates, if 1.0, closed-set identification (CMC)`, and at `FARs=[1.0]` it sets a threshold that accepts everything and reduces to plain CMC.
- The original Cheng et al. paper describes the protocol as **open-set** (distractors of unknown identity). Papers With Code labels the leaderboard **closed-set**. Most modern papers headline plain CMC Rank-1.
- The features researcher resolves this as *"closed-set 1:N identification against a distractor-augmented gallery"* and considers it settled by the reference implementation. The architecture researcher flags the same question as *"the highest-severity architectural risk in the project"* and insists it be pinned against the **official evaluation code shipped in the download**, not inferred from papers. The pitfalls researcher's framing (both words are correct about different things — the *gallery* is open-set in composition, the *metric* is closed-set in computation) is the most useful reconciliation, but it is a reading, not a verification.

**Direction for the roadmap:** resolve this against the official `.mat` files and evaluation code during the protocol phase, write the operative definition down in one sentence in the notebook, and implement exactly that. Because published AdaFace numbers appear as **71.38 / 72.02 / 73.49 / 74.40** across different papers, **every reported number needs both a regime column (zero-shot vs fine-tuned) and a distractor column (with vs without)**. Reporting DIR@FAR=1% as clearly-labelled extra analysis is cheap and distinguishing; reporting it *as* "Rank-1" is not.

## Implications for Roadmap

Granularity: **standard (5–8 phases)**. The ordering below is the strongest convergent recommendation across all four research files: **evaluation before training, and a published-number calibration gate between them.**

### Phase 1: Project Setup & Reproducibility Rig

**Rationale:** Several pitfalls are only preventable *before* data exists — `.gitignore` for data dirs, an `nbstripout`/pre-commit hook (notebook outputs embed images as base64 and bypass `.gitignore`), pinned deps, and seeding. Retrofitting any of these is expensive or impossible. Also establishes the module/notebook duality that "logic in the notebook" otherwise destroys.
**Delivers:** `lrfr/` package skeleton; typed config (dataclass + YAML + OmegaConf); `seed_everything`; `env.py` host detection (colab/kaggle/local); the one bootstrap cell; `requirements.lock.txt`; storage adapters + **checkpoint round-trip test on a toy model** (kill and resume, matching an uninterrupted run's loss).
**Note:** the checkpoint round-trip belongs *here*, not in the training phase — PROJECT.md's instinct that resume must be designed in from the start is correct, and this is its concrete content.

### Phase 2: Data Acquisition & Preparation

**Rationale:** A day-one spike, not a multi-day gate (see corrections above). Alignment is the largest silent-accuracy risk and must be settled before any number is trusted.
**Delivers:** `tinyface.zip` on persistent storage with SHA256 and provenance; `.mat` files loading via `scipy.io.loadmat`; **authoritative counts read out of the `.mat` files, not from memory**; manifest table; single-archive → local-disk → `.npy` cache at native size; alignment (pre-aligned release preferred, else DFA-mobilenet with a centre-crop fallback that never drops an image) with a logged per-image success record and a **visual audit grid of ~100 crops**.
**Gate:** counts verified; visual audit passes; pre-aligned-data form submitted in parallel on day one.

### Phase 3: Evaluation Harness & Protocol (FROZEN)

**Rationale:** This is the credibility keystone and carries five of the seven critical pitfalls. Crucially, most of it is **buildable and fully testable against a synthetic protocol of the same shape** (P≈3.7K, G≈158K, 2,569 IDs, `-100` distractors) — so it is not blocked on Phase 2 and can absorb any acquisition delay.
**Delivers:** frozen `protocol.py`; chunked scorer (counting reduction, ~0.4 GB peak) + top-K retention; `metrics.py` (CMC Rank-1/5/10/20, mAP, bootstrap CI) validated on hand-computed cases; the **val mini-protocol** built from training identities, committed and never regenerated; the append-only test-run log with a declared budget; per-run manifest emission; the full assertion battery.
**Non-negotiable:** `assert n_nonmate == 0 and n_mate == 3728`, `assert score_mat.shape == (3728, 157871)`, `assert len(set(keys)) == len(keys) == 161599`.

### Phase 4: Calibration Gate & Zero-Training Baseline ★

**Rationale:** The **known-answer test**. Load public CVLface AdaFace IR-101/WebFace4M weights, run the harness, and check you land within ~1 point of the published ~72.0 Rank-1 / ~74.5 Rank-5. This validates alignment + embedding + gallery construction + metric **simultaneously**, converting every evaluation pitfall from "hope I got it right" into "verified against a known number." It also yields a real, shippable, defensible result in week one — the floor every later result is compared against, and insurance if everything downstream fails. All four researchers named this as the project's highest-credibility artifact.
**Delivers:** reproduced published number; cached embedding bank (161,599 × 512, ~166 MB fp16) enabling all later metric work at **seconds of CPU, zero GPU**; first row of `results.csv`; the backbone-identity-leakage limitation stated explicitly.
**Gate:** if the number does not land, **stop and debug the harness** — do not proceed. A shortfall is your preprocessing, not the model.

### Phase 5: Zero-Training Analysis & Ablations

**Rationale:** Everything here is near-free once the embedding bank is cached, requires no training, and is precisely where this project can differentiate — *none* of CVLface, AdaFace, or PETALface publishes a CMC curve, resolution-stratified results, or a distractor ablation. Highest reviewer-value per GPU-minute in the whole project.
**Delivers:** CMC curve 1→100; **resolution-stratified Rank-1** by native pixel area; **distractor-count ablation** (4K/20K/60K/157K); backbone-scale sweep (IR18/IR50/IR101 × pretraining corpus — the training-data-scale curve is the single most interesting plot available); mAP; feature-norm-vs-quality plot; failure-case analysis; the verified leaderboard table with provenance flags (including "TransFace 62.77 unverified at primary source").

### Phase 6: Adaptation Experiment (LoRA, time-boxed)

**Rationale:** The one training arm worth doing. The published evidence and the compute constraint point the same way — a rare alignment worth exploiting: full fine-tuning **loses** (73.31 → 71.11) and also costs more VRAM; LoRA recovers to ~75.4 and fits free tier. Pre-register the prediction before running.
**Delivers:** LoRA arm on the TinyFace train split (Protocol 1), selected entirely on the val mini-protocol; a **deliberate full-fine-tune arm as the counterintuitive-ablation control**, replicating the 72.74 / 71.32 / 75.37 pattern; exercised real kill-and-resume; AdaFace loss over ArcFace; BN frozen; warmup + low LR + separate head LR + gradient accumulation to effective batch 256–512.
**Explicit success criterion:** "adaptation did not help, here is the evidence and the published corroboration" is a **successful** outcome. No phase may be named or motivated by a target accuracy number. Time-box hard.

### Phase 7: Optional SR Ablation (cut first if time is short)

**Rationale:** The SR prior is already resolved from primary sources, so this phase confirms a known negative with a *modern* SR model Cheng et al. could not test. Genuinely publishable-grade negative result — but strictly optional.
**Delivers:** three arms (no-SR control / bicubic control / learned SR), everything else held constant; perceptual metrics (PSNR/LPIPS) reported *next to* Rank-1 so the divergence is the finding; prediction pre-registered in the notebook before running. SR is an `Embedder` decorator and a config flag — never a pipeline stage.

### Phase 8: Writeup & Annotated Notebook

**Rationale:** Explicitly the demo artifact per PROJECT.md, and the pitfalls research warns that ≥25% of the timeline must be reserved for it — "notebook not started by the timeline midpoint" is a named warning sign.
**Delivers:** notebook that **restarts-and-runs-all in a fresh Colab session from a clean clone**; complete results table with **all** arms including negative and abandoned ones; honest gap analysis against the verified leaderboard with matching protocol variants; protocol-pitfalls section; Data & Ethics section (research-only licence, no redistribution, no demographic breakdown performed and why); the published test-run log.

### Phase Ordering Rationale

- **Eval before training is the spine, and it is unanimous.** The one failure mode that destroys the stated Core Value is a subtly wrong protocol. Build eval first and gate on Phase 4, and the protocol is *proven correct against an external reference* before any training hour is spent. Build it after, and every number is conditional on an unaudited assumption. Secondary benefits: a real result in week one; the "compare approaches" requirement becomes executable measurements rather than a literature paraphrase; and training without a scorer produces checkpoints you cannot rank, wasting the one resource you cannot buy more of.
- **Phase 3 is deliberately decoupled from Phase 2** so a data-acquisition delay costs nothing — the protocol and metrics code is testable against a synthetic protocol of identical shape. This turns the one genuinely external risk into parallelizable work.
- **Checkpointing sits in Phase 1, not Phase 6.** Resume is the normal case on free tier, not an edge case, and retrofitting it is the failure mode PROJECT.md names explicitly.
- **Analysis (Phase 5) precedes adaptation (Phase 6)** because it is free, differentiating, and unblocked by the cached embedding bank — while training is expensive, published to regress, and time-boxed. If the timeline slips, Phases 6 and 7 are the ones to cut; the project still ships.
- **Phase 8 is a real phase with real budget,** not a trailing activity.

### Research Flags

Phases likely needing deeper research during planning (`/gsd-plan-phase --research-phase N`):

- **Phase 3 (Evaluation harness) — highest priority.** The exact protocol variant (closed-set CMC vs open-set DIR@FAR, distractor handling, flip-fusion convention, exact probe/match counts) must be pinned against the official evaluation code and `.mat` files shipped in the download, not inferred from papers. This is the project's single highest-severity open item and the researchers explicitly disagree on it.
- **Phase 6 (LoRA adaptation).** PETALface used 8× A5000 for 40 epochs; the scaled-down single-T4 equivalent (LoRA rank, target modules, epochs, subset) has no published recipe and needs a spike before the phase is committed.
- **Phase 2 (Data prep)** — light flag only, contingent on which alignment path lands. If the pre-aligned release arrives via the form, alignment risk collapses and no research is needed; if self-alignment is required, research the DFA-mobilenet integration path.

Phases with standard patterns (skip research-phase):

- **Phase 1 (Setup)** — checkpoint schema, seeding, and config patterns are fully specified in ARCHITECTURE.md down to the 13-slot inventory and the atomic-write sequence.
- **Phase 4 (Calibration/baseline)** — the loading path is verified live (exact repo IDs, file sizes, the `os.chdir` requirement for CVLface's `wrapper.py`) and the expected number is published.
- **Phase 5 (Analysis)** — pure NumPy over a cached embedding bank; no external unknowns.
- **Phase 8 (Writeup)** — no technical unknowns.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | **HIGH** | Every version, licence, and download link probed live 2026-07-30 against first-party APIs — PyPI JSON, HuggingFace `/api/models`, GitHub API, raw source files, `colabtools` issue search. Byte-exact checkpoint sizes and HTTP 200 anonymous confirmed. Free-tier limits are the weak spot (Google publishes no SLA — treat as indicative and re-verify in session one). |
| Features | **MEDIUM-HIGH** | Protocol structure and the AdaFace/PETALface/A-SKD/Cheng et al. numbers read from paper HTML and official repo READMEs, mutually consistent across three sources. Two flagged exceptions: exact probe/gallery-match counts (**LOW** — sources conflict: 1,864/2,221 vs 2,569 vs 3,728; must be read from the `.mat` files) and TransFace 62.77 (**LOW** — third-party tables only, unverifiable at primary source; omit or flag). |
| Architecture | **MEDIUM** | Memory arithmetic is **HIGH** (direct arithmetic from confirmed counts). Structural claims are reasoned argument corroborated by tracked issues (PyTorch #36650 — no `Sampler.state_dict`), HF Accelerate's documented state set, and community reports; free-tier persistence behaviour has no official SLA to cite. The build-order argument is an argument, not a citation — but it is independently reached by all four researchers, which is meaningful corroboration. |
| Pitfalls | **MEDIUM-HIGH** | Protocol mechanics (Pitfalls 1–4) are **HIGH** — traced to the primary paper *and* verified by reading the reference source code directly rather than summarizing it. Quantitative literature claims (SR degradation, alignment sensitivity, fine-tuning regression) are **MEDIUM-HIGH**, each sourced to a named paper with specific numbers, and the fine-tuning-degradation finding is corroborated across two independent papers. Infrastructure claims are **MEDIUM**. |

**Overall confidence:** **MEDIUM-HIGH**. The four files converged independently on the four load-bearing conclusions (eval-before-training, the ~72 zero-shot baseline, pretraining-corpus dominance, SR-hurts), which is strong corroboration. The residual uncertainty is concentrated in exactly one place — the precise metric definition — and it is resolvable from files shipped with the dataset.

### Gaps to Address

- **Which metric is the headline (closed-set CMC vs open-set DIR@FAR).** Highest-severity open item; researchers disagree. **Resolve during Phase 3 against the official evaluation code and `.mat` files in the download.** Until resolved, carry both a regime column and a with/without-distractors column on every reported number.
- **Exact probe / gallery-match / distractor counts.** 3,728 / 4,443 / 153,428 are widely cited and self-consistent (and the assertion values recommended above), but sources genuinely conflict. **Read them out of `probe_img_ID_pairs.mat` and `gallery_match_img_ID_pairs.mat` in Phase 2 and report *those*.** Printing the authoritative counts in the notebook is itself a credibility artifact. Update the Phase 3 assertions to whatever the files say.
- **Whether the pre-aligned TinyFace release is obtainable** (Google Form, unknown turnaround). Materially changes Phase 2 risk and whether ~72.0 is exactly reproducible. **Submit the form on day one** and design Phase 2 to work either way.
- **Whether the `degradation` augmentation group helps or hurts on natively LR data.** Genuinely unknown — designed as an ablatable config flag rather than a default, deliberately.
- **Realistic LoRA-on-T4 budget.** No published single-GPU recipe. Spike before committing Phase 6.
- **Backbone identity leakage** (pretraining corpora vs TinyFace test identities). Unauditable on free compute. Handle by **scoping the claim precisely in the writeup**, not by pretending to resolve it — that paragraph converts an unexamined liability into a demonstration of methodological awareness.
- **TransFace 62.77.** Unverified at primary source. Omit from comparison tables, or include with an explicit "unverified — secondary source" flag.

## Sources

Full source lists with per-claim confidence ratings live in the four research files. Highlights:

### Primary (HIGH confidence)

- Live HTTP probes 2026-07-30: `qmul-tinyface.github.io` + Google Drive (`tinyface.zip`, 141 MB, public); `qmul-survface.github.io` (389 MB, public); `scface.org` (institutional letterhead required); HuggingFace `/api/models/minchul/*` (14 checkpoints, `gated: false`, byte-exact sizes); PyPI JSON API; GitHub API; `colabtools` issue search (#5801 closed ⇒ Colab on torch 2.10.0); Kaggle `Dockerfile.tmpl` (`FROM` the Colab image ⇒ converged runtimes).
- AdaFace reference implementation read directly, not summarized: [`validation_lq/tinyface_helper.py`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/tinyface_helper.py) (gallery concatenation, `DIR_FAR` closed-set path, `match_indices` probe-dropping, basename indexing, `np.object`/`np.bool` break), [`validate_tinyface.py`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/validate_tinyface.py) (`use_flip_test`, `fusion_method` defaults), [`validation_lq/README.md`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/README.md) (pad-0.1 → 256 → MTCNN recipe; "MTCNN may fail to align many images"; no-redistribution condition).
- Cheng, Zhu & Gong, *Low-Resolution Face Recognition*, ACCV 2018 — [arXiv:1811.08965](https://ar5iv.labs.arxiv.org/html/1811.08965) — protocol, 153,428 distractors, Table 5 SR degradation, native-vs-synthetic gap (44.5 vs 63.4 Rank-20), CSRI 44.8.
- [CVLface (MIT)](https://github.com/mk-minchul/CVLface) — the TinyFace R1/R5 board; model zoo; single-GPU evaluation.

### Secondary (MEDIUM confidence)

- [PETALface, WACV 2025 Oral — arXiv:2412.07771](https://arxiv.org/abs/2412.07771) — Protocol 1 definition; full fine-tuning 73.31 → 71.11; LoRA 75.37/75.64; 8× A5000 compute.
- [FaceMoE — arXiv:2606.32040](https://arxiv.org/html/2606.32040) — SOTA 76.18; independent confirmation of fine-tuning degradation; the 2026 leaderboard table.
- [Recognizability Embedding Enhancement — arXiv:2304.10066](https://ar5iv.labs.arxiv.org/html/2304.10066) — explicit with-distractors 73.06 vs without 77.22; AdaFace repro 71.38 / 75.67.
- [AdaFace CVPR 2022 — arXiv:2204.00964](https://arxiv.org/abs/2204.00964); [KP-RPE CVPR 2024 — arXiv:2403.14852](https://arxiv.org/pdf/2403.14852); [ARoFace ECCV 2024 — arXiv:2407.14972](https://arxiv.org/html/2407.14972v1); [A-SKD ECCV 2022 — arXiv:2209.14498](https://arxiv.org/abs/2209.14498); [Identity Overlap — arXiv:2405.09403](https://arxiv.org/pdf/2405.09403); [Landmark Detection in LR Faces — arXiv:1907.13255](https://arxiv.org/pdf/1907.13255) (MTCNN 479/700 at 15–32 px).
- [PyTorch Reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html); PyTorch issue #36650; HF Accelerate checkpointing guide; colabtools #1538/#1542/#1607/#1691/#2539.

### Tertiary (LOW confidence — needs validation)

- Exact probe/gallery-match counts — sources conflict; **read from the `.mat` files**.
- TransFace TinyFace 62.77 — third-party tables only; **omit or flag**.
- Colab free-tier limits (T4 16 GB, ~12 h session, ~90 min idle) — Google publishes no SLA and states these vary; **re-verify in session one**.
- Kaggle Save-and-Commit persistence semantics and Drive small-file latency — community reports, structurally credible but uncited by any official source.

---
*Research completed: 2026-07-30*
*Ready for roadmap: yes*
