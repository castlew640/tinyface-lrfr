# Feature Research

**Domain:** Native low-resolution face recognition — reproduction/benchmark project on TinyFace (QMUL)
**Researched:** 2026-07-30
**Confidence:** MEDIUM-HIGH (protocol and published numbers verified against primary sources — paper HTML and official repos; a few counts flagged VERIFY-LOCALLY)

---

## Framing Note

This is a **learning and portfolio project**, not a product. "Features" here means **capabilities and artifacts the repository must contain** for the result to be credible to the developer and to a reviewer. The "user" is a technical reviewer reading the repo, and the developer's own future self.

The organising principle from PROJECT.md holds and is reinforced by the research: **an honest 66% that anyone can re-run beats an unreproducible 74%.** As it happens, ~72% is reachable *without training anything at all* — see §2.

Every capability below carries two flags:

- **Complexity:** LOW / MEDIUM / HIGH
- **Free-tier feasibility:** ✅ FEASIBLE (fits a free T4/P100 session) · ⚠️ TIGHT (fits with checkpointing + scope cuts) · ❌ INFEASIBLE (needs multi-GPU cluster)

---

## 1. The Protocol Is the Foundation (Read This First)

Everything else in this document depends on getting the evaluation right. A wrong protocol makes every downstream artifact worthless.

### 1.1 Verified dataset facts

| Property | Value | Confidence |
|----------|-------|------------|
| Labelled identities | 5,139 | HIGH — stated on qmul-tinyface.github.io and in Cheng et al. |
| Total images | 169,403 | HIGH — same sources |
| Average resolution | ~20×16 px | HIGH |
| Labelled images | ~16K (169,403 − 153,428 distractors ≈ 15,975) | HIGH — arithmetic is self-consistent |
| Distractor images (unlabelled) | 153,428 | HIGH — agrees across Cheng et al., FaceMoE, and third-party descriptions |
| Official identity split | **2,570 train IDs / 2,569 test IDs** | HIGH — stated in Cheng et al. |
| Download size | 148 MB | MEDIUM — from official site |

**Structure of the test protocol:** the ~8K images belonging to the 2,569 *test* identities are split in half. One half becomes the **probe set**; the other half becomes the **gallery match set**. All 153,428 unlabelled distractors are then appended to the gallery. Final gallery ≈ 157K images.

⚠️ **VERIFY LOCALLY:** sources disagree on the exact probe/match counts. One extraction of Cheng et al. gives probe ≈ 1,864 / match ≈ 2,221 / gallery total 154,471; another description gives "2,569 probe identities and 157,871 gallery images." **Do not cite either from memory.** The distributed `Testing_Set/*.mat` files are authoritative — read the counts out of `probe_img_ID_pairs.mat` and `gallery_match_img_ID_pairs.mat` and report *those*. Printing these counts in the notebook is itself a credibility artifact (see §3, TS-3).

### 1.2 Closed-set or open-set? — the honest answer

Sources genuinely conflict, and both readings are defensible:

- Cheng et al. describe it as **open-set**, because the gallery contains 153,428 images of unknown identity.
- Most modern papers and the reference implementation call it **closed-set 1:N identification**, because every probe *does* have a mate in the gallery — the distractors are noise, not unmatched-probe tests.

**Resolution:** the reference implementation settles it. `AdaFace/validation_lq/tinyface_helper.py` computes `DIR_FAR(score_mat, label_mat, ranks)` — a detection-and-identification-rate function that, evaluated at FAR = 1, reduces exactly to closed-set rank-N accuracy. So in practice: **closed-set rank retrieval, with a large distractor-inflated gallery.**

The correct phrasing for the writeup: *"closed-set 1:N identification against a distractor-augmented gallery."* Saying flatly "open-set" invites a reviewer to ask for a DIR-vs-FAR curve you did not produce.

### 1.3 Two incompatible regimes both called "TinyFace Rank-1"

This is the single most important comparability trap, and it is verified from primary sources on both sides:

| | **Regime A — Zero-shot** | **Regime B — "Protocol 1" fine-tuned** |
|---|---|---|
| Uses the 2,570 TinyFace train IDs? | **No** | **Yes** |
| Reference | `AdaFace/validation_lq/tinyface_helper.py` loads *only* `Testing_Set`; no train data is referenced | PETALface (WACV 2025): *"In Protocol 1, we fine-tune our models on the training set of TinyFace and evaluate them on its test set."* |
| Who reports this way | AdaFace, KP-RPE, CVLface model zoo | PETALface, FaceMoE, CSRI (original) |
| Typical Rank-1 | 66–76 | 71–76 |

**Consequence:** a zero-shot 72.02 and a fine-tuned 75.72 are *not* on the same axis. Any comparison table in this project must have a column stating which regime each row used. Papers routinely omit this, which is precisely why stating it is a differentiator.

### 1.4 Rank reporting conventions have drifted

| Era | Ranks reported | Also reported |
|-----|----------------|---------------|
| Original (Cheng et al. 2018) | **Rank-1, Rank-20, Rank-50** | mAP |
| Modern (AdaFace, KP-RPE, PETALface, FaceMoE, CVLface) | **Rank-1, Rank-5, Rank-10** | — |
| Reference implementation default | `ranks=[1, 5, 20]` | — |

PROJECT.md targets **Rank-1 and Rank-20**, which is the *original* convention. That is a defensible and arguably better choice — but it means **almost no modern paper publishes a Rank-20 you can compare against.** Two options, both fine, pick one deliberately:

- Report **Rank-1, Rank-5, Rank-10, Rank-20** (superset). Costs nothing — the helper already returns a rank list. **Recommended.**
- Report Rank-1 + Rank-20 only and state explicitly that Rank-20 has no modern comparator.

Also worth reviving: **mAP**. Cheng et al. reported it, modern papers dropped it, and it is more informative than Rank-1 under a 157K distractor gallery. Reporting it is cheap and distinguishing.

### 1.5 Comparability failure modes — the checklist

| Mistake | Why it inflates/deflates | Detection |
|---------|--------------------------|-----------|
| Evaluating on the **train** identity split | Train IDs are not the benchmark; numbers are meaningless | Assert the ID set read from the `.mat` files is disjoint from `Training_Set` |
| **Dropping distractors** from the gallery | Gallery shrinks 157K → ~4K; Rank-1 jumps enormously | Print `len(gallery)` and assert ≈ 157K |
| Fine-tuning on TinyFace train, comparing to zero-shot numbers | Regime mismatch (§1.3) | Regime column in every table |
| **Tuning on the test set** (picking a checkpoint/threshold by test Rank-1) | Classic leakage; the reported number is a max over trials | Carve a validation split out of `Training_Set`; freeze all choices before the single test run |
| Re-aligning/re-cropping images differently than the reference | Alignment dominates LR performance — the entire premise of KP-RPE | Use the pre-aligned release, or document the aligner and version |
| Comparing across **different pretraining data** as if it were a method delta | MS1MV2 → WebFace12M alone moves AdaFace R100 from 68.21 → 72.29 (+4.1) | Training-data column in every table |
| Reporting Rank-5 as Rank-20 (or vice versa) | Rank-20 is ~5–15 pts above Rank-1 | Label explicitly; never report a bare "rank accuracy" |
| Averaging over a self-made random split | Not the published protocol; incomparable to everything | Only ship numbers produced by the official `.mat` lists |

---

## 2. Approach Families — Verified Numbers and Real Compute Cost

All Rank-1 figures below were retrieved during this research from paper HTML, official repo READMEs, or published comparison tables. Provenance is noted; nothing here is recalled.

| Family | Representative | TinyFace Rank-1 | Training data | Regime | Complexity | Free-tier |
|--------|----------------|-----------------|---------------|--------|------------|-----------|
| **Off-the-shelf HR-pretrained backbone, zero-shot** | AdaFace IR101 | **72.02** (R5 74.52) | WebFace4M | A | LOW | ✅ inference only |
| | AdaFace IR101 | **72.29** (R5 74.97) | WebFace12M | A | LOW | ✅ |
| | AdaFace IR101 (CVLface) | **72.42** (R5 74.81) | WebFace12M | A | LOW | ✅ |
| | AdaFace IR101 | **68.21** (R5 71.54) | MS1MV2 | A | LOW | ✅ |
| | **AdaFace IR18 (CVLface)** | **66.07** (R5 70.71) | WebFace4M | A | LOW | ✅ ideal starter |
| | ArcFace R50 | 73.04 / 76.85 / 79.45 | WebFace4M | mixed | LOW | ✅ |
| | CosFace R50 | 72.71 / 76.36 / 78.99 | WebFace4M | mixed | LOW | ✅ |
| | CurricularFace R100 | 63.68 (R5 67.65) | MS1MV2 | A | LOW | ✅ |
| | URL R100 | 63.89 (R5 68.67) | MS1MV2 | A | LOW | ✅ |
| | TransFace-B | ~62.77 ⚠️ LOW conf | Glint360K | unclear | LOW | ✅ |
| **Resolution-robust embedding (quality-adaptive margin)** | AdaFace Swin-B | 74.40 / 77.62 / 79.51 | WebFace4M | mixed | HIGH to train | ❌ to train, ✅ to eval |
| **Alignment-robust encoding** | KP-RPE ViT-B | **75.80–75.86** (R5 78.49) | WebFace4M | A | HIGH to train | ❌ to train, ✅ to eval |
| | KP-RPE+AdaFace ViT (CVLface) | **76.10** (R5 78.92) | WebFace12M | A | HIGH | ❌ / ✅ eval |
| **PEFT adaptation (LoRA)** | PETALface Swin-B | **75.72** (R5 78.86) | WF4M → TinyFace | B | MEDIUM | ⚠️ scaled down |
| | ‑ plain LoRA ablation | 75.37 (R5 78.88) | same | B | MEDIUM | ⚠️ **best value/effort** |
| | ‑ *full* fine-tune ablation | **71.32** ← *worse than doing nothing* | same | B | MEDIUM | ⚠️ |
| | ‑ pretrained, untouched | 72.74 | WF4M | A | LOW | ✅ |
| **Mixture-of-Experts** | FaceMoE Swin-B | **76.18** / 79.69 / 81.75 | WebFace4M | B | HIGH | ❌ |
| **HR→LR knowledge distillation** | A-SKD (ECCV'22) | **47.91** (R5 56.55) | CASIA-WebFace ↓24px | — | MEDIUM | ⚠️ days on T4 |
| | HORKD | 45.49 (R5 54.80) | CASIA ↓ | — | MEDIUM | ⚠️ |
| | Base (no KD) | 42.19 (R5 50.62) | CASIA ↓ | — | LOW | ⚠️ |
| | AT (attention transfer) | 36.56 ← *worse than base* | CASIA ↓ | — | MEDIUM | ⚠️ |
| | F-SKD (arXiv 2303.04681) | not TinyFace-headline | CASIA ↓ | — | MEDIUM | ⚠️ |
| **Joint SR + identity (end-to-end)** | CSRI (original 2018) | **44.8** / R20 60.4 / R50 65.1 / mAP 36.2 | TinyFace train | B | HIGH | ⚠️ |
| **Bolt-on super-resolution front-end** | CentreFace + DRRN | **29.4** ← *worse than baseline 32.1* | — | — | MEDIUM | ✅ but pointless |
| | CentreFace + SRCNN | 28.8 | — | — | MEDIUM | ✅ |
| | CentreFace + VDSR | **26.0** ← −6.1 vs baseline | — | — | MEDIUM | ✅ |
| | RPCN | 18.6 | — | — | HIGH | ⚠️ |
| **2018-era generic backbones (historical floor)** | CentreFace | 32.1 / R20 44.5 / R50 48.4 | — | A | LOW | ✅ |
| | VggFace | 30.4 / 40.4 / 42.7 | — | A | LOW | ✅ |
| | SphereFace | 22.3 / 35.5 / 40.5 | — | A | LOW | ✅ |
| | DeepID2 | 17.4 / 25.2 / 28.3 | — | A | LOW | ✅ |

**Provenance.** Cheng et al. rows (CSRI, SR front-ends, 2018 backbones) verified from the ACCV 2018 paper HTML — these include the Rank-20/Rank-50/mAP columns modern papers dropped. AdaFace rows verified from the official MIT-licensed GitHub README and the CVLface model zoo. Leaderboard rows (CosFace/ArcFace/AdaFace × R50/ViT-B/Swin-B, KP-RPE, PETALface, FaceMoE) from the FaceMoE comparison table. PETALface ablations and compute from the paper HTML. A-SKD rows from the ECCV 2022 paper HTML. TransFace is the one number I could **not** verify at a primary source — it appears only in third-party tables and TransFace's own paper is IJB-C-focused, not TinyFace-focused. **Do not put TransFace in a comparison table without re-verifying it.**

### 2.1 Four findings that should shape the whole project

**(a) Super-resolution front-ends measurably hurt.** PROJECT.md flagged this as a "counterintuitive prior to confirm or refute." **Confirmed, from the benchmark's own founding paper.** Every SR front-end Cheng et al. tested scored *below* the untouched baseline: 32.1 → 28.8 (SRCNN), 26.0 (VDSR), 29.4 (DRRN). CSRI recovers to 44.8 only because SR is *jointly optimised end-to-end with the identity loss* — not applied as a preprocessing stage. And no method in the 2022–2026 SOTA band contains an SR stage at all. Mechanism: perceptual SR hallucinates plausible-but-not-identity-preserving detail, and injects a domain shift the recognition backbone never saw in training.

**(b) Full fine-tuning of a strong pretrained backbone also hurts.** PETALface's own ablation: Swin-B/WebFace4M scores 72.74 untouched, **71.32 after full fine-tuning on TinyFace**, and 75.37 with plain LoRA. Catastrophic forgetting. This is the most useful finding in the entire corpus for a compute-constrained project — **the cheap option is also the better option.**

**(c) Pretraining scale dominates method choice.** AdaFace IR101 moves 68.21 → 72.29 purely by swapping MS1MV2 for WebFace12M. That +4.1 is larger than the gap between most competing *methods*. Meanwhile, distillation papers training small backbones on CASIA-WebFace top out around 47.91. **You cannot out-method a pretraining-data deficit.** Any "train it yourself" arm of this project is competing in the 40s, not the 70s.

**(d) Therefore the highest-value work is inference and evaluation, not training.** A correct zero-shot evaluation of a downloadable MIT-licensed checkpoint reproduces a real published number in the low 70s for the cost of one T4 forward pass over 169K images. That is the project's anchor result, and it is *free*.

---

## 3. Feature Landscape

### 3.1 Table Stakes — without these the result is not credible

| # | Capability / Artifact | Why non-negotiable | Complexity | Free-tier |
|---|---|---|---|---|
| TS-1 | **Dataset acquisition + integrity check** — obtain TinyFace, record SHA256 of the archive, print image/ID counts | Everything downstream is void if the data is wrong or a different release; PROJECT.md already flags access as a risk gate | LOW | ✅ |
| TS-2 | **Official protocol harness** — load `probe_img_ID_pairs.mat` and `gallery_match_img_ID_pairs.mat`, build gallery = match ∪ distractors | This *is* the benchmark; a hand-rolled split is not TinyFace | MEDIUM | ✅ |
| TS-3 | **Protocol assertions that fail loudly** — assert gallery ≈157K, assert probe∩train-IDs = ∅, print all counts | Turns §1.5's failure modes into things that cannot silently happen | LOW | ✅ |
| TS-4 | **Baseline zero-shot evaluation reproducing a published number** — AdaFace/CVLface checkpoint, no training | The anchor result. Proves the harness is correct *before* any modelling. If you can't hit 72.02±0.5 with the IR101 WebFace4M weights, your harness is broken | LOW | ✅ ~15–30 min |
| TS-5 | **Rank-1 + Rank-5 + Rank-10 + Rank-20 reported together** | Rank-20 is the PROJECT.md target but has no modern comparator; the superset costs nothing (§1.4) | LOW | ✅ |
| TS-6 | **Regime + training-data labelled on every table row** | Without it your comparison table is misleading (§1.3, §2.1c) | LOW | ✅ |
| TS-7 | **Full similarity score matrix retained**, not just the scalar | CMC curves, mAP, per-probe failure analysis, and stratified results all need it. Retrofitting this is painful | LOW | ✅ (~4K×157K fp16 ≈ 1.2 GB — chunk it) |
| TS-8 | **CMC curve, Rank 1→100** | The standard identification-task plot. Its absence reads as "didn't understand the task" | LOW | ✅ |
| TS-9 | **Pinned environment + fixed seeds + one-command re-run** | PROJECT.md: unreproducible = failure | LOW | ✅ |
| TS-10 | **Checkpoint/resume from Drive** for any training arm | Free-tier preemption is the normal case, not an edge case | MEDIUM | ✅ |
| TS-11 | **Honest gap analysis vs the verified leaderboard** | The stated core value. Requires §2's table with citations | LOW | ✅ |
| TS-12 | **Annotated notebook explaining *why*, not just *what*** | The stated demo artifact | MEDIUM | ✅ |
| TS-13 | **License compliance note** — research-only data; state that sample images and any adapted weights are not redistributed | Portfolio repo under a research-only DUA; getting this wrong is a real problem, and handling it visibly signals professionalism | LOW | ✅ |

### 3.2 Differentiators — what elevates this above a tutorial follow-along

| # | Capability / Artifact | Value proposition | Complexity | Free-tier |
|---|---|---|---|---|
| D-1 | **Resolution-stratified results** — bin probes by native pixel area (e.g. <16², 16–24², 24–32², >32²), report Rank-1 per bin | The single most on-topic analysis for an *LR* project. Published papers almost never do it despite it being the whole point. Near-free given TS-7 | LOW | ✅ |
| D-2 | **Empirical replication of the SR-hurts finding** — run one SR front-end (Real-ESRGAN / GFPGAN), show Rank-1 drops | Turns a cited claim into your own measurement, on *modern* SR that Cheng et al. couldn't test. Genuinely publishable-grade negative result | MEDIUM | ✅ inference only |
| D-3 | **Distractor-count ablation** — Rank-1 vs gallery size (4K / 20K / 60K / 157K) | Demonstrates you understand *why* the distractors are there and quantifies how much a naive eval would have inflated your number | LOW | ✅ free given TS-7 |
| D-4 | **LoRA adaptation arm (Protocol 1)** on the TinyFace train split | Mirrors the actual SOTA recipe, is *cheap*, and can plausibly beat your own zero-shot baseline. The best effort-to-insight ratio available | MEDIUM | ⚠️ hours on T4, scaled down |
| D-5 | **Full-fine-tune-vs-LoRA head-to-head** replicating PETALface's 72.74 / 71.32 / 75.37 pattern | Reproducing a *counterintuitive published ablation* is a strong rigor signal. Also the cheapest possible "we tested the obvious thing and it lost" | MEDIUM | ⚠️ |
| D-6 | **Backbone-scale sweep** — IR18 (66.07) → IR50 → IR101 (72.02) zero-shot, all from the CVLface zoo | Cleanly isolates capacity from method with zero training. Three inference runs | LOW | ✅ |
| D-7 | **Failure-case gallery** — montage of probes the model gets wrong, tagged by cause (pose / blur / occlusion / near-duplicate ID) | Shows engagement with the data, not just the metric. High signal per unit effort | MEDIUM | ✅ |
| D-8 | **Seed-variance reporting on the training arms only**, with an explicit note that zero-shot eval is deterministic | Reporting ±σ over 3 seeds is rigor. Knowing *not* to report it for deterministic inference is *understanding* — and quietly rules out cargo-culting | LOW | ⚠️ 3× the LoRA cost |
| D-9 | **Verified leaderboard table with citations and provenance flags** — including "could not verify TransFace at primary source" | Most repos copy numbers from other repos. Marking which you verified and which you couldn't is the rarest and most credible thing here | LOW | ✅ |
| D-10 | **Protocol-pitfalls section** documenting §1.5, ideally with the measured cost of one violation | Teaches the reader something. This is what makes a portfolio piece get read to the end | LOW | ✅ |
| D-11 | **Score-distribution / quality-vs-feature-norm plot** (AdaFace's premise: feature norm ≈ image quality) | Probes whether the mechanism behind your chosen model actually holds on native LR data | LOW | ✅ |
| D-12 | **mAP alongside rank metrics** | Revives a metric Cheng et al. reported and the field dropped; more informative under a 157K-distractor gallery | LOW | ✅ |

### 3.3 Anti-Features — deliberately do not build

| # | Feature | Surface appeal | Why it's a trap | Do instead |
|---|---|---|---|---|
| AF-1 | **Super-resolution preprocessing stage** | Intuitive: "upscale then recognise" | **Measured to hurt**: 32.1 → 26.0/28.8/29.4 (Cheng et al. Tbl 5). No 2022–26 SOTA method has one | Run it *once* as D-2 to demonstrate the negative result, then discard |
| AF-2 | **Full fine-tuning of the pretrained backbone** | The default "adapt to my data" move | **Measured to hurt**: 72.74 → 71.32 (PETALface ablation). Also the most expensive option | LoRA (D-4). Cheaper *and* better |
| AF-3 | **Training a backbone from scratch** | "Real ML" feeling | Ceiling is ~48 Rank-1 on CASIA-scale data (A-SKD). Weeks of T4 time to land 25 pts below a free download. Explicitly out of scope in PROJECT.md | Use CVLface/AdaFace checkpoints |
| AF-4 | **Reimplementing ArcFace/CosFace/AdaFace margin losses** | "Understand the mechanics" | PROJECT.md rules this out. Understanding comes from *reading and explaining* the loss in the notebook, not retyping it | Explain the loss geometry in prose + a small illustrative plot |
| AF-5 | **Building a face detection / MTCNN alignment pipeline** | Feels like a complete system | Alignment on 20×16 px faces is unreliable — that failure is literally why KP-RPE exists. Rolling your own also breaks comparability with published numbers (§1.5) | Use the pre-aligned TinyFace release; cite the alignment as a fixed protocol constant |
| AF-6 | **Web demo / Gradio / FastAPI / Docker deploy** | "Portfolio needs a demo" | Explicitly out of scope in PROJECT.md. Consumes days, adds zero evidence of ML competence, and the research-only license likely forbids serving the data anyway | The annotated notebook *is* the demo |
| AF-7 | **Real-time video / multi-face pipeline** | Impressive-looking | Out of scope. Different problem (detection + tracking), and TinyFace is still crops | Stay on 1:N identification from crops |
| AF-8 | **Chasing SOTA (75–76 Rank-1)** | Number go up | FaceMoE/PETALface/KP-RPE need 8× A5000-class training (PETALface: 8 GPUs × 40 epochs). Structurally impossible on free tier, and explicitly not the goal | Reproduce ~66–72 zero-shot, add a LoRA delta, explain the remaining gap |
| AF-9 | **Selecting a checkpoint or threshold by test-set Rank-1** | "Just picking the best model" | Leakage. Silently converts your headline number into a max-over-trials. The most common way portfolio ML projects become dishonest without anyone intending it | Hold out a validation split from `Training_Set`; freeze all choices; run test **once** |
| AF-10 | **Reporting on a self-made random split** because the `.mat` files are fiddly | Faster to get a number | Not TinyFace. Incomparable to every published result. Silently inflates | Spend the afternoon on TS-2. It is the project |
| AF-11 | **Benchmark sprawl** (adding IJB-S, SCface, XQLFW, QMUL-SurvFace) | "More benchmarks = more rigor" | Multiplies protocol-correctness surface area, each with its own traps. Depth on one protocol > shallow breadth on four | One benchmark, done correctly. Keep SCface/SurvFace as *fallbacks* per PROJECT.md, not additions |
| AF-12 | **Publishing trained weights or sample face images** | Standard OSS practice | TinyFace/QMUL-SurvFace are research-only licensed; PROJECT.md flags this | Publish code + metrics + plots. Note the restriction visibly (TS-13) |
| AF-13 | **Large hyperparameter sweep** | Looks thorough | Free-tier budget is better spent on the analysis artifacts in §3.2. Sweeps on a preempted T4 mostly produce partial runs | 2–3 principled LoRA configs; spend the saved time on D-1/D-3/D-7 |
| AF-14 | **Custom training loop / experiment framework / MLflow rig** | Engineering pride | Classic portfolio-ML time sink. The infrastructure gets reviewed, not the science | A CSV of results + matplotlib. Use CVLface's harness for the parts it already covers |
| AF-15 | **Distillation-from-scratch arm** (A-SKD/F-SKD reproduction) | Genuinely interesting technique | Requires training a student on CASIA-scale data for a ~48 Rank-1 ceiling. Days-to-weeks on free tier, 24 pts below your free baseline | Cover it in the notebook as a *literature comparison* row, not an implemented arm |
| AF-16 | **Citing TransFace's 62.77 in a comparison table** | It's in every blog post | I could not verify it at a primary source; TransFace's own paper is IJB-C-focused | Omit, or include with an explicit "unverified — secondary source" flag |

---

## 4. Feature Dependencies

```
TS-1 Dataset acquisition  ── DECISION GATE (DUA may stall/fail)
    │
    └──requires──> TS-2 Official protocol harness (.mat lists)
                       │
                       ├──requires──> TS-3 Protocol assertions
                       │
                       ├──requires──> TS-7 Score matrix retained
                       │                   │
                       │                   ├──enables──> TS-8 CMC curve
                       │                   ├──enables──> D-1  Resolution-stratified results
                       │                   ├──enables──> D-3  Distractor ablation
                       │                   ├──enables──> D-7  Failure-case gallery
                       │                   ├──enables──> D-11 Feature-norm/quality plot
                       │                   └──enables──> D-12 mAP
                       │
                       └──requires──> TS-4 Zero-shot baseline (VALIDATES the harness)
                                          │
                                          ├──enables──> D-6  Backbone-scale sweep
                                          ├──enables──> D-2  SR-hurts replication
                                          └──required-by──> D-4 LoRA arm
                                                                │
                                                                ├──requires──> TS-10 Checkpoint/resume
                                                                ├──enables──> D-5  LoRA vs full FT
                                                                └──enables──> D-8  Seed variance

D-9 Verified leaderboard ──required-by──> TS-11 Gap analysis ──required-by──> TS-12 Notebook

AF-1 SR front-end ──conflicts──> TS-4 (breaks comparability with published zero-shot numbers)
AF-5 Custom alignment ──conflicts──> TS-4 (same reason)
AF-9 Test-set selection ──conflicts──> TS-9 (reproducibility) and TS-11 (honesty)
```

### Dependency notes

- **TS-4 validates TS-2.** This is the load-bearing dependency of the whole project. The zero-shot baseline is not just a result — it is the **unit test for the evaluation harness**. If AdaFace IR101/WebFace4M does not land near 72.02, something in the harness is wrong and every later number is garbage. Build TS-2 → TS-4 before anything else, and treat the match as a gate.
- **TS-7 must be designed in, not retrofitted.** Six of the twelve differentiators are near-free *if* the score matrix is kept, and each costs a full re-run of the 157K-image evaluation if not. Decide the chunked-storage format on day one.
- **D-4 requires TS-4 to be meaningful.** A LoRA number with no zero-shot reference point measures nothing. And per §2.1b, the LoRA arm may well come out *below* baseline on a scaled-down free-tier budget — which is a fine, reportable result, but only if the baseline exists.
- **TS-1 is a hard gate with real failure probability.** PROJECT.md already flags the QMUL DUA risk. Note that the official site advertises a direct 148 MB download (Google Drive / Baidu), while AdaFace's docs mention a form for pre-aligned images — so there may be two access paths of differing friction. Resolve this in the first session; the SCface/QMUL-SurvFace fallback decision must happen before any modelling work.
- **D-2 conflicts with the pipeline by design.** The SR arm must be a *separate branch* off TS-4, never the default path, or it silently contaminates the headline number (AF-1).
- **AF-9 is a process constraint, not a feature.** Enforce it by making the test evaluation a distinct script that is run once and whose output is committed with a timestamp.

---

## 5. MVP Definition

### Launch With (v1) — the credible minimum

Target: **one honest, reproducible, correctly-measured number** plus the plot that contextualises it.

- [ ] TS-1 Dataset acquired, hashed, counts printed — *gate; do first*
- [ ] TS-2 Official `.mat` protocol harness, gallery = match ∪ 153,428 distractors
- [ ] TS-3 Assertions on gallery size and train/test ID disjointness
- [ ] TS-4 Zero-shot baseline reproducing a published number (**AdaFace IR101/WebFace4M → expect ≈72.02 R1 / 74.52 R5**) — *harness gate*
- [ ] TS-5 Rank-1 / 5 / 10 / 20 reported together
- [ ] TS-6 Regime + training-data columns on every table
- [ ] TS-7 Score matrix retained (chunked)
- [ ] TS-8 CMC curve
- [ ] TS-9 Pinned deps, fixed seeds, one-command re-run
- [ ] TS-11 Gap analysis against D-9's verified table
- [ ] TS-12 Annotated notebook
- [ ] TS-13 License note
- [ ] D-9 Verified leaderboard table with provenance flags

**This v1 involves zero model training and is fully free-tier feasible.** It also already clears the project's stated bar: a reproducible Rank-1/Rank-20 on the official protocol with an honest account of the gap to SOTA.

### Add After the Baseline Holds (v1.x)

Trigger: TS-4 reproduces the published number within ~0.5 pts.

- [ ] D-1 Resolution-stratified Rank-1 — *highest value per hour in the entire document*
- [ ] D-3 Distractor-count ablation
- [ ] D-6 Backbone-scale sweep (IR18 66.07 → IR50 → IR101 72.02)
- [ ] D-12 mAP
- [ ] D-7 Failure-case gallery
- [ ] D-10 Protocol-pitfalls writeup section
- [ ] TS-10 Checkpoint/resume scaffolding — *build before, not during, the first training run*

### Add If Time Remains (v2)

- [ ] D-4 LoRA adaptation arm (Protocol 1) — *the one training arm worth doing*
- [ ] D-5 LoRA vs full fine-tune head-to-head (replicating 75.37 vs 71.32)
- [ ] D-2 Modern-SR-hurts replication
- [ ] D-11 Feature-norm vs quality plot
- [ ] D-8 Seed variance on training arms

### Explicitly Never

Everything in §3.3. Re-read AF-6, AF-8, AF-14 whenever the project feels "not impressive enough" — that feeling is the exact trigger for the three biggest time sinks.

---

## 6. Prioritisation Matrix

| Item | Reviewer value | Cost | Free-tier | Priority |
|------|---------------|------|-----------|----------|
| TS-2 Protocol harness | HIGH | MEDIUM | ✅ | **P1** |
| TS-4 Zero-shot baseline | HIGH | LOW | ✅ | **P1** |
| TS-3 Protocol assertions | HIGH | LOW | ✅ | **P1** |
| TS-7 Score matrix retained | HIGH (unlocks 6 items) | LOW | ✅ | **P1** |
| TS-9 Reproducibility rig | HIGH | LOW | ✅ | **P1** |
| TS-8 CMC curve | MEDIUM | LOW | ✅ | **P1** |
| D-9 Verified leaderboard | HIGH | LOW | ✅ | **P1** |
| TS-11 Gap analysis | HIGH | LOW | ✅ | **P1** |
| TS-12 Annotated notebook | HIGH | MEDIUM | ✅ | **P1** |
| TS-13 License note | MEDIUM | LOW | ✅ | **P1** |
| D-1 Resolution-stratified | HIGH | LOW | ✅ | **P1** |
| D-3 Distractor ablation | HIGH | LOW | ✅ | **P2** |
| D-10 Pitfalls writeup | HIGH | LOW | ✅ | **P2** |
| D-6 Backbone sweep | MEDIUM | LOW | ✅ | **P2** |
| D-7 Failure gallery | MEDIUM | MEDIUM | ✅ | **P2** |
| D-12 mAP | MEDIUM | LOW | ✅ | **P2** |
| TS-10 Checkpoint/resume | HIGH *if training* | MEDIUM | ✅ | **P2** |
| D-4 LoRA arm | HIGH | MEDIUM | ⚠️ | **P2** |
| D-5 LoRA vs full FT | HIGH | MEDIUM | ⚠️ | **P3** |
| D-2 SR replication | MEDIUM | MEDIUM | ✅ | **P3** |
| D-11 Feature-norm plot | MEDIUM | LOW | ✅ | **P3** |
| D-8 Seed variance | MEDIUM | HIGH (3×) | ⚠️ | **P3** |
| AF-15 Distillation arm | LOW | VERY HIGH | ❌ | **Never** |
| AF-8 SOTA chase | LOW | INFEASIBLE | ❌ | **Never** |
| AF-6 Web demo | ZERO | HIGH | ✅ | **Never** |

---

## 7. Reference Repository Analysis

What the credible repos in this space actually ship — and what to borrow.

| Capability | **CVLface** (MSU CVLab) | **AdaFace** | **PETALface** | **This project** |
|---|---|---|---|---|
| License | MIT | MIT | see repo | MIT code; data restricted (TS-13) |
| TinyFace eval built in | ✅ R1 + R5 | ✅ `validate_tinyface.py` + `tinyface_helper.py`, `ranks=[1,5,20]` | ✅ Protocol 1 | Adapt AdaFace's helper; extend rank list |
| Pretrained zoo | 13+ models on HF Hub with published TinyFace R1/R5 | IR50/IR101 × MS1MV2/WF4M/WF12M | Swin-B/ViT-B/R50 LoRA | Consume CVLface zoo — no training for v1 |
| Eval hardware | **Single GPU sufficient** | Single GPU | 8× A5000 for training | ✅ this is the opening |
| Train hardware | Multi-GPU (docs show 7) | Multi-GPU | 8× A5000, 40 epochs | ❌ do not attempt |
| Other benchmarks | LFW, CPFLW, CFP-FP, CALFW, AgeDB, IJB-B, IJB-C, TinyFace | IJB-B/C/S, TinyFace | LR suite | **TinyFace only** (AF-11) |
| Ranks reported | R1, R5 | R1, R5, R20 | R1, R5, R10 | R1, R5, R10, R20 + mAP |
| CMC curve | ✗ | ✗ | ✗ | ✅ **differentiator** |
| Resolution-stratified | ✗ | ✗ | ✗ | ✅ **differentiator** |
| Distractor ablation | ✗ | ✗ | ✗ | ✅ **differentiator** |
| Regime labelled on results | ✗ (implicit zero-shot) | ✗ | ✅ ("Protocol 1") | ✅ **differentiator** |

**Key read:** CVLface is MIT-licensed, single-GPU for evaluation, ships TinyFace eval, and publishes per-model TinyFace R1/R5 — it is simultaneously the tooling, the baseline, and the ground truth for the reproduction check. Build v1 on it.

**Equally key read:** none of these repos ship a CMC curve, resolution-stratified results, or a distractor ablation. The differentiation available to this project is not in the model — it is in the **analysis the field routinely skips**. That is a small, cheap, achievable gap, and it is exactly where a rigour-first portfolio project should aim.

---

## 8. Confidence & Gaps

| Claim area | Confidence | Basis |
|---|---|---|
| Dataset size / ID counts / distractor count | HIGH | Official site + paper + multiple independent third-party agreement |
| 2,570/2,569 train/test ID split | HIGH | Cheng et al. paper HTML, corroborated by a second source |
| Exact probe / gallery-match counts | **LOW** | Sources conflict — **must read from the `.mat` files** |
| Closed-set vs open-set characterisation | MEDIUM | Resolved via reference implementation (`DIR_FAR` at FAR=1), but sources genuinely conflict in wording |
| Cheng et al. table numbers (CSRI 44.8, SR degradation, 2018 backbones) | MEDIUM-HIGH | Extracted from paper HTML with full Rank-1/20/50/mAP columns |
| AdaFace TinyFace numbers | MEDIUM-HIGH | Official GitHub README + CVLface zoo + paper table — three sources, mutually consistent |
| Modern leaderboard (CosFace/ArcFace/AdaFace × backbones, KP-RPE, PETALface, FaceMoE) | MEDIUM | Single comparison table (FaceMoE 2026); KP-RPE and PETALface independently corroborated at their own papers |
| PETALface ablation (72.74 / 71.32 / 75.37 / 75.72) and 8× A5000 compute | MEDIUM-HIGH | Paper HTML directly |
| A-SKD distillation numbers | MEDIUM | Paper HTML directly |
| **TransFace 62.77** | **LOW** | Secondary sources only; could not verify at primary. **Flag or omit** |
| CVLface capabilities / license / single-GPU eval | MEDIUM-HIGH | Official repo README |

### Open questions for later phases

1. **Exact probe/gallery counts** — resolve from the distributed `.mat` files (blocked on TS-1).
2. **Which TinyFace release/alignment** the published zero-shot numbers assume — pre-aligned vs raw materially affects whether 72.02 is reproducible. Check the AdaFace `validation_lq/README.md` alignment instructions during TS-2.
3. **Whether the qmul-tinyface.github.io direct download supersedes the DUA process** — the site advertises a 148 MB direct link with no license text visible, which may de-risk TS-1 considerably. Verify before triggering the fallback-dataset decision.
4. **Realistic LoRA-on-T4 budget** — PETALface used 8×A5000 for 40 epochs; the scaled-down single-T4 equivalent (rank, epochs, subset) needs a spike before D-4 is committed to a phase.
5. **Whether `DIR_FAR` at FAR<1** is worth reporting — would let the project genuinely claim an open-set result, but needs care.

---

## Sources

Primary (paper HTML / official repos — verified during this research):

- Cheng, Zhu, Gong, *Low-Resolution Face Recognition*, ACCV 2018 — [arXiv:1811.08965](https://arxiv.org/abs/1811.08965), [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/1811.08965), [QMUL PDF](http://www.eecs.qmul.ac.uk/~sgg/papers/ChengEtAl_ACCV2018.pdf) — protocol, CSRI 44.8, SR degradation table
- [QMUL-TinyFace official site](https://qmul-tinyface.github.io/) — dataset facts, download
- Kim et al., *AdaFace: Quality Adaptive Margin for Face Recognition*, CVPR 2022 — [arXiv:2204.00964](https://arxiv.org/abs/2204.00964), [GitHub (MIT)](https://github.com/mk-minchul/AdaFace), [`tinyface_helper.py`](https://raw.githubusercontent.com/mk-minchul/AdaFace/master/validation_lq/tinyface_helper.py) — reference eval implementation, `ranks=[1,5,20]`, zero-shot regime
- [CVLface toolkit (MIT)](https://github.com/mk-minchul/CVLface) and [model card](https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface4m) — model zoo with TinyFace R1/R5, single-GPU eval
- Narayan et al., *PETALface: Parameter Efficient Transfer Learning for Low-resolution Face Recognition*, WACV 2025 Oral — [arXiv:2412.07771](https://arxiv.org/abs/2412.07771), [HTML](https://arxiv.org/html/2412.07771v1), [GitHub](https://github.com/Kartik-3004/PETALface) — Protocol 1 definition, LoRA ablations, 8×A5000 compute
- Shin et al., *Teaching Where to Look: Attention Similarity KD for LRFR*, ECCV 2022 — [arXiv:2209.14498](https://arxiv.org/abs/2209.14498), [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2209.14498) — distillation TinyFace numbers
- Kim et al., *KeyPoint Relative Position Encoding for Face Recognition*, CVPR 2024 — [arXiv:2403.14852](https://arxiv.org/pdf/2403.14852), [CVPR PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Kim_KeyPoint_Relative_Position_Encoding_for_Face_Recognition_CVPR_2024_paper.pdf)

Secondary (comparison tables / supporting):

- *FaceMoE: Mixture of Experts for Low-Resolution Face Recognition* — [arXiv:2606.32040](https://arxiv.org/html/2606.32040) — the 2026 leaderboard comparison table
- Shin et al., *Enhancing Low-resolution Face Recognition with Feature Similarity KD* — [arXiv:2303.04681](https://arxiv.org/abs/2303.04681), [GitHub](https://github.com/gist-ailab/teaching-where-to-look)
- *Dive into the Resolution Augmentations and Metrics in LRFR: A Plain yet Effective New Baseline* — [arXiv:2302.05621](https://arxiv.org/abs/2302.05621)
- Dan et al., *TransFace / TransFace++* — [arXiv:2308.10133](https://arxiv.org/abs/2308.10133) — ⚠️ TinyFace number unverified at primary source
- [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo) — alternative pretrained backbones

---
*Feature research for: native low-resolution face recognition (TinyFace/QMUL benchmark family)*
*Researched: 2026-07-30*
