# Pitfalls Research

**Domain:** Low-resolution face recognition (native LR imagery — TinyFace / QMUL benchmark family), 1:N identification
**Researched:** 2026-07-30
**Confidence:** MEDIUM (protocol facts traced to the primary TinyFace paper and the de-facto reference evaluation code; recent leaderboard numbers cross-checked across four papers)

---

## Read This First: The Three Numbers That Reframe The Project

Before any pitfall, three findings from the literature change what "success" and "failure" mean here.

**1. The zero-training baseline is already near SOTA.** AdaFace IR-101 pretrained on WebFace4M, evaluated on TinyFace **off the shelf with no TinyFace training at all**, scores **Rank-1 72.02 / Rank-5 74.52** ([AdaFace repo results table](https://github.com/mk-minchul/AdaFace)). Current claimed SOTA is **76.18** ([FaceMoE](https://arxiv.org/html/2606.32040)). The entire research frontier of the last several years occupies a ~4-point band above a model you can download and run in an afternoon.

**2. Naive fine-tuning makes it worse, and this is published.** PETALface (WACV 2025 Oral) reports pretrained ArcFace Swin-B/WebFace4M at **73.31** Rank-1, and the *same model after full fine-tuning on the TinyFace training set* at **71.11** — a 2.2-point regression. Their words: *"Full fine-tuning of pre-trained face recognition models does not lead to performance improvement; instead, we observe a performance decrease from 73.31 to 71.11."* ([PETALface, arXiv 2412.07771](https://arxiv.org/abs/2412.07771)). FaceMoE independently confirms: *"Finetuning pretrained models such as CosFace and ArcFace on TinyFace leads to a drop in performance not only on the LR dataset but also on the mixed-quality and HR datasets."*

**3. Published TinyFace numbers are not mutually comparable.** The same nominal method, AdaFace, appears in the literature at **71.38**, **72.02**, **73.49**, and **74.40** Rank-1 — different backbones, different training data, and *different gallery construction*. The Recognizability Embedding Enhancement paper ([arXiv 2304.10066](https://ar5iv.labs.arxiv.org/html/2304.10066)) reports both columns side by side: their method scores **73.06 with distractors** and **77.22 without distractors**; their AdaFace reproduction scores **71.38 / 75.67**. A ~4-point swing purely from whether 153,428 distractors are in the gallery.

**Consequence for the roadmap.** The most valuable and most honest deliverable is not a fine-tuned model — it is a **correctly-executed protocol** with an off-the-shelf zero-training reference point, plus an honest measurement of whether adaptation helped. Given finding #2, "adaptation did not help, and here is the evidence and the published corroboration" is a *successful* outcome, not a failed one. The roadmap should be structured so that the project ships a defensible number before it ships any training.

---

## Critical Pitfalls

### Pitfall 1: Reporting a distractor-free number as a TinyFace result

**What goes wrong:**
You build the gallery from `Testing_Set/Gallery_Match` only (4,443 images) and forget or deliberately skip `Gallery_Distractor` (153,428 images). Rank-1 comes out around **75–77** instead of **71–73**. The number looks great, sits comfortably among recent papers, and is silently non-comparable to every result you will cite it against.

**Why it happens:**
The distractor set is ~97% of the gallery by count and ~35× the size of the rest of the test data. It is slow to embed, it dominates memory, and it makes your score go *down*. Every incentive points toward dropping it. It is also genuinely easy to omit: the match gallery and distractor gallery are separate directories, and a naive `gallery = load(Gallery_Match)` is the obvious first implementation. Compounding this, the literature is inconsistent — REE explicitly reports both columns, and at least one recent paper's TinyFace section does not mention distractors at all.

**How to avoid:**
Follow the reference implementation exactly. In [AdaFace `tinyface_helper.py`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/tinyface_helper.py) the gallery is the *concatenation*:

```python
self.indices_gallery = np.concatenate([self.indices_match, self.indices_distractor])
self.labels_gallery  = np.concatenate([self.labels_match, self.labels_distractor])  # distractors labelled -100
```

Hard-assert the shape before scoring:

```python
assert len(indices_probe)      == 3728,   f"probe {len(indices_probe)}"
assert len(indices_match)      == 4443,   f"match {len(indices_match)}"
assert len(indices_distractor) == 153428, f"distractor {len(indices_distractor)}"
assert score_mat.shape == (3728, 157871)
```

Report the score matrix shape in the notebook next to the accuracy. Always. If you additionally want the distractor-free number for analysis, report it as a clearly-labelled second row, never as *the* result.

**Warning signs:**
- Score matrix has fewer than ~157,871 gallery columns.
- Evaluation finishes in under a minute on a T4 — embedding 158k images cannot be that fast.
- Your Rank-1 lands above 75 with an off-the-shelf backbone and no training. That is not a good result; that is a missing distractor set.
- Peak RAM during scoring is small. A float32 `3728 × 157871` score matrix is ~2.35 GB — if you never came near that, you did not build the full gallery.

**Phase to address:** Evaluation harness phase — must be built and asserted *before* any model work.

---

### Pitfall 2: "Closed-set" vs "open-set" terminology confusion producing the wrong metric

**What goes wrong:**
The original TinyFace paper describes its protocol as **open-set** (MegaFace-style, distractors of unknown identity in the gallery). Papers With Code labels the standard leaderboard `face-recognition-closed-set-on-tinyface`. The reference code computes closed-set CMC. A developer reading these three sources concludes the community is confused, picks one interpretation, and computes a metric nobody else is computing — most likely a thresholded DIR@FAR, which will be dramatically lower than everyone's published Rank-1, or a genuinely closed-set CMC on a distractor-free gallery, which will be higher.

**Why it happens:**
Both words are correct about different things and nobody says so. The *gallery* is open-set in composition (contains unknown identities). The *metric* is closed-set in computation (pure CMC, no rejection threshold, every probe is assumed to have a mate). The reference `DIR_FAR()` function makes this explicit and its own docstring names the switch:

```
FARs: false alarm rates, if 1.0, closed-set identification (CMC)
```

and inside:

```python
if len(FARs) == 1 and FARs[0] >= 1.0:
    thresholds = [np.min(score_mat) - 1e-10]   # threshold accepts everything
    openset = False
...
DIRs[i,j] = success_retrieval.astype(np.float32).mean()   # plain CMC
```

**How to avoid:**
Write the operative definition down in the notebook and implement exactly it:

> **TinyFace Rank-N** = fraction of the 3,728 mated probes whose top-N ranked gallery entries, over a gallery of 4,443 mates **plus** 153,428 distractors, contain at least one image of the probe's identity. No score threshold is applied. Distractors can never be a correct match.

Use the reference `DIR_FAR(score_mat, label_mat, ranks=[1,5,20])` with default `FARs=[1.0]` rather than writing your own. If you want a genuinely open-set number as *extra* analysis, report it separately as DIR@FAR=1% and never as "Rank-1".

**Warning signs:**
- Your Rank-1 is in the 30s–50s with a strong modern backbone → you are almost certainly applying a rejection threshold.
- Your code contains a threshold, a rejection rule, or an "unknown" class anywhere in the Rank-N path.
- You cannot state in one sentence whether a probe with a below-threshold top-1 score counts as a failure. (Under the standard protocol: there is no threshold, so it does not arise.)

**Phase to address:** Evaluation harness phase.

---

### Pitfall 3: Silently dropped probes inflating the mean

**What goes wrong:**
The reference metric averages only over probes that have at least one mate in the gallery:

```python
match_indices = label_mat.any(axis=1)
score_mat_m   = score_mat[match_indices, :]
...
DIRs[i,j] = success_retrieval.astype(np.float32).mean()
```

If your gallery construction is broken — wrong label parsing, missing gallery images, alignment failures dropping files — probes lose their mates, get classified as "non-mate", and are **excluded from the denominator**. The remaining probes are, on average, the ones whose identities are well-represented in the gallery. Accuracy goes **up**. Nothing errors. Nothing warns. This is the single most dangerous failure mode in the whole project because it fails in the direction of a better-looking number.

**Why it happens:**
The exclusion is deliberate and correct behaviour for the general open-set case, but on TinyFace every probe should have a mate, so the exclusion path should never trigger. The code prints the counts but does not assert them, and the print scrolls past in a notebook.

**How to avoid:**
Turn the reference code's diagnostic print into a hard assertion. The code already emits exactly what you need:

```python
print('mate probes: %d, non mate probes: %d' % (score_mat_m.shape[0], score_mat_nm.shape[0]))
```

Replace with:

```python
n_mate, n_nonmate = score_mat_m.shape[0], score_mat_nm.shape[0]
assert n_nonmate == 0, f"{n_nonmate} probes have no gallery mate — gallery/label construction is broken"
assert n_mate == 3728, f"expected 3728 mated probes, got {n_mate}"
```

Additionally assert the identity sets match: `set(labels_probe) == set(labels_match)` and `len(set(labels_probe)) == 2569`.

> **Correction (2026-11-28, read from the real files):** the identity sets do *not* match. 2,563 identities have probes; Gallery_Match has those plus 6 gallery-only identities (2,569 total). The invariant that matters is `set(labels_probe) ⊆ set(labels_match)` (every probe mated), with the gallery-only count asserted exactly. See `lrfr/eval/protocol.py:TINYFACE_EXPECTED`.

**Warning signs:**
- "non mate probes" prints anything other than 0.
- Number of unique probe identities is not 2,569.
- Accuracy improves after you "fixed" a data-loading bug that reduced the number of images. Improvement from *removing data* is almost always this pitfall.
- Rank-1 rises when you change alignment settings by more than a point or two — check the probe count before celebrating.

**Phase to address:** Evaluation harness phase. This assertion is non-negotiable and should be in the harness from the first commit.

---

### Pitfall 4: Basename collision silently mismapping features to identities

**What goes wrong:**
The reference harness embeds *every* image under the aligned directory in one pass, then indexes into that feature array by filename stem:

```python
index_dict = {}
for i, image_path in enumerate(self.image_paths):
    index_dict[self.get_key(image_path)] = i     # key = basename without extension
```

Any two files sharing a basename — e.g. the Training_Set extracted into the same tree as Testing_Set, or a re-run that left both an old and a new aligned directory in place — silently overwrite each other in `index_dict`. Some probes then get the *wrong* embedding. Results become noise-corrupted in an unpredictable direction, and there is no error.

**Why it happens:**
Dictionary assignment overwrites without complaint, and `get_all_files` recursively walks whatever is under the root. Extracting the TinyFace archive "somewhere convenient" is enough to trigger it.

**How to avoid:**

```python
keys = [get_key(p) for p in image_paths]
assert len(set(keys)) == len(keys), (
    f"{len(keys) - len(set(keys))} duplicate basenames — aligned tree is contaminated"
)
```

Also assert the aligned tree contains exactly the three test directories and no training data:

```python
assert set(os.listdir(aligned_root)) == {'Probe', 'Gallery_Match', 'Gallery_Distractor'}
```

Keep the training set in a physically separate directory tree from the evaluation tree, always.

**Warning signs:**
- `len(image_paths)` is not 161,599 (3,728 + 4,443 + 153,428).
- Results shift between runs on the same checkpoint with no code change.
- Rank-1 is oddly *low* for a known-good pretrained model (e.g. AdaFace IR-101/WebFace4M coming in at 60 instead of ~72).

**Phase to address:** Evaluation harness phase.

---

### Pitfall 5: Model selection on the test protocol, reported as the test result

**What goes wrong:**
TinyFace ships **no validation split**. There is a 2,570-identity training set and a 2,569-identity test set, and that is all. So the natural workflow — train, run the eval protocol, adjust something, run it again, keep the best — uses the test set as a validation set. After N such iterations the reported number is a maximum over N noisy evaluations, not an unbiased estimate. This is a real and common contamination, and it is invisible in the final artifact.

**Why it happens:**
There is nothing else to look at. The protocol is the only signal available, running it is cheap once cached, and the feedback loop is irresistible. Nobody sets out to do this; it happens one "let me just check" at a time.

**How to avoid:**
Carve a validation split out of the **training** identities before any training begins, and freeze it:

- Split the 2,570 training identities into ~2,050 fit / ~520 val, identity-disjoint.
- Build a *mini-protocol* over the val identities in the same shape as the real one: probe/gallery split of the labelled val images, and borrow a fixed random subsample of the official distractors (e.g. 20,000) as the val distractor pool — sampled once with a fixed seed, saved to a manifest file, never resampled.
- Commit the val manifest to git. Never regenerate it.
- Do **all** model selection, hyperparameter tuning, and checkpoint picking on the val mini-protocol.

Then enforce a **test budget**: pre-declare the number of times the official test protocol may be run (recommend ≤ 3 — one zero-training baseline, one adapted model, one final), log every run to an append-only file with timestamp, git SHA, config hash, and result, and publish that log in the notebook. A visible run-count log is what makes the honesty claim verifiable rather than asserted.

**Warning signs:**
- Your `tinyface_result/` directory has more result CSVs than your declared budget.
- You can recall your test Rank-1 from memory to two decimals — you have looked at it too often.
- Any config change was motivated by a test-set number.
- You find yourself writing "the best checkpoint" without saying which metric on which split chose it.

**Phase to address:** Evaluation harness phase (build the val mini-protocol and the run log alongside the real protocol, before training). Enforced through the training and adaptation phases.

---

### Pitfall 6: Identity leakage via the pretrained backbone

**What goes wrong:**
Your headline claim will be "this model was never trained on TinyFace test identities." That claim is only true of *your* fine-tuning. The pretrained backbone was trained on MS1MV2 / WebFace4M / WebFace12M — web-scraped celebrity data. TinyFace was itself assembled from web imagery. Overlap is plausible and unmeasured.

**Why it happens:**
Nobody checks, because checking is expensive and the field's convention is to treat pretraining corpora as given. But the risk is documented: [Identity Overlap Between Face Recognition Train/Test Data (arXiv 2405.09403)](https://arxiv.org/pdf/2405.09403) found substantial identity *and image* overlap between MS1MV2 and the LFW family, and standard practice in the field is explicit de-overlap (696 identities removed from CASIA-WebFace, 14,718 from MS1M-v1c).

**How to avoid:**
You cannot resolve this on free-tier compute, and you should not pretend to. Handle it by **scoping the claim precisely**:

> "Identity-disjointness is guaranteed by the TinyFace protocol between its own train and test splits (2,570 vs 2,569 identities). It is *not* guaranteed between the test identities and the pretraining corpus of the backbone (WebFace4M), which we did not audit. This is a limitation shared with all published TinyFace results using large-scale pretrained backbones, and it is one reason the ~72% off-the-shelf baseline should not be read as pure generalization."

That paragraph, in the notebook, converts an unexamined liability into a demonstration of methodological awareness — which is the actual portfolio value.

**Warning signs:**
- Your writeup contains an unqualified "the model has never seen these identities."
- You are comparing an MS1MV2-pretrained model to a WebFace12M-pretrained one and attributing the difference purely to data scale (68.21 vs 72.29 in the AdaFace table) without noting overlap as a confound.

**Phase to address:** Baseline phase (state the limitation when the first number lands); restated in the writeup phase.

---

### Pitfall 7: The super-resolution front-end trap

**What goes wrong:**
SR looks like the obvious solution — the faces are 20×16, the recognizer wants 112×112, so upscale them properly. You spend a week wiring in an SR model, the outputs look dramatically better to your eye, and recognition accuracy goes **down**.

**Why it happens:**
Perceptual quality and identity preservation are different objectives and they are in tension. The TinyFace paper measured this directly and states flatly: **"All SR methods degrade the performance of a deep learning FR model."** Their Table 5 numbers:

| Pipeline | Rank-1 |
|---|---|
| VggFace, no SR | 30.4 |
| VDSR → VggFace | 28.8 |
| CentreFace, no SR | 32.1 |
| SRCNN → CentreFace | 28.8 |

Their explanation: *"artifacts and noise introduced in super-resolution are likely to hurt the FR model generalisation."* The mechanism generalizes and is corroborated in the face-hallucination and person-ReID literature: under heavy degradation the identity cues are genuinely gone, the inverse problem is underdetermined, and a GAN or perceptual-loss model resolves the ambiguity by **hallucinating** a plausible face. Plausible is not correct. The hallucinated detail is confidently wrong and introduces semantically misleading cues that the recognizer then keys on. This is worse than blur, because blur at least leaves the recognizer uncertain.

There is a second, sharper trap: SR models are trained on **bicubically down-sampled** data. TinyFace is **native LR**. So an off-the-shelf SR model applied to TinyFace is simultaneously (a) solving the wrong inverse problem and (b) operating outside its training distribution. See Pitfall 8.

**How to avoid — the correct framing if you want to test SR anyway:**
Do test it. A rigorously-measured negative result is exactly the deliverable this project's core value calls for, and it is more interesting than a mediocre positive one. But frame it as a controlled ablation, not as an approach:

1. **Establish the no-SR baseline first**, on the frozen protocol, with the exact same backbone and preprocessing. This is the control. Without it the SR result means nothing.
2. **Hold everything else constant.** Same backbone, same alignment, same normalization, same eval code. The only delta is the SR stage.
3. **Report perceptual and identity metrics side by side.** Something like PSNR/LPIPS on the upscaled crops next to Rank-1. The whole point is the divergence — showing perceptual quality up and Rank-1 down is the finding.
4. **Include a naive-upscale control arm.** Bicubic-to-112×112 is the third arm. Very often bicubic beats learned SR for recognition, and that comparison is the crisp version of the story.
5. **Pre-register the prediction.** Write in the notebook, before running: "the literature predicts SR will not help; we predict Rank-1 will drop or stay flat." Then report what happened. Pre-registration is what makes a negative result credible rather than an excuse.
6. **Budget it as one time-boxed experiment**, not as the project's approach.

**Warning signs:**
- The SR arm is on the critical path of the roadmap rather than in an ablation section.
- You are evaluating the SR stage by looking at the images.
- You are tuning the SR model to raise Rank-1 — that is model selection on the test protocol (Pitfall 5) wearing a costume.

**Phase to address:** Approach-comparison phase (decide SR is an ablation, not the approach). Executed in an explicitly-scoped ablation phase after the baseline exists.

---

### Pitfall 8: Tuning on synthetically down-sampled faces and expecting transfer

**What goes wrong:**
Native LR data is scarce and hard to get; HR face data is abundant. So you build your pipeline by bicubically down-sampling an HR dataset to ~20×16, tune until it works, then point it at TinyFace and lose a large chunk of accuracy for no visible reason.

**Why it happens:**
The synthetic setup is easier in every way and produces encouraging numbers. The TinyFace authors measured the gap directly: CentreFace scores **Rank-20 44.5 on native TinyFace vs 63.4 on synthetically down-sampled images** — an **18.9-point** optimistic bias — attributed to *"visual appearance distribution discrepancy between synthetic and native LR face images."*

Bicubic down-sampling is a clean, well-behaved, band-limiting operation. Real TinyFace degradation is JPEG blocking, chroma subsampling, motion blur, sensor noise, low-light grain, out-of-focus blur, extreme pose, occlusion, and non-integer rescaling by unknown camera and codec pipelines — compounded and unknown. The broader SR literature agrees: bicubic downscaling *changes* natural image statistics and *removes* artifacts, so models trained on it fail on real LR data.

**How to avoid:**
- If you need synthetic augmentation, use a **degradation pipeline**, not bicubic: random JPEG quality, Gaussian and motion blur, random resize with mixed interpolation kernels (nearest/bilinear/bicubic/area), noise injection, and — critically — random *ordering* of these operations. Real-world blind SR work (BSRGAN/Real-ESRGAN-style pipelines) exists precisely because bicubic is inadequate.
- **Never report a synthetic-LR number as a headline result.** It belongs in an ablation clearly labelled "synthetic LR, not comparable to TinyFace."
- Sanity-check by eye once: put a grid of real TinyFace crops next to your synthetic crops in the notebook. The difference is visually obvious and makes a good figure.
- Prefer real TinyFace training data (7,804 images / 2,570 identities) over synthetic, even though it is small.

**Warning signs:**
- Validation accuracy on your synthetic set is far above what any published method achieves on TinyFace.
- Your degradation function is a single `cv2.resize(..., INTER_CUBIC)`.
- The model works on synthetic LR and collapses on real LR — the classic signature.

**Phase to address:** Approach-comparison phase (rule out synthetic-only tuning); data-prep phase (degradation pipeline design if augmentation is used).

---

### Pitfall 9: Garbage alignment silently degrading everything

**What goes wrong:**
Modern recognition backbones expect a canonically-aligned 112×112 crop produced by a 5-point similarity transform. At 20×16 pixels, landmark detectors do not reliably find those 5 points. MTCNN detected only **479 of 700** faces on a real LR set of 15–32px faces — roughly a **32% failure rate**. Two failure modes follow, and the second is much worse:

- **Hard failure:** no detection, image dropped. Loud, and it corrupts the protocol (Pitfall 3).
- **Soft failure:** landmarks are returned but *wrong* — the transform rotates, over-scales, or off-centers the face. Nothing errors. Every downstream embedding is computed from a mis-canonicalized crop. Accuracy drops several points across the board with no diagnostic signal.

Soft failure is the dangerous one. ARoFace (ECCV 2024) quantified how brutal misalignment is *specifically* for low-quality faces: perturbing alignment caused **>50% TAR drop at FAR=1e-5** on IJB-B/IJB-C for low-quality samples, with ArcFace on IJB-C falling from **95.31 → 16.17**, while high-quality faces stayed robust under the same perturbation. Their framing: *"face detector accuracy diminishes with LQ inputs, leading to Face Alignment Error"* and *"FAE in LQ images is inevitable."* KP-RPE (CVPR 2024) exists for the same reason and is SOTA-class on TinyFace precisely because it makes the recognizer robust to unreliable landmarks.

**How to avoid:**
The strongest available mitigation is to **not do alignment yourself**. The AdaFace maintainers distribute a pre-aligned TinyFace via a [request form](https://forms.gle/Mz1LNrQwn1Bwjvo86), released explicitly "for encouraging reproducibility of research," using `aligned_pad_0.1_pad_high`. Every number in the AdaFace/PETALface/FaceMoE line is on that alignment. Using it removes an entire class of silent failure *and* makes your number comparable. This should be the default choice.

If you must align yourself:
- Log a per-image detection-confidence and landmark record; treat it as a first-class artifact.
- Assert output counts exactly (3,728 / 4,443 / 153,428). Any drop breaks the protocol — decide the fallback policy explicitly (recommended: on detector failure, fall back to a fixed center crop rather than dropping the image, so the protocol composition is preserved) and document it.
- **Visually audit a random sample of ~100 aligned crops in a grid.** Eyes are the only practical detector for soft alignment failure. Do this once, keep the figure in the notebook.
- Run the identical pipeline on a handful of HR faces as a control — if alignment looks wrong there too, it is a code bug, not a resolution problem.
- If you have the pre-aligned data as well, compare Rank-1 between your alignment and theirs. A gap of more than ~1 point means your alignment is the problem.

**Warning signs:**
- Aligned image count ≠ input count.
- Off-the-shelf AdaFace IR-101/WebFace4M scores materially below ~72 Rank-1 on your alignment. That model's expected value is known; a shortfall is your preprocessing, not the model.
- Sampled crops show faces off-center, rotated, or cropped through the chin/forehead.
- Alignment quality is never visually inspected at all — the most common version of this pitfall.

**Phase to address:** Data-prep phase. The visual audit is a hard gate before any evaluation number is trusted.

---

### Pitfall 10: Incomplete checkpoints — resumable in name only

**What goes wrong:**
You save `model.state_dict()` on a schedule, feel safe, get preempted at hour 9, and resume. Training does not blow up; it just quietly produces a different and usually worse trajectory than an uninterrupted run would have. Worse for this project: the run is **not reproducible**, because the result now depends on when Colab happened to kill you.

Specifically missing:
- **Optimizer state.** SGD momentum buffers / Adam first- and second-moment estimates reset to zero. The first few hundred steps after resume take effectively unconditioned steps.
- **LR scheduler state.** The scheduler restarts, so you re-run warmup or jump back up the cosine curve. With margin losses this is genuinely destabilizing.
- **AMP `GradScaler` state.** The loss scale resets to its initial value and re-converges via a sequence of skipped/overflowed steps.
- **RNG state** (Python, NumPy, torch CPU, torch CUDA) and **epoch/step/dataloader position.** Without these you re-see the same samples in the same order, or a different order than an unbroken run would have — either way, reproducibility is gone.

**Why it happens:**
`torch.save(model.state_dict(), path)` is what every tutorial shows, it is what people mean by "checkpointing," and the omission is invisible: nothing crashes and the loss curve looks plausible.

**How to avoid:**
Define one checkpoint schema at the start of the project and never deviate:

```python
ckpt = {
    'model':        model.state_dict(),
    'head':         margin_head.state_dict(),   # margin loss head has parameters — easy to forget
    'optimizer':    optimizer.state_dict(),
    'scheduler':    scheduler.state_dict(),
    'scaler':       scaler.state_dict(),        # torch.amp.GradScaler
    'epoch':        epoch,
    'global_step':  global_step,
    'rng': {
        'python': random.getstate(),
        'numpy':  np.random.get_state(),
        'torch':  torch.get_rng_state(),
        'cuda':   torch.cuda.get_rng_state_all(),
    },
    'config_hash':  cfg_hash,
    'git_sha':      git_sha,
    'best_val':     best_val_metric,
}
```

Then — and this is the part people skip — **test the resume path on day one**. Run 200 steps, kill the process, resume, run 200 more; compare against an uninterrupted 400-step run with the same seed. Losses should match to within float tolerance. If they do not, your resume is broken and you will find out now instead of in week three.

The **margin head is the sleeper**: ArcFace/AdaFace/CosFace heads own a learnable class-weight matrix. Saving only the backbone loses the classifier and produces a nonsense loss on resume.

**Warning signs:**
- Loss visibly jumps at a resume boundary. Plot loss against `global_step` with resume points marked — a discontinuity is unmistakable.
- Your checkpoint file is suspiciously small (optimizer state roughly doubles-to-triples model size for Adam).
- You cannot state the checkpoint's key set from memory.
- The resume path has never actually been exercised deliberately.

**Phase to address:** Training-infrastructure phase. Per PROJECT.md this must be designed in from the start, not retrofitted — that instinct is correct and this is the concrete content of it.

---

### Pitfall 11: Checkpoints lost to Colab/Drive storage failure

**What goes wrong:**
Colab's local disk is ephemeral. Free tier gives ~12h maximum runtime with a ~90-minute idle disconnect. If checkpoints go to `/content/` they vanish with the VM. If they go to a mounted Drive, `drive.mount()` timeouts are a recurring, documented problem ([colabtools #1538](https://github.com/googlecolab/colabtools/issues/1538), [#1542](https://github.com/googlecolab/colabtools/issues/1542)) that gets worse as Drive accumulates files, and Drive operations can fail on quota. Additional sharp edges specific to Drive: writes are not atomic, so a session killed mid-`torch.save` leaves a truncated file that fails to load; and Drive's file-count behaviour degrades badly if you write a checkpoint every epoch for weeks.

**How to avoid:**
- Checkpoint to **local ephemeral disk first** (fast, reliable), then copy to Drive. Never `torch.save` directly to a mounted Drive path.
- **Write atomically:** save to `ckpt.tmp`, `os.replace()` to `ckpt.pt`. This makes truncated-file corruption structurally impossible.
- Keep **rolling `last.pt` + `best.pt` + one periodic archival copy**, not one file per epoch. Bounded file count.
- **Verify after copy:** reload the Drive copy and assert the key set and a checksum. A checkpoint you have never loaded is not a checkpoint.
- Checkpoint on a **wall-clock timer** (every 15–20 min), not per-epoch — epochs on 7,804 images are short but this decouples you from epoch length entirely.
- Mount Drive at session start and **fail fast** if the mount times out; do not begin a long run on an unmounted Drive.
- Prefer Kaggle for long single runs when possible (fixed weekly GPU quota, session persistence semantics differ), and keep the checkpoint format platform-neutral so you can move between Colab and Kaggle.

**Warning signs:**
- Any `torch.save` whose path starts with `/content/drive/`.
- No post-save verification load anywhere in the codebase.
- Checkpoint directory growing without bound.
- You have never had to actually recover from a preemption — meaning the recovery path is untested.

**Phase to address:** Training-infrastructure phase.

---

### Pitfall 12: Margin-loss training destabilized by small batches and a tiny identity set

**What goes wrong:**
You fine-tune with ArcFace/AdaFace on TinyFace's training split at batch size 32–64 (all a free T4 fits at 112×112 with an IR-101), and training either diverges, collapses to a degenerate solution, or converges to something worse than the model you started from.

**Why it happens — four distinct mechanisms, all present at once:**

1. **BatchNorm statistics degrade.** IR-50/IR-101 backbones are BN-heavy. At batch 32 the per-batch mean/variance estimates are noisy, and the running statistics used at eval time drift from the training-time behaviour. This alone can cost several points, and it is invisible in training loss (which uses batch statistics) while showing up in eval (which uses running statistics).
2. **Too few identities per batch.** Margin losses are classification losses over the full identity set. With 2,570 training identities and batch 32, a batch touches ~1% of classes. The angular geometry between class centers is updated extremely sparsely and noisily.
3. **Unidentifiable samples poison the gradient.** This is the LR-specific mechanism and it is the important one. AdaFace states it directly: *"These unidentifiable images are detrimental to the training procedure since a model will try to exploit other visual characteristics, such as clothing color or image resolution, to lower the training loss."* ArcFace/CosFace apply a **fixed** margin and — through the hard-example emphasis inherent in margin losses — push hardest on exactly the samples where identity information has been destroyed by degradation. On a 20×16 dataset, a large fraction of samples are in that category. AdaFace's entire contribution is de-emphasizing them via feature norm as a quality proxy.
4. **Head/dataset scale mismatch.** A head pretrained on 4M–12M identities being re-fit to 2,570 identities is a massive reduction. Reinitializing the head from scratch and training it against a pretrained backbone at a shared LR produces enormous early gradients into the backbone.

The end result is the documented finding in Pitfall header #2: full fine-tuning **degrades** TinyFace accuracy (73.31 → 71.11), and degrades HR performance too via catastrophic forgetting. PETALface attributes this to *"large gradient updates"* causing *"an abrupt deviation from pre-trained weights."*

**How to avoid:**
- **Prefer AdaFace over ArcFace/CosFace** for any LR fine-tuning. It is the loss designed for this exact failure and it is available in the AdaFace/CVLface repos.
- **Do not full fine-tune.** The published evidence says it loses. Use **LoRA** (75.64 vs 71.11 full fine-tune vs 73.31 frozen, per PETALface) or freeze the backbone and train a light adapter/head. LoRA also fits free-tier VRAM far better, so the compute constraint and the accuracy evidence point the same way — a rare alignment worth exploiting.
- **Gradient accumulation** to reach an effective batch of 256–512. Note this fixes the identity-coverage and gradient-noise problems but **not** BatchNorm — BN sees the micro-batch. If you full fine-tune a BN backbone anyway, freeze BN layers in eval mode (`m.eval()` on all `BatchNorm2d`), which is standard practice for small-batch fine-tuning and also protects the pretrained statistics.
- **Warmup and a low LR.** Linear warmup over the first several hundred steps; base LR 1–2 orders of magnitude below pretraining LR. Use a **separate, higher LR for a freshly-initialized head** than for the backbone.
- **Ramp the margin.** Start near m=0 and increase over warmup, mirroring the annealing strategy SphereFace needed to avoid early divergence.
- **Weight or cap per-identity sampling.** With 7,804 images over 2,570 identities (mean ~3), the distribution is skewed; cap images per identity per epoch or use a balanced sampler.

**Warning signs:**
- Loss goes to NaN, or plateaus at exactly `log(n_classes)` (the head has collapsed to uniform).
- Training loss falls steadily while val mini-protocol Rank-1 falls too — the model is exploiting non-identity cues (mechanism 3). This specific divergence is the LR-recognition tell.
- Gradient norm spikes in the first few hundred steps.
- Post-fine-tune Rank-1 is below the frozen-backbone baseline. Take this at face value; it is the *expected* result per the literature, not a bug to tune away.

**Phase to address:** Approach-comparison phase (choose LoRA/adapter over full fine-tune, AdaFace over ArcFace, on published evidence). Training phase (warmup, accumulation, BN freezing, margin ramp).

---

### Pitfall 13: A result that cannot be regenerated after the fact

**What goes wrong:**
Weeks later you have a number in a notebook and no way to reproduce it. Which checkpoint? Which alignment directory? Flip-test on or off? Which fusion method? Which library versions? For this project specifically, that is not an inconvenience — PROJECT.md states it is **project failure**.

**Why it happens:**
Notebooks are the worst possible medium for provenance: cells execute out of order, state persists invisibly across edits, and `pip install` in a Colab session pulls whatever is current that day. The evaluation script alone has several outcome-changing knobs that default silently:

```python
parser.add_argument('--use_flip_test',  default='True')
parser.add_argument('--fusion_method',  default='pre_norm_vector_add')
```

Flip-test augmentation and the choice among `average` / `norm_weighted_avg` / `pre_norm_vector_add` / `concat` each move the number. If your writeup does not name them, your number is not reproducible even by you.

**A concrete version-pinning landmine:** the reference `tinyface_helper.py` uses `np.object` and `np.bool`, both **removed in NumPy 1.24**. On a current Colab image the reference evaluation script raises `AttributeError` on import. You will patch it (correctly, to `object` and `bool`) — but this proves the point: the reference implementation only runs against a specific NumPy era, and an unpinned environment will break or silently drift.

**How to avoid:**
- **Pin everything**, and record it: `pip freeze > requirements.lock.txt` committed to the repo. Pin torch, torchvision, numpy, scipy, opencv, and the face-recognition library explicitly at the top of the notebook.
- Apply the full PyTorch [reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) recipe: `torch.manual_seed`, `random.seed`, `np.random.seed`; DataLoader `worker_init_fn` **and** `generator`; `torch.backends.cudnn.benchmark=False`; `torch.backends.cudnn.deterministic=True`; `torch.use_deterministic_algorithms(True)` (set `CUBLAS_WORKSPACE_CONFIG=:4096:8` if it demands it).
- **Know the limits and state them.** PyTorch explicitly does *not* guarantee reproducibility across releases, across platforms, or between CPU and GPU, even with identical seeds. So record the GPU model, driver, CUDA version, and torch version alongside the result. "Reproducible on a T4 with torch 2.x.y" is an honest claim; "reproducible" alone is not.
- **Emit a run manifest** next to every result: git SHA, config dict, seed, all eval flags (`use_flip_test`, `fusion_method`, alignment dir name), image counts, score-matrix shape, mate/non-mate probe counts, wall time, GPU model, and the resulting Rank-1/5/20. One JSON per evaluation run. This single artifact resolves most of this pitfall class and is trivially cheap.
- **Restart-and-run-all before publishing.** A notebook that has never been executed top-to-bottom in a fresh runtime is not reproducible; it is a transcript.
- Keep the pipeline in **`.py` modules imported by the notebook**, not in notebook cells. Cells are for narrative and figures. This makes the code diffable, testable, and immune to execution-order corruption.

**Warning signs:**
- No `requirements.lock.txt`.
- No seed set anywhere.
- The notebook has not been run end-to-end in a fresh runtime.
- You cannot answer "was flip-test on?" without reading code.
- Two runs of the *evaluation* (not training) give different numbers — evaluation is deterministic by construction, so any variation is a bug.

**Phase to address:** Project-setup phase (pinning, seeding, module structure). Evaluation-harness phase (run manifest). Writeup phase (restart-and-run-all gate).

---

### Pitfall 14: No zero-training reference point

**What goes wrong:**
You spend three of your few available weeks on data prep and training infrastructure, produce a fine-tuned model in week three, get 68% Rank-1, and have no idea whether that is good. Worse, you never learn that the off-the-shelf model you started from scored **72%** — meaning your entire training effort was negative-value, and you shipped a number *below* your own untrained baseline while presenting it as an achievement.

**Why it happens:**
"Establish the baseline first" is universally agreed and near-universally skipped, because building the model feels like the project and running someone else's checkpoint feels like not-work. On this project the temptation is amplified by the assumption that training must be where the value is.

**How to avoid:**
Make **"off-the-shelf AdaFace IR-101/WebFace4M evaluated on the official protocol"** an explicit, early, standalone roadmap phase with its own deliverable, ordered *before* any training work. It is achievable in a day or two once the data is aligned, it requires zero training compute, and it produces:

- A **known-answer test of your entire harness**. The expected value is published: **72.02 Rank-1 / 74.52 Rank-5**. If you reproduce it within ~1 point, your alignment, embedding, gallery construction, and metric are all verified simultaneously. This is the single highest-leverage correctness check available in the whole project, and it is only available *because* the baseline is a published model. It converts every evaluation pitfall above from "hope I got it right" into "verified against a known number."
- A **floor** that every subsequent result must be compared against.
- A **publishable result on its own** — a correctly-executed protocol with a verified number is already the core deliverable per PROJECT.md.
- **Insurance.** If everything else fails, the project still ships something honest and defensible.

**Warning signs:**
- The roadmap's first training phase precedes its first evaluation phase.
- Nobody has run the protocol end-to-end yet, in week two.
- You cannot state what a pretrained model scores on your harness.

**Phase to address:** This *is* a phase. Baseline phase, ordered immediately after data prep and evaluation harness, before any training.

---

### Pitfall 15: Score-chasing on inadequate compute

**What goes wrong:**
SOTA is 76.18. You have a T4 for 12h at a time. You spend the whole timeline chasing the last four points, ship nothing complete, and the portfolio artifact does not exist.

**Why it happens:**
The gap looks small in absolute terms. It is not: it represents Swin-B backbones, WebFace12M pretraining, mixture-of-experts routing, and multi-GPU training budgets. The 4-point band is where compute goes to die.

**How to avoid:**
- PROJECT.md already scopes "beating published SOTA" out. Enforce it with a **time box per experiment** (recommend ~1 GPU-week each for at most two adaptation experiments), decided in advance.
- Define success as **"protocol correctly executed + honest gap analysis,"** which is exactly what the Requirements list already says.
- Track the published SOTA table in the notebook from day one, so the gap is contextualized rather than discovered as disappointment at the end.
- Note the actual ceiling honestly: the gap from ~72 (free, no training) to ~76 (SOTA) is **4 points**, and the published evidence says naive fine-tuning moves you *down* 2 of them. A LoRA experiment recovering 2–3 points would be an excellent outcome for this compute budget; anything more is unlikely and should not be planned for.

**Warning signs:**
- Any roadmap phase named or motivated by a target accuracy number.
- Third consecutive tuning experiment with no writeup progress.
- The notebook deliverable has not been started by the timeline's midpoint.

**Phase to address:** Roadmap construction itself — phase ordering and time boxes.

---

### Pitfall 16: Not reporting negative results honestly

**What goes wrong:**
Fine-tuning underperforms the frozen baseline (the *expected* outcome per Pitfalls 12 and the header findings). Rather than reporting it, you quietly report only the fine-tuned number, or only the baseline, or you tune against the test protocol until fine-tuning "wins" (Pitfall 5). Every one of these directly violates the stated core value.

**Why it happens:**
Negative results feel like failure, especially in a portfolio artifact where the audience is imagined to want a big number.

**How to avoid:**
- **Pre-register predictions.** Before each experiment, write the expected outcome and the literature basis in the notebook. Then report what happened. This is the mechanism that makes honesty structurally easy rather than an act of will.
- Build the **results table with all arms** — frozen baseline, LoRA/adapter, full fine-tune, SR ablation, bicubic control — and populate it as results arrive. A table with a row already reserved for "full fine-tune" is much harder to quietly drop than a paragraph.
- **Cite the corroboration.** "Full fine-tuning reduced Rank-1 from X to Y, consistent with PETALface's reported 73.31 → 71.11 and FaceMoE's independent confirmation of the same effect" is a *stronger* portfolio statement than any positive number, because it demonstrates you predicted a counterintuitive result and measured it correctly.
- Report **Rank-1 and Rank-20** as required, and report the exact protocol variant. If you also computed a distractor-free number, show both and explain the gap.

**Warning signs:**
- The results table has one row.
- An experiment was run and its result is not in the writeup.
- The writeup contains no negative or null findings at all — statistically implausible over a multi-week project.

**Phase to address:** Every experimental phase (pre-registration); writeup phase (complete results table).

---

### Pitfall 17: Dataset access assumed rather than verified

**What goes wrong:**
The roadmap assumes a multi-day data-use-agreement wait, or assumes an instant download, and either assumption is wrong. Weeks are lost, or a fallback is adopted unnecessarily.

**What the evidence actually shows:**
The [QMUL-TinyFace page](https://qmul-tinyface.github.io/) offers the dataset and evaluation code as a direct download (~148 MB, Google Drive and Baidu Cloud), with a contact address for questions. This appears **less gated than PROJECT.md assumes** — the DUA friction is more characteristic of QMUL-SurvFace. The **pre-aligned** version used by the AdaFace line requires a short [Google Form](https://forms.gle/Mz1LNrQwn1Bwjvo86). Note the aligned data comes with an explicit condition: *"Do not re-distribute the aligned data."*

**How to avoid:**
- Make dataset acquisition a **day-one spike**, not a planning assumption. Attempt the actual download in the first session. The real risk is not gating — it is **link rot** on a 2018 Google Drive link.
- Submit the aligned-data form **in parallel** on day one; do not wait to discover you need it.
- Verify the archive on arrival: check the `Testing_Set` subdirectory structure, confirm `gallery_match_img_ID_pairs.mat` and `probe_img_ID_pairs.mat` load via `scipy.io.loadmat`, and count images (3,728 / 4,443 / 153,428).
- Keep the fallback gate real: SCFace and QMUL-SurvFace, with a pre-decided decision date.

**Warning signs:**
- End of week one with no data on disk.
- Download link 404s or the Drive quota is exceeded (common for popular research Drive links) — pivot to Baidu or email the maintainer immediately rather than retrying for days.
- `.mat` files missing from the archive — you have an unofficial mirror, not the official release. Do not proceed with a mirror of unknown provenance.

**Phase to address:** Data-acquisition phase, day one. Decision gate at end of week one.

---

### Pitfall 18: Research-only licensing colliding with a public portfolio repo

**What goes wrong:**
The portfolio value depends on the artifact being **public**. TinyFace and QMUL-SurvFace are research-licensed, and the redistributed aligned data carries an explicit no-redistribution condition. Publishing sample face images, the aligned data, or derived weights to a public GitHub repo risks a takedown, and — since these are images of real people who did not consent — raises a genuine ethics issue independent of the license. A takedown mid-job-search destroys the artifact at the worst moment.

**How to avoid:**
- **Never commit dataset images.** `.gitignore` the data directories on the first commit, before any data exists. Add a pre-commit hook that rejects image files over a size threshold.
- **Never commit the aligned data.** The redistribution prohibition is explicit.
- **Do not publish fine-tuned weights** trained on TinyFace without checking terms. Publishing evaluation *code*, *configs*, *the run manifests*, and *the numbers* is unambiguously fine and is what actually demonstrates competence.
- For notebook figures, prefer **non-identifying visuals**: score distributions, CMC curves, rank-position histograms, feature-norm-vs-quality scatter plots, embedding t-SNE. If a qualitative failure-case figure is genuinely needed, use **synthetically degraded public/self-portrait images** to illustrate the phenomenon rather than TinyFace crops.
- Include a short **Data & Ethics** section: dataset provenance, license terms, why images are not redistributed, and how to obtain the data to reproduce. This is a portfolio *asset* — it signals professional judgment that most candidate projects lack.

**Warning signs:**
- Face images visible in `git status` at any point.
- A `data/` directory tracked by git.
- Notebook outputs (which git stores inline as base64) containing rendered face crops. **Strip notebook outputs before committing, or clear the specific image cells** — this is the most common way dataset images leak into a public repo, because `.gitignore` does not protect against it.

**Phase to address:** Project-setup phase (`.gitignore`, hooks, output-stripping policy — before data arrives). Writeup phase (figure selection, ethics section).

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|---|---|---|---|
| Skip the distractor set during development | Eval runs in seconds instead of ~20 min | Numbers non-comparable; near-certain to leak into the final report | Only with a hard-coded `DEV_MODE` flag that stamps `NOT_COMPARABLE` on every output |
| Align faces yourself instead of requesting pre-aligned data | No form, no wait | Silent soft-misalignment costing unknown points; results not comparable to the AdaFace/PETALface line | Only if the form request fails, and only with the visual audit + the ~72 Rank-1 known-answer check |
| Save only `model.state_dict()` | Two lines, small files | Non-reproducible resumes; a preemption silently changes your result | Never — the resume path is the normal case here, not an edge case |
| Pipeline code lives in notebook cells | Fast iteration | Execution-order corruption; undiffable; unreproducible | Exploration only; migrate to `.py` before the first reported number |
| Unpinned `pip install` in Colab | Nothing to maintain | Environment drifts; the NumPy 1.24 `np.object` break is already live | Never — pin on day one, it costs one cell |
| Evaluate on a distractor subsample | Faster iteration during development | Optimistically biased; the bias is not a constant offset | Development only, on the *val* mini-protocol, never on the test protocol |
| Reuse the test protocol as validation | No split to build | Model selection contaminates the headline number (Pitfall 5) | Never — build the val mini-protocol from training identities |
| Cache embeddings without a config hash in the filename | Big speedup on re-eval | Stale embeddings from an old checkpoint silently scored as new | Only with `{git_sha}_{config_hash}` in the cache filename |

---

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|---|---|---|
| TinyFace `.mat` protocol files | Building probe/gallery lists by directory listing instead of from `probe_img_ID_pairs.mat` / `gallery_match_img_ID_pairs.mat` | Load the `.mat` files with `scipy.io.loadmat`; cross-check counts against the directory listing and assert they agree |
| AdaFace `validate_tinyface.py` | Running it as-is on a modern Colab image | It uses `np.object` / `np.bool`, removed in NumPy 1.24 → `AttributeError`. Patch to `object` / `bool`, or pin NumPy. Document whichever you chose |
| Pretrained backbone preprocessing | Feeding RGB, or ImageNet mean/std | AdaFace expects **BGR**, 112×112×3, normalized `mean=0.5, std=0.5`. Wrong channel order or normalization silently costs many points and looks like a modelling failure |
| Flip-test / feature fusion | Leaving defaults unrecorded | `--use_flip_test` and `--fusion_method` (`pre_norm_vector_add` by default) both change the number. Record both in the run manifest |
| Google Drive checkpointing | `torch.save` directly to `/content/drive/...` | Save local → atomic `os.replace` → copy to Drive → reload and verify |
| Face detector/aligner library | Assuming detection succeeded | Check the return value; ~32% failure is documented at these resolutions. Define and log an explicit fallback so counts are preserved |
| Margin-loss library head | Saving/loading only the backbone | The ArcFace/AdaFace head owns a learnable class-weight matrix; checkpoint it separately and explicitly |
| Papers With Code TinyFace leaderboard | Treating listed numbers as directly comparable | Confirm backbone, pretraining corpus, fine-tuned vs off-the-shelf, and **with/without distractors** before comparing to your own |

---

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|---|---|---|---|
| Full score matrix in RAM | Colab kernel dies during evaluation | `3728 × 157871` float32 ≈ 2.35 GB. Chunk probes (e.g. 256 at a time), keep only top-K per probe. Use float32, never float64 (which would be 4.7 GB) | At the full distractor set — i.e. always, on the real protocol |
| Re-embedding 161,599 images every experiment | Each eval run costs 15–30 min of a 12h session | Cache embeddings to disk keyed by `{git_sha}_{config_hash}_{alignment_dir}`; distractor embeddings never change for a frozen backbone | Immediately; the waste compounds across every run |
| Loading 153k tiny JPEGs from mounted Drive | Dataloader-bound; GPU near-idle | Copy the dataset to local Colab disk at session start, or pack into a single archive/LMDB. Drive per-file latency dominates for small files | At >10k files; catastrophic at 153k |
| Full fine-tuning IR-101 at batch ≥64 | CUDA OOM on T4 (16 GB) | LoRA or frozen-backbone adapters (also the accuracy-optimal choice per PETALface); AMP; gradient accumulation | Immediately on free tier |
| Sorting the full gallery per probe | Evaluation crawls | `np.argpartition` for top-K instead of a full `argsort` (the reference code full-sorts row by row in a Python loop) | Noticeable at 158k gallery × 3.7k probes |
| Wall-clock underestimation | Nothing finishes | Budget ≥30% for infrastructure, ≥25% for the writeup. A 12h session is ~6–8h usable after setup and copying. Measure one epoch and one full eval before planning | Discovered in the final week, when it is unrecoverable |

---

## Security & Ethics Mistakes

Domain-specific concerns for face recognition specifically.

| Mistake | Risk | Prevention |
|---|---|---|
| Committing face images to a public repo | License violation, takedown, privacy harm to non-consenting subjects | `.gitignore` data dirs before data exists; pre-commit size/type hook; **strip notebook outputs** (base64-embedded images bypass `.gitignore`) |
| Publishing weights trained on research-licensed data | Possible license violation; portfolio artifact retracted | Publish code, configs, run manifests, and numbers. Not weights, not data |
| Redistributing the pre-aligned TinyFace | Explicitly prohibited by its release terms | Link to the request form; never mirror |
| Presenting the project as deployable surveillance tech | Reputational harm; misreads the work | Frame as a benchmark reproduction study. Include a limitations section noting demographic bias in FR and the ethical constraints on LR surveillance recognition |
| Reporting accuracy with no demographic or failure analysis | Overstates real-world reliability | Include a failure-case analysis (rank-position distribution, which probes fail) and state that no demographic breakdown was performed and why |
| Storing raw face crops in a public notebook output cache | Silent privacy leak, invisible to `.gitignore` | Clear all outputs before commit; add an `nbstripout` pre-commit hook |

---

## "Looks Done But Isn't" Checklist

- [ ] **Evaluation harness:** Often missing the distractor set — verify `score_mat.shape == (3728, 157871)`
- [ ] **Evaluation harness:** Often missing the probe-count assertion — verify "non mate probes" is exactly **0** and mated probes is exactly **3728**
- [ ] **Evaluation harness:** Often missing the known-answer test — verify off-the-shelf AdaFace IR-101/WebFace4M reproduces **~72.02 Rank-1 / 74.52 Rank-5** within ~1 point
- [ ] **Evaluation harness:** Often missing basename-collision detection — verify `len(set(basenames)) == len(image_paths) == 161599`
- [ ] **Alignment:** Often missing the visual audit — verify a random grid of ~100 aligned crops looks correct, and that output counts equal input counts exactly
- [ ] **Checkpointing:** Often missing optimizer/scheduler/scaler/RNG/head state — verify by killing and resuming, and matching an uninterrupted run's loss
- [ ] **Checkpointing:** Often missing atomic write + post-copy verification — verify by reloading the Drive copy and asserting the key set
- [ ] **Validation split:** Often missing entirely — verify a frozen, committed val manifest built from *training* identities exists before any tuning
- [ ] **Test-run budget:** Often missing — verify an append-only run log exists and its entry count is within the declared budget
- [ ] **Reproducibility:** Often missing `requirements.lock.txt`, seeds, and cuDNN determinism flags — verify two evaluation runs give bit-identical numbers
- [ ] **Run manifest:** Often missing eval flags — verify `use_flip_test`, `fusion_method`, and alignment dir name are recorded per run
- [ ] **Notebook:** Often never executed top-to-bottom in a fresh runtime — verify restart-and-run-all completes
- [ ] **Results table:** Often missing negative arms — verify the frozen baseline, the adapted model, and any abandoned experiments all appear
- [ ] **Repo hygiene:** Often leaks images via notebook outputs — verify `git ls-files` contains no images and notebook outputs are stripped
- [ ] **Gap analysis:** Often missing the protocol caveat — verify the writeup states with-distractors vs without, and that cited comparisons use the same variant

---

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---|---|---|
| Distractor set omitted | LOW | Add distractors, re-embed (cacheable), re-score. Retract the earlier number explicitly in the writeup |
| Probes silently dropped | LOW–MEDIUM | Add the assertions, find the label/path bug, re-run. All prior numbers are void — say so |
| Test protocol used for model selection | HIGH | Cannot be undone. Build the val mini-protocol, re-select from scratch, run the test protocol once, and **disclose the earlier iteration count** in the writeup. Disclosure is the only honest recovery |
| Alignment was garbage | MEDIUM | Request the pre-aligned data, re-embed, re-evaluate. Report both alignments as an unplanned ablation — it becomes a useful figure |
| Checkpoint incomplete, run interrupted | MEDIUM | Restart training from the last complete state with the fixed schema. Do not resume from a partial checkpoint and report the result as a clean run |
| Checkpoints lost entirely | HIGH | Retrain. Mitigate immediately by fixing the save path; on free tier a lost run can cost a week of the timeline |
| Fine-tuning underperforms baseline | **ZERO** | This is the published expected outcome. Report it, cite PETALface 73.31→71.11 and FaceMoE's confirmation, and pivot to LoRA/adapters. It strengthens the writeup |
| SR front-end hurts accuracy | **ZERO** | Expected per the TinyFace paper's "All SR methods degrade the performance." Report as a confirmed negative result with the bicubic control arm |
| Dataset access fails | MEDIUM | Pivot to SCFace or QMUL-SurvFace at the pre-declared decision date. Document the pivot; do not silently change benchmarks |
| Result not reproducible after the fact | HIGH | Per PROJECT.md this is project failure. Only prevention works. Emit the run manifest from day one |

---

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---|---|---|
| Repo leaks dataset images (18) | Project setup | `git ls-files` shows no images; `nbstripout` hook installed |
| Unpinned deps, unseeded runs (13) | Project setup | `requirements.lock.txt` committed; two eval runs bit-identical |
| Dataset access assumed (17) | Data acquisition (day one) | Archive on disk; `.mat` files load; counts 3,728 / 4,443 / 153,428 |
| Garbage alignment (9) | Data prep | Visual audit grid in notebook; output counts == input counts |
| Synthetic-LR tuning (8) | Data prep / approach comparison | No bicubic-only degradation in the training path |
| Distractor set omitted (1) | Evaluation harness | `assert score_mat.shape == (3728, 157871)` |
| Closed/open-set confusion (2) | Evaluation harness | Protocol definition written in notebook; uses reference `DIR_FAR(..., FARs=[1.0])` |
| Probes silently dropped (3) | Evaluation harness | `assert n_nonmate == 0 and n_mate == 3728` |
| Basename collision (4) | Evaluation harness | `assert len(set(keys)) == len(keys) == 161599` |
| Test-set model selection (5) | Evaluation harness | Frozen val manifest committed; append-only test-run log within budget |
| Score matrix OOM (perf) | Evaluation harness | Chunked scoring completes on a T4 |
| **No zero-training baseline (14)** | **Baseline (before any training)** | **Reproduces ~72.02 Rank-1 / 74.52 Rank-5 within ~1 point — this validates the entire harness** |
| Backbone identity leakage (6) | Baseline | Limitation stated explicitly in the writeup |
| Incomplete checkpoints (10) | Training infrastructure | Kill-and-resume matches an uninterrupted run's loss |
| Checkpoint loss / Drive failure (11) | Training infrastructure | Atomic write + post-copy reload verification |
| Margin-loss instability (12) | Approach comparison → training | LoRA/adapter chosen over full fine-tune on cited evidence; BN frozen; warmup configured |
| SR trap (7) | Approach comparison → ablation | SR is an ablation with a bicubic control, not the approach; prediction pre-registered |
| Score chasing (15) | Roadmap construction | Time boxes declared; no phase targets an accuracy number |
| Negative results hidden (16) | All experimental phases → writeup | Results table has all arms including abandoned ones |

---

## Sources

**Primary — benchmark definition and protocol**
- [Low-Resolution Face Recognition (TinyFace), Cheng, Zhu & Gong — arXiv 1811.08965](https://ar5iv.labs.arxiv.org/html/1811.08965) — dataset statistics, open-set protocol, native-vs-synthetic gap (44.5 vs 63.4 Rank-20), "All SR methods degrade the performance of a deep learning FR model", CSRI baseline 44.8 / 60.4
- [QMUL-TinyFace official page](https://qmul-tinyface.github.io/) — download availability, dataset scale

**Primary — reference implementation (read directly, not summarized)**
- [AdaFace `validation_lq/tinyface_helper.py`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/tinyface_helper.py) — gallery = match ⧺ distractors, `DIR_FAR` closed-set CMC path, `match_indices` probe-dropping behaviour, basename indexing, `np.object`/`np.bool` version break
- [AdaFace `validation_lq/validate_tinyface.py`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/validate_tinyface.py) — `use_flip_test` and `fusion_method` defaults
- [AdaFace `validation_lq/README.md`](https://github.com/mk-minchul/AdaFace/blob/master/validation_lq/README.md) — pre-aligned data request form and its no-redistribution condition
- [AdaFace repo results table](https://github.com/mk-minchul/AdaFace) — off-the-shelf TinyFace Rank-1: MS1MV2 68.21, WebFace4M 72.02, WebFace12M 72.29

**Literature — fine-tuning degradation and current results**
- [PETALface (WACV 2025 Oral) — arXiv 2412.07771](https://arxiv.org/abs/2412.07771) — full fine-tuning 73.31 → 71.11; LoRA 75.64; catastrophic forgetting from "large gradient updates"
- [FaceMoE — arXiv 2606.32040](https://arxiv.org/html/2606.32040) — SOTA 76.18 Rank-1; independent confirmation that fine-tuning CosFace/ArcFace on TinyFace drops performance
- [Recognizability Embedding Enhancement — arXiv 2304.10066](https://ar5iv.labs.arxiv.org/html/2304.10066) — explicit with-distractors (73.06) vs without-distractors (77.22) columns; AdaFace repro 71.38 / 75.67

**Literature — losses, alignment, contamination, reproducibility**
- [AdaFace: Quality Adaptive Margin (CVPR 2022) — arXiv 2204.00964](https://arxiv.org/abs/2204.00964) — unidentifiable images cause models to exploit clothing colour and image resolution; feature norm as quality proxy
- [ARoFace (ECCV 2024) — arXiv 2407.14972](https://arxiv.org/html/2407.14972v1) — alignment perturbation causes >50% TAR drop at FAR=1e-5 on low-quality faces (IJB-C 95.31 → 16.17); "FAE in LQ images is inevitable"
- [KP-RPE (CVPR 2024) — arXiv 2403.14852](https://arxiv.org/pdf/2403.14852) — landmark unreliability at TinyFace resolutions; alignment-robust recognition
- [Landmark Detection in Low Resolution Faces — arXiv 1907.13255](https://arxiv.org/pdf/1907.13255) — MTCNN detects 479/700 faces at 15–32px
- [Identity Overlap Between Face Recognition Train/Test Data — arXiv 2405.09403](https://arxiv.org/pdf/2405.09403) — optimistic bias from train/test identity contamination; standard de-overlap practice
- [PyTorch Reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) — seeding, DataLoader `worker_init_fn`/`generator`, cuDNN flags, `use_deterministic_algorithms`, and the explicit non-guarantees across releases/platforms/devices

**Infrastructure**
- [colabtools #1538](https://github.com/googlecolab/colabtools/issues/1538) and [#1542](https://github.com/googlecolab/colabtools/issues/1542) — `drive.mount()` timeouts, worsened by high Drive file counts
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — session limits, ephemeral storage, Drive quota failures

**Confidence note.** Protocol mechanics (Pitfalls 1–4) are HIGH confidence — traced to the primary paper *and* verified against the reference source code, which was read directly rather than summarized. Quantitative literature claims (Pitfalls 7, 8, 9, 12) are MEDIUM-HIGH — each is sourced to a named paper with specific numbers, and the fine-tuning-degradation finding is corroborated across two independent papers. Compute/infrastructure claims (10, 11) are MEDIUM — sourced to official docs and tracked issues, but free-tier behaviour changes over time and should be re-verified in the first session. The claim that TinyFace access is less gated than PROJECT.md assumes (Pitfall 17) is MEDIUM and should be treated as a day-one spike rather than a settled fact.

---
*Pitfalls research for: low-resolution face recognition on native LR benchmarks (TinyFace/QMUL)*
*Researched: 2026-07-30*
