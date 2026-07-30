# Stack Research

**Domain:** Low-resolution face recognition (native LR, TinyFace/QMUL 1:N identification)
**Researched:** 2026-07-30
**Confidence:** MEDIUM-HIGH (all version numbers, licences and download links probed live against first-party APIs; see Sources)

---

## Headline Findings (read these first)

1. **TinyFace needs no data-use agreement.** `tinyface.zip` (141 MB) is a public Google Drive file, verified live today. PROJECT.md's assumption that a QMUL DUA gates the project is **wrong** — the risk is much smaller than assumed. See [Dataset Acquisition](#dataset-acquisition-verified-2026-07-30).
2. **SCFace is the *worst* fallback, not a good one.** It requires a cover letter on institutional letterhead and a signature from a full-time staff member; the site explicitly says a student signature is unacceptable. Effectively blocked for an unaffiliated solo developer. QMUL-SurvFace (also a public 389 MB Drive zip) is the real fallback.
3. **Do not build on `mk-minchul/AdaFace`.** It is 2 years stale, pins `PyTorch==1.8.0`, and its TinyFace helper uses `np.object`/`np.bool` — removed in NumPy ≥ 1.24 — so it hard-crashes on current Colab. Its successor **CVLface** is the correct base.
4. **Training-set scale dominates everything.** At fixed IR50 architecture, TinyFace Rank-1 goes 59.44 (CASIA) → 64.99 (MS1MV2) → 70.20 (WebFace4M). That is +10.8 points from *data alone*. Changing the margin loss (ArcFace→AdaFace at IR101/WebFace4M) is worth ~1.1 points. **Pick the backbone by its pretraining corpus, not by its loss function.**
5. **A credible number is reachable in under an hour of free T4 time.** Zero-shot feature extraction of all ~161K TinyFace test images through IR101 is ≈2 PFLOP — minutes of GPU compute, I/O-bound in practice. Fine-tuning is optional refinement, not the path to a result.

---

## Recommended Stack

### Core Technologies

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| **Python** | 3.12 | Language runtime | Forced choice — both Colab and Kaggle ship 3.12 as of 2026-07. Kaggle's image is now literally built `FROM` the Colab image, so the two platforms have converged. Do not fight this. |
| **PyTorch** | 2.10.0 (`+cu12x`, preinstalled) | Training/inference framework | Current Colab default (colabtools #5801 closed 2026-03-24; the 2.11/2.12/2.13 upgrade issues are still open). **Use the preinstalled build — never `pip install torch` in a notebook.** Reinstalling torch on Colab costs ~5 min of a 12h session and routinely breaks the CUDA/driver pairing. |
| **torchvision** | 0.25.0 (preinstalled) | Transforms, image IO | Ships paired with torch 2.10.0. Version pairing is not optional. |
| **CVLface** (`mk-minchul/CVLface`) | git @ `main` (pushed 2025-05-26), MIT | Pretrained IR/ViT backbones + the reference TinyFace evaluator | The single highest-leverage dependency. Same author as AdaFace, MIT-licensed, publishes **14 ungated public HF checkpoints**, and its README carries the canonical TinyFace R1/R5 board you will be benchmarking against. Its `TinyFaceTest` class *is* the de-facto community protocol implementation. |
| **transformers** | ≥4.45 (preinstalled) | Model loader for CVLface HF checkpoints | CVLface models load via `AutoModel.from_pretrained(path, trust_remote_code=True)` — they ship custom `wrapper.py` code alongside `model.safetensors`. No other loader path works out of the box. |
| **huggingface_hub** | 1.26.0 | Checkpoint download | Checkpoints are ungated (`gated: false`), so `HF_TOKEN` is genuinely optional. Verified: `minchul/cvlface_adaface_ir101_webface12m/model.safetensors` = 260,980,552 bytes, HTTP 200 anonymous. |
| **scipy** | 1.18.0 (preinstalled) | `scipy.io.loadmat` | **Non-negotiable.** The official TinyFace protocol ships as MATLAB `.mat` files (`gallery_match_img_ID_pairs.mat`, `probe_img_ID_pairs.mat`). There is no JSON/CSV alternative. |
| **NumPy** | 2.5.1 / 2.x (preinstalled) | Array math, scoring | Forced by Python 3.12. **This is the #1 source of breakage when copying published FR code** — see [What NOT to Use](#what-not-to-use). |
| **gdown** | 6.1.0 | Fetch `tinyface.zip` from Google Drive | The only ergonomic way to pull the 141 MB Drive file into a notebook. Handles the large-file virus-scan interstitial that plain `curl` chokes on. |

### Supporting Libraries

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| **insightface** | 1.0.1 (2026-05-23) | RetinaFace detection + 5-point landmarks, ONNX baseline embeddings | Use for **alignment only**, and for a fast sanity-check baseline. `buffalo_l` bundles RetinaFace-10GF and is the most robust free detector for degraded imagery. Note: ONNX runtime — **not fine-tunable**. |
| **onnxruntime-gpu** | 1.28.0 | GPU backend for insightface | Only if you use insightface for bulk alignment; CPU ONNX is fine at TinyFace's image sizes and avoids a CUDA-version headache. Prefer plain `onnxruntime` first. |
| **minchul/cvlface_DFA_mobilenet** | HF, ungated | Learned differentiable face aligner | **The better alignment answer for tiny faces.** Trained jointly with recognition rather than as a generic landmark detector, so it degrades gracefully instead of hard-failing where MTCNN returns nothing. Use as primary; keep RetinaFace as cross-check. |
| **facenet-pytorch** | 2.6.0 | MTCNN | Use **only** if you need to reproduce the exact published `aligned_pad_0.1_pad_high` preprocessing. Repo is alive (pushed 2025-09-16) but PyPI release is from 2024-04-29. Its MTCNN is the pragmatic pure-PyTorch one. |
| **safetensors** | 0.8.0 (preinstalled) | Checkpoint format | All CVLface weights are `.safetensors`. Also use it for **your own** checkpoints — it memory-maps, so resume-from-Drive is fast and it cannot execute pickle payloads. |
| **timm** | 1.0.28 | Optimizers, schedulers, EMA, layer-decay | Only if you fine-tune. `timm.optim` + `timm.scheduler` save you writing a warmup-cosine loop by hand — which is explicitly out of scope per PROJECT.md. |
| **Pillow-SIMD / opencv** | preinstalled | Image decode | TinyFace decode is the actual bottleneck (161K tiny JPEGs), not the GPU. Use `num_workers=2` on Colab (not 8 — Colab free tier gives ~2 vCPU). |
| **tqdm** | preinstalled | Progress bars | Essential for judging whether a job will finish before the 12h wall. |

### Development Tools

| Tool | Purpose | Notes |
|------|---------|-------|
| **Google Drive mount** (`google.colab.drive`) | Persistent checkpoint/feature storage | The mandatory backbone of checkpoint/resume. Mount at `/content/drive`. **Write checkpoints to a local path then `shutil.copy` to Drive** — writing large files directly to the FUSE mount is slow and is a known source of spurious "Drive quota exceeded" errors (colabtools #1607). |
| **Kaggle Datasets** (private) | Persistent storage on Kaggle | Kaggle's equivalent of Drive. Upload the aligned TinyFace crops once as a private dataset; every subsequent session mounts it read-only at `/kaggle/input` with no re-download. This is the single biggest wall-clock saving on Kaggle. |
| **Weights & Biases** | Experiment tracking | **Recommended.** See [Experiment Tracking](#experiment-tracking-under-preemption). |
| **Plain CSV / JSONL log** | Belt-and-braces tracking | Append one line per step to a file on Drive. Costs nothing, survives everything, and is what you will actually paste into the notebook writeup. Run alongside W&B. |
| **`pip freeze > requirements.lock`** | Reproducibility | PROJECT.md makes reproducibility a pass/fail criterion. Capture the *resolved* environment at the start of every session, commit it, and diff it — Colab silently upgrades packages under you. |

---

## Installation

Everything below assumes a fresh Colab/Kaggle GPU runtime. **Note the deliberate absence of `torch`.**

```bash
# --- Do NOT reinstall torch/torchvision/numpy/scipy: they are preinstalled and paired. ---
# Verify first, always:
python -c "import torch, numpy, scipy, sys; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(numpy.__version__, scipy.__version__)"

# Core: checkpoint download + model loading
pip install -q "huggingface_hub>=1.26" "safetensors>=0.8" "transformers>=4.45"

# Dataset acquisition
pip install -q "gdown>=6.1"

# Alignment (pick one primary; installing both is ~200MB and worth it for the ablation)
pip install -q "insightface==1.0.1" onnxruntime          # RetinaFace, CPU ONNX
pip install -q "facenet-pytorch==2.6.0" --no-deps        # MTCNN only; --no-deps avoids a torch downgrade

# Tracking
pip install -q "wandb>=0.28"

# Optional, only if fine-tuning
pip install -q "timm>=1.0.28"
```

> **`--no-deps` on facenet-pytorch is load-bearing.** Its metadata will otherwise try to pull an older `torch`/`numpy` pair and detonate the runtime.

Loading a backbone (the verified path):

```python
from transformers import AutoModel
from huggingface_hub import hf_hub_download
import os, sys

repo_id = "minchul/cvlface_adaface_ir101_webface12m"   # 261 MB, ungated
path = "/content/models/ir101_wf12m"
os.makedirs(path, exist_ok=True)
hf_hub_download(repo_id, "files.txt", local_dir=path)
for f in open(f"{path}/files.txt").read().split("\n") + ["config.json", "wrapper.py", "model.safetensors"]:
    if f and not os.path.exists(f"{path}/{f}"):
        hf_hub_download(repo_id, f, local_dir=path)

cwd = os.getcwd(); os.chdir(path); sys.path.insert(0, path)
model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().cuda()
os.chdir(cwd); sys.path.pop(0)
```

The `os.chdir` dance is not cosmetic — CVLface's `wrapper.py` resolves sibling module imports relative to the working directory.

---

## Dataset Acquisition (verified 2026-07-30)

This section was the largest stated risk in PROJECT.md. It is substantially smaller than assumed.

| Dataset | Status | Mechanics | Confidence |
|---------|--------|-----------|------------|
| **TinyFace** | ✅ **Open. No agreement.** | `https://qmul-tinyface.github.io/` → Google Drive id `1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0` → `tinyface.zip` (**141 MB**). Baidu mirror: `https://pan.baidu.com/s/1QKzSZCTAQEkzE29fzVBCGg`. Contains images + evaluation code + protocol `.mat` files. | **HIGH** — probed live; Drive returns the large-file interstitial naming `tinyface.zip (141M)`, which is *not* an auth wall. The ACCV'18 paper itself states "released publicly". |
| **QMUL-SurvFace** | ✅ **Open. No agreement.** | `https://qmul-survface.github.io/` → Drive id `13ch6BPaexlKt8gXB_I8aX7p1G3yPm2Bl` → `QMUL-SurvFace-v1.zip` (**389 MB**). Includes dataset + open-set identification protocol + test code. | **HIGH** — probed live, same method. |
| **SCFace** | ❌ **Effectively blocked** | Requires (a) a cover letter on institutional letterhead and (b) a signed *SCface Database Release Agreement*. Site states the signatory must be a full-time staff member and "student is **not** acceptable". Free of charge, but there is no path for an unaffiliated developer. | **MEDIUM-HIGH** — read directly from scface.org. |
| HF/Kaggle mirrors | ❌ None credible | No TinyFace dataset on HuggingFace. `34data/scface_dataset` exists on HF but has no verifiable provenance or licence — **do not use it for a portfolio artifact whose selling point is rigour.** | **HIGH** — HF dataset API searched directly. |

**Recommended acquisition sequence (Colab):**

```python
import gdown
gdown.download(id="1xTZc7lNmWN33ECO2AKH6FycGdiqIK7W0", output="/content/tinyface.zip", quiet=False)
```

**If that returns a quota error** (Drive rate-limits popular public files by IP/account): open the Drive link in a browser → *Add shortcut to My Drive* → `drive.mount()` → `shutil.copy` from the mounted path. This bypasses the anonymous-download quota entirely because it becomes a first-party read. Budget for this happening at least once.

**Do this once, then never again:** unzip → align → save the aligned 112×112 crops to Drive (Colab) or upload as a **private Kaggle Dataset** (Kaggle). Re-downloading and re-aligning 169K images every session will consume your entire free-tier budget.

**Licence caveat for the portfolio goal:** TinyFace and QMUL-SurvFace are research-only. This means **do not publish sample face images or redistribute aligned crops** in the public notebook. Publish metrics, curves, code, and your own analysis. Both the AdaFace and CVLface authors gate their *pre-aligned* derivatives behind Google Forms for exactly this reason.

---

## Alignment for ~20×16 Faces

This is the question with the most misinformation around it, so here is what the reference implementations actually do.

**The dataset is already cropped.** TinyFace ships face crops in `Gallery_Match/`, `Probe/`, `Gallery_Distractor/`. You are **not** running face *detection* on crowd scenes. You are running **landmark localisation on an existing tiny crop** in order to similarity-transform it to the canonical 112×112 ArcFace template.

**What the papers actually do**, per the AdaFace `validation_lq/README.md` (primary source):

1. Pad the crop's bounding box by 10%, square it, resize to **256×256**.
2. Run MTCNN on the *upsampled* 256×256 image to get 5 landmarks.
3. Similarity-transform to 112×112.
4. **Discard images where alignment fails.** Quoting the repo: *"MTCNN may fail to align many images. We used only the successful images and discarded the alignment failed frames."*

The published directory name is literally `aligned_pad_0.1_pad_high`. So: **yes, MTCNN "works" at 20×16 — but only after upsampling, and it fails on a non-trivial fraction.** The upsample is what makes it work; landmark CNNs have a minimum receptive-field scale, not a minimum information content.

**Recommended approach, in priority order:**

| Option | Use | Rationale |
|--------|-----|-----------|
| **1. Pre-aligned crops via Google Form** | Fastest path to a *comparable* number | AdaFace form: `https://forms.gle/Mz1LNrQwn1Bwjvo86`. CVLface eval-toolkit form (password-protected zip): `https://forms.gle/qEuXMbLA4f8tkEbg9`. Removes alignment as a confound so your R1 is directly comparable to the published board. **Submit both forms on day 1** — they are free and cost nothing but a wait. |
| **2. `minchul/cvlface_DFA_mobilenet`** | Best self-serve aligner | Differentiable aligner trained *jointly with recognition*, so it optimises for downstream identity accuracy rather than landmark L2. Ungated on HF. Degrades gracefully on degraded input. |
| **3. RetinaFace (via `insightface` buffalo_l)** | Robust cross-check | More robust than MTCNN on blur/compression; gives 5 landmarks directly. |
| **4. MTCNN (facenet-pytorch), pad 0.1 → 256 → align** | Exact reproduction of published preprocessing | Use when you specifically want to match `aligned_pad_0.1_pad_high`. |
| **5. Identity fallback: centre-crop + resize to 112×112** | **Mandatory backstop** | For every image where 1–4 fail. **Never silently drop probe or gallery images** — dropping them changes the protocol and makes your number incomparable and dishonest. Log the failure rate; it is one of the most interesting numbers in the whole project. |

> **Rigour point worth making the notebook centrepiece:** report Rank-1 twice — once with alignment failures replaced by the centre-crop fallback (protocol-faithful) and once with them dropped (what some papers implicitly do). The gap between those two numbers is a genuine, publishable observation about LR-FR benchmarking and directly serves PROJECT.md's "honestly-measured" core value.

---

## Evaluation Tooling

**There is official QMUL evaluation code — it is MATLAB.** The zip ships `.mat` protocol files. You will not run the MATLAB code; you will read the `.mat` files with `scipy.io.loadmat` and use the Python reimplementation, which is what every paper on the board actually does.

**The canonical Python evaluator** is `validation_lq/tinyface_helper.py` in AdaFace/CVLface — class `TinyFaceTest`, whose scoring function `DIR_FAR()` is *borrowed from* `seasonSH/Probabilistic-Face-Embeddings` (MIT, 352 stars). This function is the shared ancestor of essentially every reported TinyFace number.

How the protocol works, concretely:

| Element | Detail |
|---------|--------|
| Splits | 5,139 identities → **2,570 train** (7,804 images) / **2,569 test** |
| Gallery | `Gallery_Match` (labelled) **+ `Gallery_Distractor` (153,428 unknown-identity distractors, label `-100`)** |
| Probe | `Probe/`; identity label parsed from the filename prefix before `_` |
| Scoring | Plain **inner product on L2-normalised embeddings** — no learned metric, no re-ranking |
| Closed-set | `DIR_FAR(..., FARs=[1.0])` → standard CMC → **Rank-1 / Rank-5 / Rank-20** |
| Open-set | Same function with smaller `FARs` → DIR@FAR. TinyFace papers headline the closed-set CMC. |

**Practical gotchas you must handle:**

- **Score matrix size.** ~3.7K probes × ~157K gallery = ~588M float32 ≈ **2.3 GB**. It fits in Colab's ~12.7 GB RAM but leaves little headroom next to a 161K×512 feature bank. **Chunk the probe axis** (e.g. 512 probes at a time) and keep only per-chunk rank statistics.
- **Port, don't clone.** `tinyface_helper.py` uses `np.object` and `np.bool`, removed in NumPy ≥ 1.24. On Colab's NumPy 2.x it raises `AttributeError` immediately. Replace with `object` / `bool`. This is a ~5-line fix and porting it yourself is genuinely the best way to *understand* the protocol — which is an explicit project goal.
- **Extract features once, evaluate many times.** Save the 161K×512 embedding bank (~330 MB fp32, 165 MB fp16) to Drive. Every subsequent metric/ablation is then a seconds-long NumPy job with **no GPU at all**, which completely sidesteps session limits.

**Reference numbers to benchmark against** (from the CVLface README — primary source):

| Arch | Loss | Pretrain data | TinyFace R1 | R5 |
|------|------|---------------|-------------|-----|
| ViT KPRPE | AdaFace | WebFace12M | 76.10 | 78.92 |
| ViT KPRPE | AdaFace | WebFace4M | 75.75 | 78.49 |
| IR101 | AdaFace | WebFace12M | **72.42** | 74.81 |
| IR101 | AdaFace | WebFace4M | 72.13 | 74.49 |
| IR101 | ArcFace | WebFace4M | 71.03 | 74.41 |
| IR50 | AdaFace | WebFace4M | 70.20 | 73.93 |
| IR101 | AdaFace | MS1MV2 | 68.11 | 71.49 |
| IR18 | AdaFace | WebFace4M | 66.07 | 70.71 |
| IR50 | AdaFace | MS1MV2 | 64.99 | 68.88 |
| IR50 | AdaFace | CASIA | 59.44 | 64.14 |
| IR18 | AdaFace | CASIA | 56.20 | 61.43 |
| *CSRI (original 2018 paper)* | — | — | *~44* | — |

---

## Free-Tier Viability Analysis

Every recommendation above checked against a free T4 (16 GB, ~15 GB usable, ~12 h max session, ~90 min idle timeout).

| Workload | VRAM | Wall-clock | Verdict |
|----------|------|-----------|---------|
| Align 169K crops (DFA-mobilenet or RetinaFace, CPU/GPU) | < 2 GB | ~1–3 h, **CPU-bound** | ✅ One-time. Checkpoint every N images; write a manifest so a killed session resumes mid-directory. |
| **Zero-shot IR101 feature extraction, all 161K test images** | ~3–4 GB @ batch 128 + AMP | **~15–40 min** (I/O-bound; IR101 is 12.1 GFLOPs, total ≈2 PFLOP vs T4's ~15–25 effective TFLOPS ⇒ minutes of pure compute) | ✅✅ **This is the killer fact.** A publishable Rank-1 is one sub-hour session away. Do this before any training. |
| Scoring / CMC (NumPy, chunked) | 0 GB VRAM, ~4 GB RAM | seconds–minutes | ✅ CPU-only. Runs even with no GPU quota left. |
| Fine-tune IR101 on TinyFace train split | ~8–11 GB @ batch 64 + AMP | ~mins/epoch (**only 7,804 images**) | ✅ Fits, and each epoch is trivially short. **The risk is overfitting, not VRAM** — 65M params on 7.8K images. Freeze most of the trunk; low LR; heavy augmentation. |
| Fine-tune ViT-KPRPE | ~12–14 GB | tight | ⚠️ Marginal on T4. Use gradient checkpointing + batch 32 + grad-accum, or stay zero-shot. |
| Training a backbone from scratch on WebFace4M | — | weeks | ❌ **Categorically out of reach.** Explicitly out of scope. This is *why* pretrained weights are the whole strategy. |

**Mixed precision on T4 (sm_75):** use `torch.amp.autocast("cuda", dtype=torch.float16)` **with `GradScaler`**. T4 does *not* have good bfloat16 support — `bfloat16` autocast will silently fall back and run slower with no memory win. This is a specific, commonly-botched detail.

**Gradient checkpointing:** only needed for the ViT path. For IR50/IR101 at batch ≤64 it costs ~30% throughput for memory you do not need. Reach for `batch_size` reduction + `grad_accum` first.

**Checkpoint/resume contract** (design in from step one, per PROJECT.md constraint):

```python
ckpt = {
    "step": step, "epoch": epoch,
    "model": model.state_dict(), "optim": optim.state_dict(),
    "sched": sched.state_dict(), "scaler": scaler.state_dict(),   # ← scaler is the one people forget
    "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
    "rng_np": np.random.get_state(), "rng_py": random.getstate(), # ← required for true reproducibility
}
torch.save(ckpt, "/content/ckpt_tmp.pt")          # local first (fast)
shutil.copy("/content/ckpt_tmp.pt", DRIVE_CKPT)   # then to Drive (atomic-ish)
```

Save every ~10 min of wall-clock, not every epoch. Keep the last 2 checkpoints (Drive quota, and to survive a corrupted half-write). Writing directly to the Drive FUSE mount is a known trigger for spurious quota errors (colabtools #1607) — always stage locally.

---

## Experiment Tracking Under Preemption

| Tool | Survives preemption? | Verdict |
|------|---------------------|---------|
| **Weights & Biases** | ✅ **Best** | Streams to a server, so a killed VM loses nothing already sent. `wandb.init(id=RUN_ID, resume="allow")` with a **run ID you derive deterministically and store in your Drive checkpoint** stitches the interrupted run back into one continuous chart. Free tier is generous for personal projects. |
| **Plain CSV/JSONL on Drive** | ✅ **Best (tie)** | Append-and-flush one line per step. Zero dependencies, zero auth, cannot break, and it is what you will actually plot in the final notebook. **Run this in parallel with W&B** — it is your ground truth if W&B auth ever fails mid-session. |
| **TensorBoard** | ⚠️ Partial | Event files survive *if* written to Drive, but the frequent small appends over FUSE are slow and the files are easy to corrupt on hard kill. Usable, not ideal. |
| **MLflow** | ❌ Poor fit | Needs a tracking server or a local `mlruns/` dir; the local-dir mode has the same FUSE-corruption problem as TensorBoard with more moving parts and no upside here. |

**Recommendation: W&B + CSV, both on.** Total cost ~10 lines. The CSV is the reproducibility artifact; W&B is the live view.

---

## Alternatives Considered

| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| CVLface HF checkpoints | `insightface/recognition/arcface_torch` weights | If you need Glint360K or WebFace42M specifically. **Cost:** weights are on Baidu Yun / OneDrive only, with no reliable HF mirror — painful and flaky from Colab. Only worth it if a specific pretraining corpus is the research question. |
| CVLface `TinyFaceTest` (ported) | Write the CMC yourself from the `.mat` files | Genuinely worth doing *once*, as a learning exercise, and cross-checking against the ported version. The protocol is ~40 lines. Two independent implementations agreeing is real evidence of correctness. |
| DFA-mobilenet aligner | MTCNN pad-0.1→256 | When exactly reproducing published preprocessing matters more than robustness. |
| W&B | TensorBoard | If you object to sending data to a third party. Accept the FUSE-corruption risk and lean harder on the CSV. |
| IR101 @ WebFace12M | IR50 @ WebFace4M | If T4 memory or download budget is tight. Costs ~2.2 R1 points (72.42 → 70.20) for roughly half the FLOPs. A perfectly defensible choice — *document it*. |
| Colab | Kaggle | Kaggle gives a **fixed weekly accelerator quota** (predictable) and T4×2 or P100, plus persistent private Datasets that mount instantly. Colab gives higher peak availability but opaque, variable limits. **Use Kaggle for long/repeatable jobs, Colab for exploration.** |

---

## What NOT to Use

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| **`mk-minchul/AdaFace` as the code base** | Stale since 2024-07-10; pins `PyTorch==1.8.0`; `tinyface_helper.py` uses `np.object`/`np.bool` (removed NumPy ≥1.24) so it crashes instantly on Colab's NumPy 2.x. | **CVLface** — same author, MIT, maintained, same checkpoints, TinyFace eval built in. Port the ~40-line helper by hand. |
| **`pip install torch`** in a notebook | Burns ~5 min of a 12h session and routinely desyncs torch/torchvision/CUDA against the host driver, producing baffling runtime errors. | Use the preinstalled torch 2.10.0. Assert the version at the top of the notebook and fail loudly if it changed. |
| **Anything MXNet-based** | `mxnet` PyPI is frozen at 1.9.1 (**May 2022**), unbuildable on Python 3.12, and the project is retired. The original ArcFace R100 MS1MV2 `.params` weights are MXNet. | PyTorch/`safetensors` checkpoints from CVLface. |
| **`FaceX-Zoo`** | Last pushed 2024-02-16; `NOASSERTION` licence (unclear terms — bad for a portfolio artifact); 130 open issues. | CVLface (MIT) or InsightFace. |
| **`MagFace`** | Last pushed 2023-12-19. No published TinyFace numbers to compare against, so you would be flying blind on the one metric that matters. | AdaFace weights via CVLface (published TinyFace board). |
| **`biubug6/Pytorch_Retinaface`** | Last pushed 2023-06-28; hand-rolled; will fight NumPy 2 / torch 2.10. | RetinaFace bundled in `insightface==1.0.1` (ONNX, maintained) or CVLface's `private_retinaface_resnet50`. |
| **`deepface` for the core pipeline** | Actively maintained (2026-06-29) and pleasant, but it is a *high-level wrapper*: no fine-tuning, no TinyFace protocol, and it abstracts away exactly the mechanics PROJECT.md says the developer wants to understand. | CVLface + your own extraction loop. `deepface` is fine for a 10-minute smoke test only. |
| **`insightface` Python package for training** | ONNX inference only — the model packs are not trainable. | `insightface` for *alignment*; CVLface/PyTorch for anything with gradients. |
| **`34data/scface_dataset` (HF)** | Unverified provenance and licence. Using it would directly undermine the project's stated core value of rigour. | Official QMUL-SurvFace (open) as the fallback; treat SCFace as unavailable. |
| **Super-resolution front-end as a default** | PROJECT.md's counterintuitive prior. The evidence favours it: TinyFace's own author proposed CSRI (SR + identity, ~44 R1) and plain large-scale-pretrained IR101 now reaches 72.42 with **no SR at all**. SR that is not identity-constrained hallucinates plausible-but-wrong detail. | Resolution-robust *embeddings* (AdaFace's quality-adaptive margin). If you test SR, test it as an **ablation with the no-SR baseline reported alongside** — that comparison is a strong notebook result either way. |
| **Dropping alignment-failure images silently** | Changes the protocol; inflates Rank-1; makes the number incomparable. Fails the project's own "honestly reported" bar. | Centre-crop fallback, and **report the failure rate**. |

---

## Version Compatibility

| Package A | Compatible With | Notes |
|-----------|-----------------|-------|
| `torch 2.10.0` | `torchvision 0.25.0` | Colab-preinstalled pair. Never upgrade one alone. |
| `Python 3.12` | `numpy ≥ 2.0`, `scipy ≥ 1.18` | Forced by the runtime. `numpy 2.5.1` requires `>=3.12`. |
| `numpy 2.x` | ❌ Most 2019–2023 FR code | `np.object`, `np.bool`, `np.int`, `np.float` all removed. Expect to patch **every** published FR helper you copy. Budget an hour for this; it is not optional. |
| `opencv-python 5.x` | ⚠️ Older cv2 code | OpenCV 5 shipped 2026-07. Some enum/API renames. Prefer the Colab-preinstalled cv2 over `pip install opencv-python`. |
| `facenet-pytorch 2.6.0` | `torch 2.10` | Works, but **install with `--no-deps`** — its metadata will otherwise downgrade torch. |
| `insightface 1.0.1` | `onnxruntime` / `onnxruntime-gpu 1.28.0` | Code is MIT; **models are non-commercial research use only**. `onnxruntime-gpu` needs Python ≥3.11 (fine) and a matching CUDA — start with CPU `onnxruntime`, which is adequate at these image sizes. |
| `transformers` + CVLface | `trust_remote_code=True` required | Checkpoints ship executable `wrapper.py`. Read it before running — it is short, and reading it is the fastest way to understand the IResNet/AdaFace head. |
| `huggingface_hub 1.26.0` | CVLface snippet | The official snippet passes `local_dir_use_symlinks=`, which is **deprecated/removed** in hub ≥1.x. Drop that kwarg. |
| CVLface repo | `torch 2.1.2` (documented) | Documented pin, but the *inference* path (safetensors + IResNet forward) is version-agnostic and works on 2.10. Only the full training harness (Lightning/Hydra configs) is genuinely pin-sensitive — which is another reason to write your own small extraction loop rather than run their trainer. |

---

## Stack Patterns by Variant

**If TinyFace downloads cleanly on day 1 (expected — ~90% likely):**
- Zero-shot `minchul/cvlface_adaface_ir101_webface12m` → extract → CMC. Target R1 ≈ **68–72** (you will land below 72.42 because your alignment differs from theirs).
- Then ablate: IR18/IR50/IR101 × CASIA/MS1MV2/WebFace4M/WebFace12M. This is **six one-hour runs on free compute** and produces the training-data-scale curve, which is the single most interesting plot in the project.

**If the Drive quota blocks `gdown`:**
- "Add shortcut to My Drive" → `drive.mount()` → copy. Near-certain fix. Do not burn a day on it.

**If TinyFace becomes genuinely unavailable (low probability):**
- Switch to **QMUL-SurvFace** (open, 389 MB, same author, ships its own open-set protocol + test code). **Do not** switch to SCFace — it is gated behind institutional letterhead.

**If you want a stronger number without more compute:**
- Use `minchul/cvlface_adaface_vit_base_kprpe_webface4m` (75.75 R1 published) zero-shot. ViT inference fits comfortably on a T4; it is only *fine-tuning* it that is marginal.

**If you want the most defensible portfolio result rather than the highest number:**
- Fix the backbone, vary **only** the alignment strategy (DFA vs RetinaFace vs MTCNN vs raw-resize), and report the spread. Nobody publishes this, it is cheap on free compute, and it demonstrates exactly the methodological care PROJECT.md says is the point.

---

## Sources

**Primary sources, retrieved live 2026-07-30** (direct HTTP against first-party APIs and raw files — verified, not recalled):

- `https://qmul-tinyface.github.io/` + Google Drive HTTP probe — confirmed `tinyface.zip (141M)`, public, no DUA. **HIGH**
- `https://qmul-survface.github.io/` + Drive probe — confirmed `QMUL-SurvFace-v1.zip (389M)`, public. **HIGH**
- `https://www.scface.org/` — institutional letterhead + full-time-staff signature required. **MEDIUM-HIGH**
- `raw.githubusercontent.com/mk-minchul/AdaFace/master/validation_lq/README.md` — the pad-0.1 → 256 → MTCNN alignment recipe; "MTCNN may fail to align many images"; pre-aligned data form `forms.gle/Mz1LNrQwn1Bwjvo86`. **HIGH**
- `raw.githubusercontent.com/mk-minchul/AdaFace/master/validation_lq/tinyface_helper.py` — `TinyFaceTest`, `DIR_FAR`, `.mat` protocol paths, `np.object`/`np.bool` breakage. **HIGH**
- `github.com/mk-minchul/CVLface` README + `cvlface/pretrained_models/README.md` — the TinyFace R1/R5 board; MIT; torch 2.1.2. **HIGH**
- HuggingFace API (`/api/models/minchul/*`) — 14 checkpoints, `gated: false`, `model.safetensors` = 260,980,552 bytes anonymous HTTP 200. **HIGH**
- `raw.githubusercontent.com/deepinsight/insightface/master/model_zoo/README.md` and `recognition/arcface_torch/README.md` — "ALL models available for non-commercial research purposes only"; buffalo/antelope packs; Baidu/OneDrive-only weights. **HIGH**
- PyPI JSON API — `insightface 1.0.1` (2026-05-23), `gdown 6.1.0`, `timm 1.0.28`, `wandb 0.28.1`, `huggingface-hub 1.26.0`, `numpy 2.5.1`, `torch 2.13.0`, `scipy 1.18.0`, `mxnet 1.9.1` (2022, dead), `opencv-python-headless 5.0.0.93`. **HIGH**
- GitHub API repo metadata — maintenance/staleness table for all 10 candidate libraries. **HIGH**
- `googlecolab/colabtools` issues via GitHub search API — #5801 (torch 2.10.0) **closed 2026-03-24**; #5925/#5982/#6053 (2.11/2.12/2.13) still open ⇒ Colab is on **torch 2.10.0**. **HIGH**
- `raw.githubusercontent.com/Kaggle/docker-python/main/Dockerfile.tmpl` — `FROM us-docker.pkg.dev/colab-images/public/runtime:...20260514`, Python 3.12 ⇒ Kaggle and Colab images have converged. **HIGH**
- `export.arxiv.org/api/query?id_list=1811.08965` — TinyFace paper (Cheng, Zhu, Gong; ACCV 2018); "released publicly". **HIGH**
- `api.github.com/repos/seasonSH/Probabilistic-Face-Embeddings` — origin of `DIR_FAR`, MIT. **HIGH**

**Web search (corroborating only)** — **MEDIUM/LOW**, used for context and cross-checked against primary sources where load-bearing:
- TinyFace split sizes (2,570 train / 2,569 test; 7,804 train images; 153,428 distractors) — corroborated by the path/label logic in `tinyface_helper.py`.
- Colab free-tier limits (T4 16 GB, ~12 h session, ~90 min idle). Google explicitly does not publish these and states they vary — treat as indicative.
- W&B preemption/resume patterns; Google Drive quota workarounds.

**Seams used:** `gsd-tools query research-plan` (8 questions, all cache misses), `gsd-tools query classify-confidence`, `gsd-tools query research-store put` (8 digests cached), `gsd-tools query package-legitimacy check --ecosystem pypi` (existence + repo URL + publish date confirmed for all core packages; its `SUS` verdicts are artifacts of PyPI not exposing download counts and of "too-new" latest releases — not a real risk signal for packages of this profile).

---
*Stack research for: low-resolution face recognition (TinyFace 1:N identification) on free-tier notebooks*
*Researched: 2026-07-30*
