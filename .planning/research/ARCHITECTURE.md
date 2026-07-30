# Architecture Research

**Domain:** Low-resolution face recognition (native LR, TinyFace/QMUL benchmark family) — solo developer, free-tier Colab/Kaggle
**Researched:** 2026-07-30
**Confidence:** MEDIUM (see [Confidence & Gaps](#confidence--gaps))

---

## The Three Forces That Shape This Architecture

Everything below follows from three constraints, not from taste:

1. **The compute host is unreliable.** Colab/Kaggle sessions are preempted and time-boxed (~12h ceiling on Kaggle; Colab free-tier disconnects are unbounded and unannounced). Interrupted training is the *normal* case. Therefore the training loop is not "a loop that runs to completion" — it is **a resumable state machine whose durable state lives outside the session**.
2. **The artifact is doubled.** The credibility artifact is reproducible modules; the demo artifact is an annotated notebook. Two artifacts, one logic. Therefore modules are the single source of truth and **notebooks are thin clients**.
3. **The dataset is tiny in bytes and huge in count.** TinyFace is ~169k images averaging 20×16 px — roughly 150–200 MB total. This is the single most liberating fact in the whole design: **the entire dataset fits in RAM**. No LMDB, no WebDataset, no sharded record format, no Drive I/O bottleneck during training. Most face-recognition repo architecture (RecordIO, DALI, Partial FC) exists to solve a scale problem this project does not have.

---

## Standard Architecture

### System Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│  L0  ACQUISITION / STAGING            (run once per environment, offline) │
│  ┌────────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │ dataset fetch  │──▶│ integrity check│──▶│ single-archive staging   │  │
│  │ (DUA-gated)    │   │ (sha256, counts│   │ Drive/Kaggle Dataset/HF  │  │
│  └────────────────┘   └────────────────┘   └──────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────────┤
│  L1  PREPARATION                       (run once, output is a cache)      │
│  ┌────────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │ manifest build │──▶│ align / crop   │──▶│ aligned cache (.npy/.npz)│  │
│  │ paths+labels   │   │ (or pass-thru) │   │ uint8, native-ish size   │  │
│  └────────────────┘   └────────────────┘   └──────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────────┤
│  L2  MODEL                             (pure, no I/O, no globals)         │
│  ┌────────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │  BACKBONE      │──▶│ EMBEDDING HEAD │   │  MARGIN HEAD (train-only)│  │
│  │  img → feature │   │ feat → z (512d)│──▶│  z + label → logits      │  │
│  └────────────────┘   └────────────────┘   └──────────────────────────┘  │
│         └────────── kept at inference ─────────┘   └─ discarded at eval ─┘│
├──────────────────────────────────────────────────────────────────────────┤
│  L3  TRAINING ENGINE                   (interruptible, resumable)         │
│  ┌────────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │ PK sampler +   │──▶│ step loop      │──▶│ CHECKPOINT WRITER        │  │
│  │ DataLoader     │   │ AMP + sched    │   │ atomic, rotating, remote │  │
│  └────────────────┘   └────────────────┘   └────────────┬─────────────┘  │
│                              ▲                          │                 │
│                              └──── RESUME LOADER ◀──────┘                 │
├──────────────────────────────────────────────────────────────────────────┤
│  L4  EVALUATION SUBSYSTEM              (standalone; never imports L3)     │
│  ┌────────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │ EMBEDDER       │──▶│ SCORER         │──▶│ METRICS                  │  │
│  │ ckpt → feats   │   │ chunked cosine │   │ CMC Rank-N / DIR@FAR     │  │
│  │ (.npy on disk) │   │ P×G, streaming │   │ + bootstrap CI           │  │
│  └────────────────┘   └────────────────┘   └──────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────────┤
│  L5  REPORTING                                                            │
│  ┌────────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │ run registry   │──▶│ results table  │──▶│ annotated notebook       │  │
│  │ runs/<id>/     │   │ results.csv    │   │ (imports L1–L4, no logic)│  │
│  └────────────────┘   └────────────────┘   └──────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘

           PERSISTENT STORAGE (survives session death)
  ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐
  │ Google Drive │   │ Kaggle Datasets  │   │ HuggingFace Hub    │
  │ (Colab)      │   │ (Kaggle)         │   │ (portable, private)│
  └──────────────┘   └──────────────────┘   └────────────────────┘
```

### Component Responsibilities

| Component | Owns | Must NOT own | Typical implementation |
|-----------|------|--------------|------------------------|
| **Acquisition (L0)** | Getting the archive onto persistent storage; verifying it; recording provenance | Any decoding or model concern | A script + a checksum manifest; idempotent (skip if present) |
| **Manifest builder (L1)** | The authoritative list of `(path, split, identity_label, role)` rows | Pixels | Pandas DataFrame → `manifest.parquet`/`.csv`, deterministic sort |
| **Aligner / cache builder (L1)** | Turning raw files into one contiguous `uint8` array + index | Augmentation, normalization, resizing to model input | `numpy.memmap` or `.npy`; one file per split |
| **Backbone (L2)** | `image_tensor → feature` | Loss, labels, class count | Pretrained IR-50/IR-101/ViT from a face-recognition library |
| **Embedding head (L2)** | `feature → L2-normalizable 512-d vector` | Class count | BN-Dropout-FC-BN or library default |
| **Margin head (L2)** | `(embedding, label) → logits`; holds the `num_identities × 512` class-centre matrix | Feature extraction | ArcFace/AdaFace/CosFace head as a *separate* `nn.Module` |
| **Sampler (L3)** | Which indices form each batch (P identities × K images) | Augmentation | `MPerClassSampler`-style; owns its own RNG |
| **Trainer (L3)** | One optimizer step; loss/metric accumulation; calling the checkpointer | Deciding *where* checkpoints live | Plain PyTorch loop |
| **Checkpointer (L3)** | Serializing the *complete* resumable state; atomic write; rotation; remote sync | Training logic | Dedicated module with a `Storage` backend abstraction |
| **Storage backend** | Where bytes go (local / Drive / Kaggle / HF Hub) | Checkpoint contents | Three tiny adapters behind one interface |
| **Embedder (L4)** | `checkpoint + image array → (N, D) float array on disk` | Metrics, protocol | Batched forward pass, optional flip-fusion |
| **Scorer (L4)** | Probe×Gallery similarity, chunked | Which images are probes | Chunked matmul on GPU, streaming reduction |
| **Metrics (L4)** | Rank-N / CMC / DIR@FAR from ranks | Similarity computation | Pure numpy on rank vectors |
| **Protocol (L4)** | Which indices are probe / gallery-match / distractor; labels; the `-100` distractor convention | Everything else | A frozen, tested module — this is the credibility keystone |
| **Config (L5)** | The resolved, typed, serialized run description | Runtime state | Dataclass schema + YAML + `OmegaConf.save()` per run |
| **Notebook (L5)** | Narrative, figures, explanation | Any reusable logic | Imports L1–L4 only |

---

## Recommended Project Structure

```
lrfr/                              # installable package — the single source of truth
├── __init__.py
├── config.py                      # @dataclass schema + load/merge/save/hash
├── seeding.py                     # seed_everything(), rng state capture/restore
├── env.py                         # detect colab|kaggle|local; resolve paths; mount
├── data/
│   ├── acquire.py                 # idempotent fetch+verify → persistent storage
│   ├── manifest.py                # (path, split, label, role) table builder
│   ├── cache.py                   # raw files → uint8 .npy array + index
│   ├── dataset.py                 # ArrayFaceDataset: index → (tensor, label)
│   ├── transforms.py              # LR-appropriate augmentation
│   └── samplers.py                # PKIdentitySampler (seedable, resumable)
├── models/
│   ├── backbone.py                # build_backbone(name) → nn.Module (embedding only)
│   ├── heads.py                   # ArcFace/AdaFace/CosFace margin heads
│   └── registry.py                # name → constructor; pretrained weight loading
├── train/
│   ├── loop.py                    # train_one_run(cfg, resume_from) — the state machine
│   ├── checkpoint.py              # CheckpointState dataclass; save/load; atomic write
│   ├── storage.py                 # LocalStore | DriveStore | KaggleStore | HFHubStore
│   └── schedule.py                # optimizer + scheduler + warmup construction
├── eval/
│   ├── protocol.py                # TinyFaceProtocol: indices, labels, roles  ← FROZEN
│   ├── embed.py                   # embed_all(model, images) → (N, D) .npy
│   ├── score.py                   # chunked similarity + rank extraction
│   ├── metrics.py                 # cmc(), rank_at(), dir_at_far(), bootstrap_ci()
│   └── runner.py                  # evaluate(ckpt_or_embedder, protocol) → dict
└── report/
    ├── registry.py                # runs/ discovery; results table assembly
    └── figures.py                 # CMC curve, score histograms, failure grids

scripts/                           # thin CLI entry points — argparse → lrfr.*
├── 00_acquire_data.py
├── 01_build_cache.py
├── 02_eval_baseline.py            # zero-training baseline; runs before any training
├── 03_train.py                    # --config cfg.yaml --resume auto
└── 04_evaluate.py                 # --checkpoint <path>  (works on ANY checkpoint)

configs/
├── base.yaml
├── baseline_pretrained.yaml
└── finetune_ir50.yaml

notebooks/
├── 00_setup.ipynb                 # bootstrap cell only
├── 10_data_exploration.ipynb
├── 20_baseline_eval.ipynb
└── 90_walkthrough.ipynb           # ← the demo artifact

runs/<run_id>/                     # one directory per run, git-ignored
├── config.resolved.yaml
├── manifest.json                  # git sha, pip freeze, seed, host, timestamps
├── checkpoints/{last.pt, best.pt}
├── embeddings/{probe.npy, gallery.npy}
├── metrics.json
└── log.jsonl

tests/
├── test_protocol.py               # ← the most important test in the repo
├── test_checkpoint_roundtrip.py
└── test_metrics.py

pyproject.toml                     # package metadata + pinned deps
requirements.lock.txt              # exact pins for notebook environments
```

### Structure Rationale

- **`lrfr/` is a package, not a folder of scripts.** Everything importable, nothing executed at import time. This is what makes the same code run under `python scripts/03_train.py` and inside a notebook cell.
- **`eval/` never imports `train/`.** This is the hard boundary that makes the eval-first build order possible and keeps "score any checkpoint, including an off-the-shelf one" true by construction. Enforce it with a one-line test that greps for the import.
- **`eval/protocol.py` is frozen and tested.** A silently wrong protocol invalidates every number the project ever produces — that is the single failure mode that kills the stated Core Value. It gets its own test file and is not edited casually.
- **`scripts/` are argparse shims, ~20 lines each.** If a script grows logic, that logic belongs in `lrfr/`.
- **`runs/<run_id>/` is the unit of reproducibility.** Config + environment manifest + checkpoints + embeddings + metrics travel together. A run directory is self-describing.
- **`notebooks/` contain narrative, not pipeline.** Multiple ML research templates state this rule explicitly to stop experimental code polluting the pipeline.

---

## Architectural Patterns

### Pattern 1: Thin notebook, thick module (the duality)

**What:** Notebooks contain a fixed bootstrap cell, then only calls into `lrfr` plus markdown narrative. No function definitions, no training loops, no metric math.

**The bootstrap mechanism — what actually works.** Three candidate mechanisms, with a clear winner:

| Mechanism | Verdict |
|-----------|---------|
| `sys.path.insert(0, repo_root)` | **Use this.** Effective immediately, no kernel restart, composes with `%autoreload 2` so edits to `lrfr/` are picked up live. |
| `%pip install -e .` | Avoid for the project's own package. Editable installs in Colab commonly require a runtime restart before the package imports, and there are long-standing `colabtools` issues where editable installs are missing from `pip list` or raise `ModuleNotFoundError`. A required restart mid-notebook breaks the demo narrative. |
| `%run script.py` | Reject. Executes into the notebook namespace; not an import mechanism; makes cells order-dependent and unrepeatable. |

Use `%pip install -r requirements.lock.txt` for *third-party* dependencies (`%pip`, not `!pip`, so the install targets the notebook kernel), and `sys.path` for *your own* package.

**The one bootstrap cell** (identical in every notebook; the only duplicated code in the project):

```python
# --- GSD bootstrap: identical in every notebook ---
import os, sys, subprocess, pathlib

REPO_URL  = "https://github.com/<user>/lrfr.git"
REPO_NAME = "lrfr"

def _find_repo():
    for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]:
        if (p / REPO_NAME / "__init__.py").exists():
            return p
    return None

root = _find_repo()
if root is None:                                  # hosted notebook: clone
    base = "/content" if "google.colab" in sys.modules else "/kaggle/working"
    root = pathlib.Path(base) / REPO_NAME
    if not root.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(root)], check=True)
    else:
        subprocess.run(["git", "-C", str(root), "pull", "--ff-only"], check=True)
    get_ipython().run_line_magic("pip", f"install -q -r {root}/requirements.lock.txt")

sys.path.insert(0, str(root))
get_ipython().run_line_magic("load_ext", "autoreload")
get_ipython().run_line_magic("autoreload", "2")

import lrfr
from lrfr.env import resolve_env
ENV = resolve_env()          # detects colab|kaggle|local, mounts Drive, resolves paths
print(lrfr.__file__, ENV)
```

**Why `_find_repo()` walks upward:** the same cell works when the notebook is opened locally from inside the repo (finds it, no clone) and when opened fresh on Colab/Kaggle (clones it). One cell, three environments.

**Version control of notebooks:** pair each notebook with a `py:percent` text file via Jupytext. The `.py` is the reviewable, diffable source of truth; `jupytext --sync` regenerates the `.ipynb`. This keeps notebook *narrative* under meaningful version control without committing execution-count churn — and the `.ipynb` remains the shippable demo artifact.

**Trade-offs:** `sys.path` manipulation is mildly unhygienic and won't work if the package is ever published to PyPI-style distribution. For a portfolio repo consumed by `git clone`, that cost is zero. `autoreload 2` occasionally fails to reload dataclasses/enums cleanly — restart the kernel when a schema changes.

---

### Pattern 2: The checkpoint is a complete resumable state object

**What:** A single serialized object that captures *everything* needed to make the continuation of training statistically identical to an uninterrupted run. Not "the model weights."

**Why it is architectural, not incidental:** on free-tier compute, resume happens more often than completion. If resume is retrofitted, every recorded loss curve is a lie (duplicated or skipped samples, reset momentum, reset scaler scale, re-warmed LR), and reproducibility — the project's stated Core Value — fails.

**The complete state inventory.** Anything omitted here is a silent divergence on resume:

| Slot | Why it must be saved | Consequence if omitted |
|------|---------------------|------------------------|
| `backbone.state_dict()` | The learned features | Obvious |
| `margin_head.state_dict()` | Class-centre matrix; it *is* learned parameters | Resume silently re-initializes class centres → loss spike, wasted epochs |
| `optimizer.state_dict()` | Momentum / Adam moments *and* per-group LR | Momentum reset → visible loss bump; wrong LR if scheduler isn't also restored |
| `scheduler.state_dict()` | `last_epoch` / step counter | LR schedule restarts (re-warmup) → curve is not comparable |
| `scaler.state_dict()` (AMP `GradScaler`) | The loss-scale value and growth counter | Scale restarts at 65536 → a burst of skipped/inf steps after every resume |
| `epoch`, `global_step`, `samples_seen` | Where in the schedule we are | Cannot compute anything downstream correctly |
| `torch.get_rng_state()` | CPU RNG (augmentation, dropout on CPU) | Different augmentation stream |
| `torch.cuda.get_rng_state_all()` | GPU RNG (dropout, any GPU-side randomness) | Different dropout masks |
| `numpy.random.get_state()` | numpy-based augmentation/sampling | Different batches |
| `random.getstate()` | Python `random`, used by many transform libs | Different augmentation |
| `sampler.state_dict()` (custom) | Which identities/images remain in the current epoch's permutation | Samples re-presented or skipped within the resumed epoch |
| `best_metric`, `best_step` | Model-selection bookkeeping | `best.pt` gets overwritten by a worse model after resume |
| `config_hash`, `git_sha` | Guard against resuming into a *different* configuration | Silent config drift — the worst reproducibility bug, because nothing errors |

```python
@dataclass
class CheckpointState:
    # --- identity / guards ---
    run_id: str; git_sha: str; config_hash: str; format_version: int = 1
    # --- position ---
    epoch: int = 0; global_step: int = 0; samples_seen: int = 0
    # --- learned state ---
    backbone: dict = None; margin_head: dict = None
    optimizer: dict = None; scheduler: dict = None; scaler: dict = None
    # --- stochastic state ---
    rng_torch_cpu: bytes = None; rng_torch_cuda: list = None
    rng_numpy: tuple = None; rng_python: tuple = None
    sampler: dict = None
    # --- selection ---
    best_metric: float = float("-inf"); best_step: int = -1
```

**Atomic write is mandatory, not optional.** A preemption during `torch.save` to Google Drive produces a truncated file, and the *next* session then fails to resume — losing the entire run. Always: write to `last.pt.tmp`, `flush()` + `os.fsync()`, then `os.replace()` onto `last.pt`. Keep `last.pt` and `prev.pt` (rotate on successful write) so a corrupt newest file still leaves a valid fallback. Verify on load with a `torch.load` inside a `try` that falls back to `prev.pt`.

**Mid-epoch vs epoch-boundary resume — the honest trade-off.** PyTorch's `DataLoader` and `Sampler` base classes do **not** expose `state_dict`/`load_state_dict` (a long-standing open issue), so batch position within an epoch is not natively recoverable. Two viable designs:

| Design | Cost | Fidelity | Recommendation |
|--------|------|----------|----------------|
| **Epoch-boundary only** | Lose up to one epoch of work on preemption | Exact *if* you seed per epoch: `epoch_seed = base_seed + epoch`, reconstructing the sampler permutation deterministically | **Use this — but only if an epoch is short.** |
| **Step-level, custom sampler state** | Sampler must expose the remaining index permutation + cursor; worker RNG must be seeded from `(base_seed, epoch, worker_id)` | Exact, including intra-epoch position | Adopt if epochs exceed ~15 min |
| **`torchdata` `StatefulDataLoader`** | Extra dependency; API still beta | Handles loader state for map-style datasets | Fallback if hand-rolling proves fiddly |

**The decisive project-specific fact:** the TinyFace training split is only **7,804 images / 2,570 identities**. At 112×112 with an IR-50 on a T4, an epoch is on the order of a minute. **Epoch-boundary checkpointing is therefore sufficient and correct**, and the added complexity of mid-epoch resume is not warranted. Design the sampler to be *seeded per epoch* (so the permutation is reconstructable) and *expose* a `state_dict` hook — leave the hook unimplemented until an epoch actually gets long. Save every epoch; that is cheap.

**Where checkpoints live.** A `Storage` interface with three adapters, selected by `lrfr.env`:

| Host | Durable target | Mechanism | Gotcha |
|------|----------------|-----------|--------|
| Colab | Google Drive (`/content/drive/MyDrive/lrfr/runs/`) | `drive.mount()` | Network FS with high per-file latency — fine for a handful of ~200 MB checkpoints, terrible for thousands of small files. Never point the *dataset* loader at Drive. |
| Kaggle | Kaggle Dataset | Write to `/kaggle/working`, then **Save & Commit** (Quick Save does not reliably preserve output), publish as a Dataset, re-attach as input next session | `/kaggle/working` is session-scoped; committing is a manual step and is easy to forget. Sessions cap around 12h. |
| Either | HuggingFace Hub (private repo) | `huggingface_hub.upload_file(..., run_as_future=True)` | Best cross-platform option: same URL from Colab *and* Kaggle, non-blocking background upload so training isn't stalled. Licensing caveat: TinyFace is research-only, so **never** push data or data-derived embeddings — weights only, and check the DUA first. |

**Opinion:** write locally (fast, always works), then mirror asynchronously to the durable store. Local write is on the critical path; remote sync is not. Recommended primary durable store: **Google Drive if you commit to Colab; HuggingFace Hub private repo if you want portability across Colab and Kaggle.** Pick one and make it the default in config — don't support all three equally.

---

### Pattern 3: The `Embedder` interface — evaluation decoupled from training

**What:** The eval subsystem depends on exactly one thing: something that maps images to normalized vectors.

```python
class Embedder(Protocol):
    dim: int
    def embed(self, images_uint8: np.ndarray, batch_size: int) -> np.ndarray: ...
    #        (N,H,W,3)                                       -> (N, dim) float32, L2-normed
```

**Why this is the load-bearing seam of the whole project:**
- A pretrained off-the-shelf backbone satisfies it → **zero-training baseline on day one**.
- A fine-tuned checkpoint satisfies it → same code scores it.
- A super-resolution front-end plus a backbone satisfies it → the SR-hurts-recognition hypothesis noted in PROJECT.md becomes a **one-line config swap and a single eval run**, rather than a separate pipeline.
- An ensemble or a flip-fusion wrapper satisfies it → composition without touching the scorer.

**Three-stage separation inside `eval/`,** each writing a durable artifact:

```
embed.py   :  Embedder + protocol image list  →  runs/<id>/embeddings/all.npy      (N, D)
score.py   :  embeddings + protocol indices   →  runs/<id>/ranks.npy               (P,)  int32
metrics.py :  ranks + labels                  →  runs/<id>/metrics.json
```

The reference implementation (AdaFace `validation_lq/tinyface_helper.py`) confirms this shape: features are extracted **once for the union of all images**, then `test_identification()` merely *slices* that matrix into `feat_probe` and `feat_gallery` by index. Extraction and scoring are already separate stages there — mirror it.

**The payoff:** embedding extraction is the expensive GPU stage (~161.6k images, minutes on a T4). Caching it to `.npy` means iterating on metric definitions, distractor subsets, flip-fusion strategy, or score normalization costs **seconds, not GPU time** — and can be done on CPU after the GPU session dies. This is a direct free-tier survival feature.

---

### Pattern 4: Chunked scoring — never materialize P×G

**What:** Compute the similarity matrix in probe-chunks and reduce immediately to per-probe ranks; never hold the full matrix.

**The arithmetic at TinyFace scale:**

| Quantity | Size |
|----------|------|
| Probe images | ~3,728 |
| Gallery match | ~4,443 |
| Distractors | 153,428 |
| **Gallery total (G)** | **~157,871** |
| All eval images (N = P + G) | ~161,599 |
| Embedding matrix, 512-d fp32 | 161,599 × 512 × 4 B ≈ **331 MB** (fits GPU and RAM easily) |
| **Full similarity matrix P×G fp32** | 3,728 × 157,871 × 4 B ≈ **2.35 GB** |
| `argsort` of that matrix (int64) | **+4.7 GB** ← this is what actually OOMs Colab |

Materializing the score matrix is survivable at 2.35 GB; **sorting it is not**, and neither is the naive `labels_probe[:,None] == labels_gallery[None,:]` boolean matrix (+589 MB) held simultaneously.

**The key insight: Rank-N does not require a sort.** For each probe, the rank of its true mate is
`rank = 1 + count(gallery_scores > best_mate_score)` (with a documented tie-breaking rule). That is an O(G) reduction per probe with O(1) extra memory.

```python
def probe_ranks(feat_probe, feat_gallery, lbl_probe, lbl_gallery, chunk=256, device="cuda"):
    """Returns rank (1-based) of each probe's best true mate. Never materializes P x G."""
    G = torch.from_numpy(feat_gallery).to(device).half()          # (G, D) ~158 MB fp16
    lg = torch.from_numpy(lbl_gallery).to(device)
    ranks = np.empty(len(feat_probe), dtype=np.int32)
    for i in range(0, len(feat_probe), chunk):
        P = torch.from_numpy(feat_probe[i:i+chunk]).to(device).half()
        S = P @ G.T                                               # (chunk, G) ~162 MB fp32-equiv
        mate = lg[None, :] == torch.from_numpy(lbl_probe[i:i+chunk]).to(device)[:, None]
        best_mate = torch.where(mate, S, torch.full_like(S, -2.0)).max(dim=1).values
        ranks[i:i+chunk] = (1 + (S > best_mate[:, None]).sum(1)).cpu().numpy()
        del S, mate
    return ranks
```

Peak GPU memory: gallery (158 MB fp16) + one chunk (~162 MB) ≈ **0.4 GB** instead of 7 GB. Rank-1 and Rank-20 then fall out of a single `ranks` vector: `rank_at(n) = (ranks <= n).mean()`. Bootstrap confidence intervals also come free from resampling `ranks` — cheap, and a meaningful credibility signal for a portfolio result.

**Trade-off:** you lose the ability to inspect arbitrary score distributions afterward. Mitigate by *also* saving, per probe, the top-K (K=50) gallery indices and scores — a (P, 50) array is ~1.5 MB and supports every qualitative failure analysis the notebook needs.

**Protocol caveat to pin down explicitly:** the reference TinyFace code path uses a `DIR_FAR()` function (open-set detection-and-identification rate at a false-accept rate) with distractors labelled `-100`, whereas most papers headline plain closed-set Rank-1/Rank-20 CMC over gallery+distractors. **These are different numbers.** The harness must implement whichever the official/reference code does, and the notebook must state which it reports. Getting this wrong is the highest-severity architectural risk in the project.

---

### Pattern 5: Typed config + run manifest (reproducibility as a data structure)

**What:** A Python `@dataclass` schema is the contract; a YAML file supplies values; `OmegaConf` merges, validates, allows CLI dotted overrides, and serializes the *resolved* result into the run directory.

```python
@dataclass class DataCfg:  root: str = "???"; input_size: int = 112; cache: str = "cache/"
@dataclass class ModelCfg: backbone: str = "ir50"; pretrained: str = "webface4m"; emb_dim: int = 512
@dataclass class LossCfg:  name: str = "arcface"; margin: float = 0.4; scale: float = 64.0
@dataclass class TrainCfg: epochs: int = 30; batch_size: int = 128; k_per_id: int = 4
                           lr: float = 1e-3; amp: bool = True; ckpt_every_epochs: int = 1
@dataclass class Cfg:      seed: int = 1337; run_id: str = "???"
                           data: DataCfg = ...; model: ModelCfg = ...
                           loss: LossCfg = ...; train: TrainCfg = ...

cfg = OmegaConf.merge(OmegaConf.structured(Cfg),
                      OmegaConf.load("configs/finetune_ir50.yaml"),
                      OmegaConf.from_cli())          # also works from a notebook: from_dotlist([...])
```

**Verdict on the options, for *this* project:**

| Option | Verdict |
|--------|---------|
| Hardcoded constants | Insufficient — no per-run record, so results aren't reproducible. Fails the Core Value. |
| **Dataclass schema + YAML + OmegaConf** | **Recommended.** ~40 lines. Type validation (`ValidationError` on schema mismatch), CLI overrides, `OmegaConf.save()` of the resolved config, and — crucially — **works identically inside a notebook** via `from_dotlist`. |
| Full Hydra | Overkill here, and actively awkward: Hydra's `@hydra.main` decorator and working-directory rewriting are a known friction point inside notebooks, which is precisely where the demo artifact lives. Its real payoff (multirun sweeps, config groups) isn't needed for a handful of configurations. |

**Reproducibility is more than the config.** Write a `runs/<id>/manifest.json` per run containing: resolved config, `config_hash`, git commit SHA, `git status --porcelain` (dirty-tree flag), `pip freeze` output, the seed, the host (`colab`/`kaggle`), GPU name, torch/CUDA versions, and start/end timestamps. Seed with a single `seed_everything(seed)` covering `random`, `numpy`, `torch`, `torch.cuda`, plus `torch.backends.cudnn.deterministic` and a `worker_init_fn` derived from `(seed, epoch, worker_id)`. Be honest in the notebook that full bitwise determinism on GPU with AMP and cuDNN autotuning is *not* achievable — record seeds and report run-to-run variance instead of claiming determinism you don't have.

---

### Pattern 6: In-RAM dataset, resize on the fly

**What:** Decode the entire aligned dataset once into a contiguous `uint8` array; the `Dataset` indexes that array; resizing to model input happens in the transform.

**Why (project-specific, and it inverts the usual advice):**
- The whole TinyFace archive is on the order of 150–200 MB. Decoded at native ~20×16, all 169k images occupy roughly a few hundred MB. **It all fits in RAM.**
- The standard face-recognition answer (MXNet RecordIO, LMDB, WebDataset, DALI) exists to stream millions of 112×112 images off disk. That machinery is dead weight here and adds a preprocessing stage that can be interrupted.
- The one real I/O trap remains: **thousands of small files on Google Drive are pathologically slow** in Colab, because each access is a network round-trip. Handle it once, in L0/L1: keep the dataset on Drive as a **single archive**, copy that archive to local `/content` (or `/kaggle/input`) at session start, decode to a `.npy`, and never touch Drive again during training.

**Pre-resize or resize on the fly?** Store the aligned cache **at native/near-native size**; upsample to the backbone's 112×112 in the transform. Reason: pre-resizing 161,599 images to 112×112×3 uint8 produces a **6.1 GB** cache — 20× larger than the source and no longer RAM-resident, purely to avoid an interpolation that costs microseconds. Pre-resizing also *bakes in* the interpolation choice, and interpolation mode is a legitimate experimental variable in LR face recognition (bicubic vs bilinear vs Lanczos measurably affects accuracy). Keep it in the transform where it can be swept.

**Augmentation for native LR data — the design constraint.** The whole premise of the project (per PROJECT.md) is that native degradation ≠ synthetic downsampling. That has a direct architectural consequence: the augmentation module must be **split into two named groups** so their contributions are separable in ablations:

| Group | Contents | Rationale |
|-------|----------|-----------|
| `geometric` (always on) | Horizontal flip; small rotation ±10–15°; small translate/scale jitter | Standard, low-risk, universally used in face preprocessing |
| `photometric` (always on) | Brightness/contrast jitter | Cheap, matches uncontrolled capture |
| `degradation` (**ablate explicitly**) | Gaussian/motion blur, JPEG compression, additive noise, downsample-then-upsample — applied probabilistically (~0.5 each) | This is the literature's HR→LR simulation recipe. On *natively* LR data it may be redundant or actively harmful, since the images are already degraded. Treat as a hypothesis with an on/off config flag, not a default. |

**Do not build a face detector or landmark aligner.** Landmark detection at 20×16 px is unreliable, and TinyFace ships detected crops (with pre-aligned versions obtainable from the authors). `data/cache.py` should support "pass-through" as its default alignment mode and treat MTCNN alignment as an optional, cached, offline stage that records per-image success/failure in the manifest.

---

## Data Flow

### End-to-end, with explicit boundaries

```
[QMUL DUA granted]
      │
      ▼  L0 · acquire.py  ── writes once, idempotent ──────────────────────┐
  tinyface.zip on persistent storage  +  sha256  +  provenance.json        │
      │                                                                     │
      ▼  session start: copy archive → LOCAL disk (never read Drive in loop)│
  /content/data/tinyface/**                                                 │
      │                                                                     │
      ▼  L1 · manifest.py            BOUNDARY: pixels ↛ upstream            │
  manifest.parquet   (path, split, identity_label, role∈{train,probe,       │
                      gallery_match,distractor})                            │
      │                                                                     │
      ▼  L1 · cache.py (align/pass-through, decode once)                    │
  images_train.npy (uint8)   images_eval.npy (uint8)   index.json           │
      │                                    │                                │
      ├────────────── TRAIN PATH ──────────┼──────── EVAL PATH ─────────────┤
      ▼                                    │                                │
  L3 · PKIdentitySampler → DataLoader      │                                │
      ▼  transforms (resize→112, aug)      │                                │
  batch (B,3,112,112) + labels             │                                │
      ▼                                    │                                │
  L2 · backbone → embedding head → z (B,512)                                │
      ▼                                    │                                │
  L2 · margin head (z, label) → logits → CE loss                            │
      ▼                                    │                                │
  L3 · AMP backward → step → scheduler                                      │
      ▼  every epoch                       │                                │
  ═══ CHECKPOINT BOUNDARY ═══════════════  │                                │
  CheckpointState → last.pt.tmp → fsync → os.replace → last.pt              │
                  → async mirror to Drive / HF Hub                          │
      │                                    │                                │
      └──── (resume reads last.pt) ────┐   │                                │
                                        │  │                                │
      ┌─────────────────────────────────┘  │                                │
      ▼  ANY checkpoint, or any pretrained backbone, or an SR+backbone stack │
  L4 · Embedder (backbone + emb head only; margin head DISCARDED)            │
      ▼  embed.py                                                            │
  ═══ EMBEDDING BOUNDARY ═══  embeddings/all.npy  (161,599 × 512 fp32/fp16)  │
      ▼  score.py (chunked, protocol.py supplies indices+labels)             │
  ranks.npy (P,)  +  topk.npy (P,50) for failure analysis                    │
      ▼  metrics.py (pure numpy on ranks)                                    │
  metrics.json  { rank1, rank5, rank20, cmc[], dir@far, ci95 }               │
      ▼  L5 · registry.py                                                    │
  results.csv (one row per run)  →  figures.py  →  notebooks/90_walkthrough  │
```

### The four boundaries that matter

| # | Boundary | Contract | Why it earns its keep |
|---|----------|----------|----------------------|
| 1 | **raw ↛ cache** (`cache.py`) | Downstream sees `uint8` arrays + an index; never a filesystem path | Makes training I/O-free and Drive-latency-immune; makes the cache re-buildable and checksummable |
| 2 | **model ↛ loss** (`heads.py`) | Backbone+head emit embeddings only; margin head is a separate module with its own `state_dict` | Lets `eval/` load a checkpoint and ignore the margin head entirely; lets you swap ArcFace→AdaFace without touching the backbone |
| 3 | **train ↛ eval** (`checkpoint.py`) | The only thing crossing is a file on disk containing a `state_dict` | Evaluation runs in a *different session*, on a *different host*, possibly on CPU, against checkpoints it did not produce |
| 4 | **embed ↛ score** (`all.npy`) | A float array plus a protocol index | Metric iteration costs seconds instead of GPU minutes; survives session death; enables scoring third-party embeddings |

---

## Scale & Memory Considerations

Framed as "what breaks first on a free T4/P100", not "how many users".

| Concern | At this project's scale | What breaks first | Fix |
|---------|------------------------|-------------------|-----|
| Dataset size on disk | ~150–200 MB total | Nothing | Keep it as one archive; copy to local disk per session |
| Training set in RAM | 7,804 imgs; ~294 MB even at 112×112 uint8 | Nothing | Load fully into RAM; no disk I/O in the loop |
| Eval set in RAM | 161,599 imgs; **6.1 GB if pre-resized to 112×112** | **Colab RAM (~12 GB)** | Cache at native size; resize in transform; or stream eval in shards |
| Embedding matrix | 161,599 × 512 fp32 = 331 MB | Nothing | Optionally store fp16 (166 MB) |
| **Similarity matrix** | **P×G fp32 = 2.35 GB; +4.7 GB if argsorted** | **GPU VRAM, then host RAM** | **Chunk over probes; reduce to ranks without sorting (Pattern 4)** |
| Margin-head classifier | 2,570 identities × 512 = tiny | Nothing | Plain FC head. **Do not use Partial FC** — it solves a million-identity problem you don't have |
| Batch size | IR-50 @112×112, AMP, T4 16 GB | VRAM around batch 256–512 | AMP + gradient accumulation; keep effective batch a multiple of `k_per_id` |
| Wall-clock per epoch | 7,804 images ≈ ~1 min on a T4 | Nothing | This is why epoch-boundary checkpointing suffices |
| Session lifetime | Colab: unbounded disconnect risk; Kaggle: ~12 h cap | **The session itself** | Checkpoint every epoch; async mirror; `--resume auto` as the default, not a flag |

**First bottleneck:** the similarity matrix — it is the only place this project can plausibly OOM, and it hits during *evaluation*, i.e. right when you're trying to produce the headline number. Solve it in the first version of the scorer, not after the first crash.

**Second bottleneck:** session preemption during a long training run. Solved structurally by Pattern 2, not by luck.

---

## Anti-Patterns

### AP1: Logic in the notebook

**What people do:** Define the training loop, the metric, and the transforms in notebook cells; later "port them to scripts."
**Why it's wrong:** The port never happens or happens wrong, the notebook and scripts silently diverge, and the reported number can no longer be attributed to any code. It defeats the project's stated Core Value directly.
**Instead:** Notebook cells call `lrfr.*`. If you prototype in a cell, move it into the package *in the same sitting* and re-run the cell against the imported version.

### AP2: Checkpointing only model weights

**What people do:** `torch.save(model.state_dict(), "model.pt")`.
**Why it's wrong:** Resume restarts momentum, the LR schedule, the AMP loss scale, and the augmentation RNG stream, and drops the margin head's class centres entirely. The resumed run is a *different experiment* wearing the same run ID. Loss curves show characteristic post-resume spikes that are easy to misread as a training problem.
**Instead:** The full `CheckpointState` inventory in Pattern 2, written atomically.

### AP3: Non-atomic checkpoint writes to a network filesystem

**What people do:** `torch.save(state, drive_path)` directly.
**Why it's wrong:** Preemption or a Drive hiccup mid-write leaves a truncated file. The next session cannot resume and the entire run is lost — the exact failure the checkpointing was supposed to prevent.
**Instead:** local temp → `fsync` → `os.replace` → async mirror to remote; keep `prev.pt`; verify on load with a fallback.

### AP4: Reading the dataset from Google Drive during training

**What people do:** Point an `ImageFolder` at `/content/drive/MyDrive/tinyface/`.
**Why it's wrong:** Each of ~169k file opens is a network round-trip. Epochs that should take a minute take hours, and the session dies before finishing one. This is one of the most-reported Colab performance failures.
**Instead:** One archive on Drive → copy to local disk once per session → decode to `.npy` → train from RAM.

### AP5: Writing the evaluation protocol inline in the training script

**What people do:** Compute Rank-1 on a held-out slice inside the training loop and call it the result.
**Why it's wrong:** You cannot then score a pretrained model, cannot re-score an old checkpoint, cannot audit the protocol independently, and cannot verify your harness against a published number. Protocol bugs become undetectable, and an undetected protocol bug means the headline number is fiction.
**Instead:** `eval/` is standalone and never imports `train/`. Training may *call* `eval.runner.evaluate()` on a subset for monitoring, but the reported number always comes from the standalone path.

### AP6: Importing the scale machinery of large-scale FR repos

**What people do:** Copy `arcface_torch` wholesale — Partial FC, DALI, DDP, RecordIO.
**Why it's wrong:** All of it exists for millions of identities on multi-GPU clusters. Here it's ~2,570 identities on one T4. Every one of those components adds a failure mode and an interruption-recovery problem for zero benefit.
**Instead:** Borrow the *structure* (backbone / head / config separation), not the *scale machinery*.

### AP7: A super-resolution front-end as a fixed pipeline stage

**What people do:** Hard-wire SR before the backbone because "it should help."
**Why it's wrong:** The literature is sceptical (SR can hallucinate non-identity-preserving detail), and PROJECT.md flags this explicitly. Hard-wiring it makes the hypothesis untestable.
**Instead:** SR is an optional `Embedder` decorator (Pattern 3). Testing "does SR help?" becomes a config flag plus one eval run — turning a counterintuitive prior into a measured, reportable result, which is exactly the kind of finding this portfolio project wants.

### AP8: Reporting a single number with no interval

**What people do:** "Rank-1: 61.3%".
**Why it's wrong:** Without a seed, an interval, or run-to-run variance, the number isn't verifiable — and PROJECT.md says an unverifiable number is a failed project.
**Instead:** Report Rank-1/Rank-20 with a bootstrap 95% CI over probes (free once you have `ranks.npy`), the seed, the config hash, and the git SHA.

---

## Suggested Build Order

**Dependency graph:**

```
 A. Repo skeleton + config + env detection + bootstrap cell
        │
        ├──▶ B. Storage + checkpoint round-trip     (no model needed)
        │
        └──▶ C. Acquisition + manifest + cache
                    │
                    ▼
             D. PROTOCOL module (indices, labels, roles)   ← FROZEN, TESTED
                    │
                    ▼
             E. EVAL HARNESS  (Embedder → embed → score → metrics)
                    │
                    ▼
             F. ★ CALIBRATION GATE ★  reproduce a published number
                    │                  with published weights
                    ▼
             G. Zero-training baseline (pretrained backbone, no fine-tuning)
                    │
                    ├──▶ H. Ablations that need no training
                    │        (SR on/off, flip fusion, interpolation, input size)
                    ▼
             I. Training engine  (needs B, C, and E for model selection)
                    │
                    ▼
             J. Fine-tuning runs → checkpoints → (re-uses E unchanged)
                    │
                    ▼
             K. Report + annotated notebook
```

### Argument: build the evaluation harness **before** the training pipeline

**Verdict: yes, unambiguously — and the strongest reason is not the one people usually give.**

1. **It converts the project's highest risk from unmeasurable to measurable.** The single failure mode that destroys the stated Core Value is a subtly wrong protocol. Building eval first, and gating on step F, means the protocol is *proven correct against an external reference* before a single training hour is spent. Build it after, and every number you produce is conditional on an unaudited assumption.

2. **The calibration gate (F) is only possible in this order, and it is the project's single highest-credibility artifact.** Published AdaFace IR-101/WebFace4M results on TinyFace are **Rank-1 ≈ 72.1%, Rank-5 ≈ 74.5%**. Load those public weights, run your harness, and check you land on those numbers. If you do, your harness is correct and *every* subsequent number inherits that credibility. If you don't, you've found a protocol bug at the cheapest possible moment. For a portfolio project whose thesis is rigour, "I validated my evaluation harness against published results before trusting it" is worth more than several points of Rank-1.

3. **It yields a real result in week one.** A pretrained backbone plus the eval harness produces a defensible TinyFace Rank-1 with zero training. That is simultaneously: the baseline to beat, proof the pipeline works end to end, insurance against the timeline slipping, and — if training never converges — still a shippable project.

4. **It makes the "compare approaches" requirement executable rather than literary.** PROJECT.md requires comparing LR approaches with documented tradeoffs, and specifically flags the SR-hurts-recognition prior. With the harness in place, each comparison is an `Embedder` variant plus one eval run (step H) — measurements, not a literature summary. Without it, the comparison stays a paraphrase of papers.

5. **It protects the scarcest resource: uninterrupted GPU minutes.** Training without a scorer produces checkpoints you cannot rank, so you cannot select a model and cannot tell improvement from noise. On preemptible free compute, that wastes the one thing you cannot buy more of.

6. **Eval fits comfortably inside one session; training does not.** Embedding ~161.6k tiny images through an IR-50 is a few GPU-minutes. Building eval first means your first end-to-end success happens well inside a single session, before you've had to solve resume — which de-risks the sequencing itself.

**The honest counter-argument, and its answer.** Eval-first depends on the dataset, and dataset access is the project's gated risk (QMUL DUA may take days or be refused). Answer: **build steps D–E against a stand-in first.** The protocol module's interface is `(indices, labels, roles)` — synthesize a fake protocol with the same *shape* (P=3.7k probes, G=158k gallery, 2,569 identities, `-100` distractors) from random embeddings and assert the metrics code returns known-correct answers on constructed cases (all-correct → Rank-1 = 1.0; all-mates-ranked-last → Rank-1 = 0.0; a hand-computed 5×8 example). This makes E fully testable **during** the DUA wait, and turns dead time into completed work. Only step F genuinely requires the real data.

**What must exist before what — the non-negotiables:**

| Before you can build… | You need… | Because |
|----------------------|-----------|---------|
| Anything in a notebook | A (bootstrap + env detection) | Every notebook cell starts with it |
| The cache | C's manifest | The cache's row order *is* the manifest's row order; the protocol indexes into it |
| The scorer | D (protocol) | Scoring is meaningless without knowing which rows are probes |
| The training loop | B (checkpointing) | Retrofitting resume is the failure mode PROJECT.md names explicitly |
| Model selection | E (eval) | "Best" is undefined without a metric |
| Any claim about SR / augmentation | E + G | A claim without a baseline is an opinion |
| The walkthrough notebook | Everything | It is a thin narrative client over the whole stack |

**Suggested phase mapping (5 phases):**

| Phase | Contents | Ends when |
|-------|----------|-----------|
| 1 · Foundations | A, B, plus the checkpoint round-trip test on a toy model | A dummy training run survives a simulated kill and resumes with identical loss trajectory |
| 2 · Data & protocol | C, D, and E tested against a synthetic protocol | Metrics code passes hand-computed cases; runs without the real dataset |
| 3 · Baseline & calibration | F, G, H | Published number reproduced (±tolerance); zero-training baseline recorded in `results.csv` |
| 4 · Training | I, J | Fine-tuned checkpoint beats (or documentedly fails to beat) the baseline, with resume exercised for real |
| 5 · Report | K | Annotated notebook runs top-to-bottom on a fresh Colab session from a clean clone |

**Research flag:** Phase 3 carries the most hidden risk — the exact TinyFace protocol variant (open-set `DIR@FAR` vs closed-set CMC, distractor handling, flip-fusion convention) must be pinned against the official evaluation code, not inferred from papers. Budget deeper research there.

---

## Integration Points

### External services

| Service | Integration pattern | Gotchas |
|---------|--------------------|---------| 
| **QMUL TinyFace** | Manual DUA → download link → one archive staged to persistent storage | Days of latency, may be refused. Research-only licence: **do not** publish images, embeddings, or possibly weights. Gate the project on this early; keep SCFace/SurvFace fallbacks behind the same `protocol.py` interface. |
| **Google Drive (Colab)** | `drive.mount('/content/drive')`; used for the dataset archive and checkpoint mirror | Network FS: fine for a few big files, catastrophic for many small ones. Mount can silently fail on re-auth — check the mount before writing. |
| **Kaggle Datasets** | Outputs in `/kaggle/working` → **Save & Commit** → publish as Dataset → attach as input next session | Quick Save does not reliably preserve outputs. ~12 h session ceiling. Committing is manual and easy to forget after a long run. |
| **HuggingFace Hub** | `create_repo(private=True)`; `upload_file(..., run_as_future=True)` for non-blocking checkpoint mirroring; `hf_hub_download` on resume | Best cross-platform option — same URL from Colab and Kaggle. Store the token as a Colab secret / Kaggle secret, never in the notebook. Weights only; check the DUA before uploading anything data-derived. |
| **Pretrained backbones** | Downloaded once, cached to persistent storage, loaded via `models/registry.py` | Pin the exact weight file and record its checksum in the run manifest — a silently different pretrained checkpoint invalidates the calibration gate. |

### Internal boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| `notebooks/` → `lrfr/` | Direct import after `sys.path` bootstrap | One-way. Nothing in `lrfr/` may import from `notebooks/`. |
| `scripts/` → `lrfr/` | Direct import; argparse → dataclass config | Scripts are ~20-line shims. |
| `lrfr/train/` → `lrfr/eval/` | Allowed (monitoring only) | Training may call `evaluate()` on a subset for model selection. |
| `lrfr/eval/` → `lrfr/train/` | **Forbidden** | Enforce with a test. This is what keeps eval standalone. |
| `lrfr/train/` → `lrfr/train/storage.py` | Interface (`put`/`get`/`exists`) | Host-specific behaviour confined to adapters; the trainer never mentions Drive or Kaggle. |
| `lrfr/models/` → anything | **Forbidden** | Models are pure: no I/O, no config globals, no filesystem. Makes them trivially testable and reusable in eval. |
| `lrfr/eval/protocol.py` → `lrfr/data/manifest.py` | Reads row order only | The protocol's indices are indices into the cached array. Changing manifest sort order silently invalidates every cached embedding — hash the manifest and record it in `metrics.json`. |

---

## Confidence & Gaps

| Area | Confidence | Basis |
|------|-----------|-------|
| Notebook/module duality mechanism | MEDIUM | Cross-verified across Colab tooling issues, community guides, and Jupytext docs; the `sys.path` > editable-install verdict is consistently reported but not from an official Google source |
| Checkpoint state inventory | MEDIUM | Corroborated by the PyTorch issue tracker (no `Sampler.state_dict`), HF Accelerate's documented `save_state` contents, and torchdata `StatefulDataLoader` docs |
| Free-tier persistence behaviour | MEDIUM | Multiple independent community reports (Kaggle Save-and-Commit requirement, Drive small-file latency); no official SLA exists to cite |
| TinyFace protocol shape & reference implementation | MEDIUM | Structure read from AdaFace `validation_lq/tinyface_helper.py`; counts cross-checked across the QMUL site and several papers |
| Memory arithmetic | HIGH | Direct arithmetic from the confirmed dataset counts |
| Build-order argument | MEDIUM | Reasoned from the above plus PROJECT.md constraints; an argument, not a citation |

**Open gaps for later, phase-specific research:**
- **Exact protocol variant.** Whether the headline number should be closed-set CMC Rank-1/20 over gallery+distractors or open-set DIR@FAR. Resolve against the official evaluation code shipped in the TinyFace download, not against papers. *Highest-severity open item.*
- **Precise probe / gallery-match split counts.** ~3,728 / ~4,443 are self-consistent and widely cited, but the authoritative split file ships with the dataset — read it, do not assume it.
- **Whether pre-aligned TinyFace crops are obtainable** under the DUA, or whether an alignment stage is genuinely required at 20×16.
- **Whether the `degradation` augmentation group helps or hurts** on natively LR data — designed here as an ablatable flag precisely because it is unknown.

---

## Sources

- QMUL-TinyFace official page — dataset statistics (5,139 IDs / 169,403 images / 20×16 avg): https://qmul-tinyface.github.io/ · LOW (single source, thin page)
- Cheng, Zhu, Gong, *Low-Resolution Face Recognition* (arXiv 1811.08965) — protocol, train/test split, 153,428 distractors: https://arxiv.org/pdf/1811.08965 · MEDIUM
- AdaFace `validation_lq/tinyface_helper.py` and `validate_tinyface.py` — reference `TinyFaceTest` structure, `init_proto`, `test_identification`, `DIR_FAR`, flip fusion: https://github.com/mk-minchul/AdaFace/tree/master/validation_lq · MEDIUM
- AdaFace published TinyFace results (IR-101/WebFace4M ≈ 72.13 R1 / 74.49 R5) — the calibration target · MEDIUM (secondary reporting; verify against the paper's table before gating on it)
- insightface `recognition/arcface_torch` — backbone/head/config separation, Partial FC rationale: https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch · MEDIUM
- PyTorch issue #36650, *state_dict/load_state_dict for DataLoader and Sampler*: https://github.com/pytorch/pytorch/issues/36650 · MEDIUM
- torchdata `StatefulDataLoader` tutorial: https://meta-pytorch.org/data/beta/stateful_dataloader_tutorial.html · MEDIUM
- HuggingFace Accelerate checkpointing guide — canonical state set (model, optimizer, scheduler, RNG, GradScaler): https://huggingface.co/docs/accelerate/en/usage_guides/checkpoint · MEDIUM
- `huggingface_hub` upload guide — `run_as_future` non-blocking upload, private repos: https://huggingface.co/docs/huggingface_hub/en/guides/upload · MEDIUM
- Kaggle discussions on `/kaggle/working` persistence and Save-and-Commit: https://www.kaggle.com/general/195770 · LOW (community)
- colabtools issue #2539, *pip install -e not appearing in pip list*: https://github.com/googlecolab/colabtools/issues/2539 · MEDIUM
- Colab I/O benchmarks and the many-small-files-on-Drive problem: https://sharkovsky.github.io/2020/09/18/colab-io-bench.html · LOW (community, dated but structurally still true)
- colabtools issue #1691, *Insanely slow data reading from Google Drive*: https://github.com/googlecolab/colabtools/issues/1691 · MEDIUM
- pytorch-metric-learning samplers docs — `MPerClassSampler` semantics: https://kevinmusgrave.github.io/pytorch-metric-learning/samplers/ · MEDIUM
- Jupytext paired-notebook docs (`ipynb,py:percent`): https://jupytext.readthedocs.io/en/latest/paired-notebooks.html · MEDIUM
- Hydra/OmegaConf structured-config patterns: https://florianwilhelm.info/2022/01/configuration_via_yaml_and_cli_with_hydra/ · MEDIUM
- ML research repo templates (cookiecutter-ml-research, CLAIRE-Labo python-ml-research-template): https://github.com/csinva/cookiecutter-ml-research · MEDIUM
- Chai et al., *Recognizability Embedding Enhancement for Very Low-Resolution Face Recognition* (CVPR 2023) — TinyFace protocol details, native vs synthetic LR: https://arxiv.org/pdf/2304.10066 · MEDIUM
- *Dive into the Resolution Augmentations and Metrics in Low Resolution Face Recognition* (arXiv 2302.05621) — degradation augmentation recipes: https://arxiv.org/pdf/2302.05621 · MEDIUM

---
*Architecture research for: low-resolution face recognition on free-tier notebooks*
*Researched: 2026-07-30*
