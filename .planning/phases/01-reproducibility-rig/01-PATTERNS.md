# Phase 1: Reproducibility Rig - Pattern Map

**Mapped:** 2026-07-30
**Files analyzed:** 19 to create
**Analogs found:** 0 / 19 (true greenfield — see below)

## Greenfield Declaration

**There are no in-repo analogs, and none can exist.**

Verified with a single repo-wide `find` excluding `.git/` and `.planning/`: the only non-planning file in the
repository is `.claude/CLAUDE.md`. There is no source package, no tests, no `pyproject.toml`, no config
directory, no notebooks. Phase 1 *is* the file that later phases copy from.

Consequence for the planner: every row below names a **convention to establish**, not a convention to match.
These conventions are drawn from `.planning/research/ARCHITECTURE.md` (the primary reference, which research
explicitly flagged as fully specifying this phase), plus `STACK.md` and `PITFALLS.md`. Where those documents
are prescriptive, the exact prescription is quoted here so the planner does not have to re-derive it.

Two structural boundaries below are load-bearing and must be made *natural by layout*, not by discipline:

| Boundary | Rule | Enforcement |
|----------|------|-------------|
| **`eval/` ↛ `train/`** | `lrfr/eval/` must never import from `lrfr/train/`. Reverse direction (`train/` → `eval/`) is allowed for monitoring only. | A one-line import-grep test lands in **Phase 3**. Phase 1 must create the directory split so the boundary is obvious, and must NOT put anything eval-shaped inside `train/`. `checkpoint.py` lives in `train/` but its *output file* is the only thing that crosses — eval reads a path, never an import. |
| **Storage adapter** | All persistent-path resolution goes through `lrfr/train/storage.py`'s interface. No caller anywhere ever writes the strings `/content/drive`, `/kaggle/working`, or a HF repo id. | Phase 1 convention. Callers receive paths from `env.resolve_env()` / the `Storage` object; host differences are confined to adapter subclasses. |

---

## File Classification

Derived from CONTEXT.md D-01..D-10 and `ARCHITECTURE.md` §"Recommended Project Structure".

| File to create | Role | Data flow (consumes → produces → who consumes it) | Analog | Convention it establishes |
|----------------|------|---------------------------------------------------|--------|---------------------------|
| `lrfr/__init__.py` | package marker | — → importable namespace → every notebook/script | none | Nothing executes at import time |
| `lrfr/config.py` | config schema | YAML + CLI/dotlist → resolved typed `Cfg` + `config_hash` → checkpoint guards, Phase 3 manifest | none | dataclass + OmegaConf, never Hydra |
| `lrfr/seeding.py` | seeding utility | `int` seed → global RNG state set; RNG state capture/restore → checkpoint slots 8–11 | none | One `seed_everything()`, four RNG streams, capture/restore symmetry |
| `lrfr/env.py` | host detection | runtime introspection → `Env` (host, local root, persistent root, device) → storage adapter, all notebooks | none | Detect once, resolve paths once, never re-detect at call sites |
| `lrfr/train/storage.py` | storage adapter | bytes + logical key → local atomic write + HF Hub mirror → checkpointer, Phase 2 cache, Phase 4 embedding bank | none | `LocalStore` base + `HFHubStore` mirror behind one `put/get/exists` interface |
| `lrfr/train/checkpoint.py` | checkpoint writer/loader | `CheckpointState` → `last.pt`/`prev.pt`/`best.pt` → resume loader, deferred v2 LoRA arm | none | Full 13-slot schema; atomic write; 3-slot rotation; `try`-load with `prev.pt` fallback |
| `lrfr/train/schedule.py` | factory | `Cfg` → optimizer + scheduler + warmup | none | Constructed from config only; no globals |
| `lrfr/models/heads.py` | model (margin head) | `(embedding, label)` → logits | none | Margin head is a **separate `nn.Module`** with its own `state_dict` — this is why slot 2 exists |
| `lrfr/models/__init__.py`, `lrfr/data/__init__.py`, `lrfr/eval/__init__.py` | package markers | — | none | Directories exist from day one so the `eval/`↛`train/` boundary is visible |
| `tests/test_checkpoint_roundtrip.py` | test | stub model + synthetic tensors → save → kill → resume → loss trajectory assertion | none | D-09: bit-identical on CPU, tolerance on GPU |
| `tests/conftest.py` | test fixture | — → stub model factory, tmp storage root | none | Stub is D-08 *structurally representative*, not a plain MLP |
| `tests/stub.py` (or fixture-inline) | stub model | synthetic tensors → loss | none | Tiny random backbone + **real margin head + AMP + scheduler** |
| `tests/test_seeding.py` | test | seed → two runs → equality | none | Proves capture/restore round-trips |
| `scripts/00_kill_resume_demo.py` | CLI shim | argparse → `lrfr.*` | none | ~20 lines, zero logic |
| `configs/base.yaml` | config values | — → merged into `Cfg` | none | YAML supplies values; the dataclass owns the schema |
| `notebooks/00_setup.ipynb` | notebook bootstrap | — → `ENV` printed | none | The one duplicated cell in the project (verbatim, every notebook) |
| `pyproject.toml` | package metadata | — → tooling config | none | Metadata + dev deps only; **not** the mechanism notebooks use to import |
| `requirements.lock.txt` | pin manifest | `pip freeze` → exact pins | none | Committed; regenerated per session and diffed |
| `.gitignore` | config | — | none | `runs/`, `data/`, `*.npy`, `*.pt`, notebook checkpoints. Imagery must be unable to enter git (D-03) |
| `.pre-commit-config.yaml` | hook config | staged `.ipynb` → stripped outputs | none | `nbstripout` — outputs can contain face crops (D-03) |

---

## Pattern Assignments (conventions to establish)

### `lrfr/env.py` — host detection

**Prescription source:** ARCHITECTURE.md lines 209, 289–297, 654–656; CONTEXT.md D-01/D-02.

D-02 is what makes this file small: because the durable store is HF Hub (identical on both hosts), `env.py`
reduces to a thin path lookup rather than two divergent code paths. Do **not** write a Drive-mount branch.

Host detection idiom (from the bootstrap cell, ARCHITECTURE.md line 209):
```python
"google.colab" in sys.modules          # → colab, local root /content
os.environ.get("KAGGLE_KERNEL_RUN_TYPE")  # → kaggle, local root /kaggle/working
# else → local
```

`resolve_env()` returns a frozen object exposing at minimum: `host`, `local_root`, `runs_root`, `device`,
`gpu_name`, `torch_version`. Everything downstream asks `ENV` — nothing re-detects.

**Version assertion belongs here** (STACK.md line 275: "Assert the version at the top of the notebook and
fail loudly if it changed"). Preinstalled pairs to assert against, never to install:

| Package | Expected |
|---------|----------|
| torch | 2.10.0 (`+cu12x`) |
| torchvision | 0.25.0 |
| numpy | 2.x (2.5.1) |
| scipy | ≥1.18 |

`pip install torch` is forbidden (STACK.md line 275). `huggingface_hub>=1.26` is the one thing Phase 1
genuinely installs — and note STACK.md line 299: **drop the `local_dir_use_symlinks=` kwarg**, removed in hub ≥1.x.

---

### `lrfr/seeding.py` — seeding utility

**Prescription source:** PITFALLS.md line 457 (the full PyTorch reproducibility recipe); ARCHITECTURE.md line 405.

Exact call set to implement in `seed_everything(seed)`:
```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)   # may demand CUBLAS_WORKSPACE_CONFIG=:4096:8
# DataLoader: pass BOTH a worker_init_fn and an explicit generator=
```
`worker_init_fn` seed is derived from `(base_seed, epoch, worker_id)` (ARCHITECTURE.md line 284).
Per-epoch sampler seed is `epoch_seed = base_seed + epoch` (ARCHITECTURE.md line 283) — this is what makes
D-10's epoch-boundary-only checkpointing *exact* rather than merely adequate.

The capture/restore half of this module is the direct source of checkpoint slots 8–11 — these four calls and
their inverses must round-trip:
```python
torch.get_rng_state()            # CPU
torch.cuda.get_rng_state_all()   # GPU (list)
numpy.random.get_state()
random.getstate()
```

**Honesty convention (PITFALLS.md line 458):** PyTorch does not guarantee reproducibility across releases,
platforms, or CPU↔GPU. Record GPU model, driver, CUDA, and torch version alongside every result. The claim is
"reproducible on a T4 with torch 2.10.0", never bare "reproducible". This is exactly why D-09 splits into
bit-identical-on-CPU / tolerance-on-GPU.

---

### `lrfr/train/storage.py` — storage adapter

**Prescription source:** ARCHITECTURE.md lines 86, 289–297, 656, 667; CONTEXT.md D-01..D-04.

Interface is three verbs: `put` / `get` / `exists`. ARCHITECTURE.md line 667: "the trainer never mentions
Drive or Kaggle." Extend that to: the trainer never mentions HF Hub either.

Locked by D-01/D-02 — build **only** `LocalStore` (atomic, on the critical path) and `HFHubStore` (mirror, off
the critical path). Do not build `DriveStore` or `KaggleStore`; they were explicitly rejected.

Hub call shape (ARCHITECTURE.md lines 295, 656):
```python
create_repo(repo_id, private=True, exist_ok=True)
upload_file(..., run_as_future=True)   # non-blocking; training is not stalled by the mirror
hf_hub_download(...)                   # on resume
```
Token comes from a Colab/Kaggle secret, **never** from the notebook source (ARCHITECTURE.md line 656).

**D-03 is enforced here, structurally.** The adapter must make it impossible to accidentally mirror imagery.
Convention: mirrorable artifact kinds are an explicit allowlist — `checkpoint`, `embeddings`, `results`,
`manifest`. Anything else (`raw`, `cache`) is local-only, and the local-only path is the default. This is a
one-way door; a permissive default is not recoverable.

**D-04 degradation contract** — the mirror failure path must do all four, in order:
1. Never abort the run (free-tier GPU time cannot be bought back)
2. Print an unmissable warning
3. Record mirror status in the run manifest (consumed by Phase 3's INFRA-09)
4. Retry at the next checkpoint

Failing quietly is the actual danger — "silently believing you are backed up".

---

### `lrfr/train/checkpoint.py` — checkpoint writer/loader

**Prescription source:** ARCHITECTURE.md Pattern 2 (lines 235–298); CONTEXT.md D-05..D-07, D-10.

**The 13-slot schema, verbatim from ARCHITECTURE.md lines 259–275.** Build it complete now (D-06), even
though v1 has no training phase — the consumer is the deferred v2 LoRA arm, and the omitted slots fail
*silently*, not loudly.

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

The two slots that justify the whole exercise (D-06, ARCHITECTURE.md lines 246, 249):
- `margin_head` — holds the learned class-centre matrix. Omit it and resume silently re-initializes class
  centres → nonsense loss, wasted epochs, and no error message.
- `scaler` — AMP `GradScaler` loss scale restarts at 65536 → a burst of skipped/inf steps after every resume.

**Atomic write sequence — exact, mandatory** (ARCHITECTURE.md line 277; PITFALLS.md line 389):
```
write → last.pt.tmp
flush()
os.fsync()
os.replace(last.pt.tmp, last.pt)     # atomic rename
```
Then rotate. Then async-mirror. Local write is on the critical path; the remote mirror is not
(ARCHITECTURE.md line 297).

**Three retention slots (D-05):** `last`, `prev`, `best`. `prev` is not redundancy for its own sake — it is
what makes the atomic guarantee *meaningful*, since an interrupted write leaves a loadable prior state.
`best` is selected on the Phase 3 validation mini-protocol, **never** on the test protocol.

**Load convention (ARCHITECTURE.md line 277):** `torch.load` inside a `try` that falls back to `prev.pt`.

**Cadence (D-10):** epoch boundaries only. Justified, not compromised — ~7,800 training images, ~1 min/epoch
on a T4, and PyTorch samplers have no native `state_dict` (pytorch#36650). Design the sampler seeded per epoch
and **expose an unimplemented `state_dict` hook**; leave it unimplemented until an epoch actually gets long.

**Guards:** `config_hash` and `git_sha` exist to catch resuming into a different configuration —
ARCHITECTURE.md line 257 calls silent config drift "the worst reproducibility bug, because nothing errors."
On mismatch, refuse or demand an explicit override flag; do not warn-and-continue.

---

### `tests/` — the kill-and-resume test

**Prescription source:** CONTEXT.md D-08, D-09; PITFALLS.md line 368; ARCHITECTURE.md line 637.

**Stub shape (D-08) — structurally representative, deliberately:**
- tiny random-weight backbone
- a **real** margin head (exercises the silent-failure slot)
- AMP `GradScaler` (exercises the other silent-failure slot)
- a real scheduler
- synthetic tensors — no data, so the whole test runs inside Phase 1

A plain MLP without a margin head or AMP would pass this test while proving nothing. That is the point.

**Test procedure (PITFALLS.md line 368):**
> Run 200 steps, kill the process, resume, run 200 more; compare against an uninterrupted 400-step run with
> the same seed.

**Assertion (D-09):** bit-identical equality on CPU; tight numerical tolerance on GPU. cuDNN kernel
nondeterminism makes bit-identity unattainable on GPU without forcing slower (and for some ops unavailable)
deterministic kernels. Assert the strict claim where it genuinely holds. A tolerance alone everywhere could
mask a genuinely wrong resume — e.g. a re-initialized margin head early in training.

---

### `lrfr/config.py` — config

**Prescription source:** ARCHITECTURE.md Pattern 5 (lines 378–405); CONTEXT.md "Claude's Discretion".

dataclass schema + YAML + OmegaConf. **Not** full Hydra — its `@hydra.main` decorator and working-directory
rewriting fight notebooks, which is precisely where the demo artifact lives.

```python
cfg = OmegaConf.merge(OmegaConf.structured(Cfg),
                      OmegaConf.load("configs/base.yaml"),
                      OmegaConf.from_cli())     # notebooks use from_dotlist([...])
```
`from_dotlist` is why this works identically in a notebook and a script — that equivalence is the
requirement, not an accident.

`config_hash` is computed over the *resolved* config and is checkpoint slot 3.

Note: Phase 1 owns `Cfg`, `seed`, `run_id`, and the resolution/hash/save machinery. `DataCfg` / `ModelCfg` /
`LossCfg` / `TrainCfg` sub-schemas may be stubbed with defaults; their fields firm up in Phases 2–4. Adding
fields is cheap; the *hashing and serialization contract* is what must be right now.

---

### `notebooks/00_setup.ipynb` — bootstrap

**Prescription source:** ARCHITECTURE.md lines 182–231. This is the one duplicated block in the project;
copy it verbatim into every future notebook.

Mechanism verdict table (ARCHITECTURE.md lines 184–188) — decided, do not revisit:

| Mechanism | Verdict |
|-----------|---------|
| `sys.path.insert(0, repo_root)` | **Use this.** Effective immediately, no kernel restart, composes with `%autoreload 2`. |
| `%pip install -e .` | Avoid for the project's own package. Editable installs in Colab commonly require a runtime restart; a mid-notebook restart breaks the demo narrative (colabtools#2539). |
| `%run script.py` | Reject. Not an import mechanism; makes cells order-dependent. |

`%pip install -r requirements.lock.txt` for *third-party* deps (`%pip`, not `!pip`, so it targets the kernel);
`sys.path` for the project's own package.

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
ENV = resolve_env()
print(lrfr.__file__, ENV)
```

`_find_repo()` walks upward so the identical cell works locally (finds the repo, no clone) and on a fresh
Colab/Kaggle session (clones it). One cell, three environments.

Caveat to carry forward: `autoreload 2` occasionally fails to reload dataclasses/enums cleanly — restart the
kernel when `config.py` or `checkpoint.py` schemas change.

**Repo-publicity note:** `REPO_URL` points at a repo whose publicity is unsettled (CONTEXT.md deferred).
Phase 1 must not add a LICENSE or publish anything. Leave the URL as a config-level constant so it can be
changed without touching every notebook.

---

### Logging convention (no dedicated file yet; establish the shape)

**Prescription source:** CONTEXT.md "Claude's Discretion"; STACK.md experiment-tracking table.

**Default to plain CSV/JSONL only. W&B is opt-in.** The user has not confirmed W&B credentials — do not
import `wandb` at module scope, do not fail if it is absent, do not assume `WANDB_API_KEY` exists. The
CSV/JSONL append-and-flush log is the reproducibility artifact and the thing that gets plotted in the final
notebook; it costs nothing, survives preemption, and cannot break.

Target path: `runs/<run_id>/log.jsonl`, one flushed line per step/epoch.

---

### `.gitignore` + `.pre-commit-config.yaml` — imagery containment

**Prescription source:** PITFALLS.md lines 643, 688; CONTEXT.md D-03.

D-03 is one-way. Two mechanical enforcements, both cheap, both Phase 1:
- `.gitignore` covers `runs/`, `data/`, `*.npy`, `*.pt`, `*.zip`, `.ipynb_checkpoints/`
- `nbstripout` pre-commit hook — notebook *outputs* can embed rendered face crops, which `.gitignore` cannot
  see. PITFALLS.md names this as a silent privacy leak.

Acceptance signal (PITFALLS.md line 688): `git ls-files` shows no images; hook installed.

---

## Shared Patterns (apply across every file in this phase)

### No logic in notebooks (AP1)
ARCHITECTURE.md line 522: notebook cells call `lrfr.*`. If you prototype in a cell, move it into the package
*in the same sitting* and re-run the cell against the imported version. Modules are the single source of truth.

### Nothing executes at import time
ARCHITECTURE.md line 167. Every `lrfr` module must be importable with zero side effects — no mounting, no
network, no path creation. This is what lets the same code run under `python scripts/…` and inside a cell.

### Models are pure
ARCHITECTURE.md line 668: `lrfr/models/` may import nothing project-local. No I/O, no config globals, no
filesystem. Applies to `heads.py` in this phase and makes the margin head trivially unit-testable.

### Pin and record
PITFALLS.md line 456: `pip freeze > requirements.lock.txt`, committed. Capture the resolved environment at the
start of every session and diff it — Colab silently upgrades packages underneath you. Explicitly pin torch,
torchvision, numpy, scipy, opencv, and the FR library.

---

## No Analog Found

All 19 files. Reason: true greenfield — the repository contains no source code of any kind. The planner
should treat `.planning/research/ARCHITECTURE.md` as the pattern source in place of an in-repo analog, with
`STACK.md` for versions and `PITFALLS.md` for the failure modes each convention exists to prevent.

---

## Metadata

**Analog search scope:** entire repository (single `find`, excluding `.git/` and `.planning/`)
**Files scanned:** 1 (`.claude/CLAUDE.md`)
**Prescription sources read:** `ARCHITECTURE.md` (full), `STACK.md` (targeted), `PITFALLS.md` (targeted), `01-CONTEXT.md` (full)
**Pattern extraction date:** 2026-07-30
