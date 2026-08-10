---
phase: 01-reproducibility-rig
plan: 01
subsystem: infrastructure
status: complete
tags: [reproducibility, checkpointing, storage, seeding, config, greenfield]

requires: []
provides:
  - lrfr.env.resolve_env
  - lrfr.env.Env
  - lrfr.env.EXPECTED_VERSIONS
  - lrfr.seeding.seed_everything
  - lrfr.seeding.capture_rng_state
  - lrfr.seeding.restore_rng_state
  - lrfr.seeding.RNG_STREAMS
  - lrfr.config.load_config
  - lrfr.config.config_hash
  - lrfr.config.git_sha
  - lrfr.storage.atomic_write
  - lrfr.storage.LocalStore
  - lrfr.storage.Mirror
  - lrfr.storage.MIRRORABLE_KINDS
  - lrfr.storage.LOCAL_ONLY_KINDS
  - lrfr.train.checkpoint.CheckpointState
  - lrfr.train.checkpoint.CHECKPOINT_SLOTS
  - lrfr.train.checkpoint.save_checkpoint
  - lrfr.train.checkpoint.load_checkpoint
  - lrfr.models.heads.build_margin_head
  - tests.conftest.tmp_store
  - tests.conftest.base_cfg
affects: [01-02, 01-03, 01-04, phase-02, phase-03, phase-04, phase-05]

tech-stack:
  added:
    - torch==2.13.0+cpu
    - torchvision==0.28.0+cpu
    - numpy==2.4.4
    - scipy==1.18.0
    - omegaconf==2.3.1
    - pytorch-metric-learning==2.9.0
    - safetensors==0.8.0
    - huggingface-hub==1.27.0
    - pytest==9.1.1
    - pre-commit==4.6.1
    - nbstripout==0.9.1
  patterns:
    - "Nothing executes at import time; verified by a working-tree snapshot across imports"
    - "dataclass schema + YAML + OmegaConf dotlist; never Hydra"
    - "Egress allowlist as a module constant in source, never config"
    - "Atomic write: same-directory temp -> flush -> fsync -> os.replace -> fsync dir"
    - "Host-scoped strictness: assert versions where the claim holds, record where it does not"

key-files:
  created:
    - .gitignore
    - pyproject.toml
    - requirements-dev.txt
    - configs/base.yaml
    - lrfr/__init__.py
    - lrfr/env.py
    - lrfr/seeding.py
    - lrfr/config.py
    - lrfr/storage.py
    - lrfr/data/__init__.py
    - lrfr/eval/__init__.py
    - lrfr/models/__init__.py
    - lrfr/models/heads.py
    - lrfr/train/__init__.py
    - lrfr/train/checkpoint.py
    - scripts/00_skeleton_smoke.py
    - tests/conftest.py
  modified: []

decisions:
  - "D-03 egress allowlist confirmed as-decided at a blocking human gate before the frozensets were written"
  - "lrfr/storage.py placed at package root, not lrfr/train/, so eval/ can use it without crossing the forbidden eval->train boundary"
  - "Dev venv runs Python 3.14 because torch 2.13.0+cpu publishes a cp314 wheel; the plan's 3.12 fallback never triggered"
  - "Local dev pins (torch 2.13) deliberately differ from EXPECTED_VERSIONS (torch 2.10); host-scoped enforcement makes this correct rather than a conflict"
  - "Schema completeness enforced at import by field-coverage equality, not by a length check on CHECKPOINT_SLOTS"

metrics:
  duration: ~25 min
  completed: 2026-08-10
  tasks: 4
  files: 17
  commits: 3

actuals:
  tokens: 17885
  tasks: 4
  commits: 3
---

# Phase 01 Plan 01: Reproducibility Spine Summary

Stood up the `lrfr` walking skeleton — host detection, four-stream seeding, typed config, an atomic local store carrying the D-03 egress allowlist, and the full 13-slot checkpoint with three-slot rotation — proven end to end by one smoke script whose JSON output is byte-identical across runs at the same seed.

## Gate Decisions

D-03 egress gate selection: as-decided

Task 1 (package legitimacy) was approved with no substitutions: all eleven distributions resolved to their expected upstream repositories, including the two hyphen-vs-underscore cases (`pytorch-metric-learning`, `huggingface-hub`) that are the shape typosquats exploit.

Task 2 (egress allowlist) selected `as-decided`, written verbatim into `lrfr/storage.py`:

```python
MIRRORABLE_KINDS = frozenset({"checkpoint", "embeddings", "results", "manifest"})
LOCAL_ONLY_KINDS = frozenset({"raw", "cache", "images"})
```

`embeddings` is mirrorable. Face imagery is local-only. A kind on neither list raises `ArtifactKindError` before any bytes are written. The accepted cost, recorded here so Phase 6 inherits it: **the ethics note must state that embedding banks are mirrored to a third-party host.**

## What Was Built

**Task 3 — the tracer slice** (`4eeab9f`). One path wired through every layer: a fresh interpreter imports `lrfr`, resolves its host, seeds all four RNG streams, writes a payload atomically through the storage adapter to the resolved runs root, and reads it back.

- `lrfr/env.py` — `detect_host()` checks the Kaggle signal **before** the Colab signal, because Kaggle's image is built from the Colab image, so the Kaggle marker is the more specific evidence. Version enforcement is host-scoped: raises `EnvVersionError` on colab/kaggle, records and prints on local. Warnings go to **stderr**, which is what keeps `--json` stdout byte-identical.
- `lrfr/seeding.py` — four streams, `seed_everything` guarded on `is None` (so seed 0 is honoured), and capture/restore in plain bytes/tuples/ints/lists so the checkpoint can load under `weights_only=True`.
- `lrfr/storage.py` — `atomic_write` creates its temp file in the **same directory** as the target so `os.replace` is a true same-filesystem rename, fsyncs the handle before the replace and the directory after. Plus the allowlist and an inert mirror seam.

**Task 4 — the full checkpoint** (`bb726a2`). The payload became a complete resumable training state: real margin head, optimizer, scheduler, AMP scaler, counters, four RNG states, and the `config_hash`/`git_sha` drift guards.

The schema check is the part worth calling out. A bare `len(CHECKPOINT_SLOTS) == 13` passes under *any* 13-name grouping — including one that quietly drops the drift guards — so instead `_validate_schema()` asserts at import that `SLOT_FIELDS` covers `CHECKPOINT_SLOTS` exactly and that the union of its values with `ENVELOPE_FIELDS` equals the dataclass's full 19-field set. Verified: appending an unassigned field makes `import lrfr.train.checkpoint` fail and names the orphan.

## Verification Evidence

| Check | Result |
|---|---|
| Two `--json` runs at seed 1337 | byte-identical; seed 1338 differs |
| `seed_everything(0)` / `seed_everything(None)` | returns 0 / raises `SeedError` |
| RNG round-trip, declaration vs reverse order | identical subsequent draws |
| Import purity (8 modules, then 7 incl. new) | working-tree snapshot unchanged |
| `CHECKPOINT_SLOTS` by set AND order | matches the literal 13-tuple |
| Field coverage | 13 slots + 2 envelope = all 19 fields |
| Orphan field added to `CheckpointState` | import fails, names `orphan_field` |
| Each of 15 payload keys deleted | `CheckpointSchemaError` names that key |
| Rotation (two writes, same epoch) | prev=step100, last=step200 |
| Truncated last / both deleted / both unusable | prev fallback / `None` / raises |
| Best slot on tie vs strict improvement | incumbent retained / promoted |
| `ConfigDriftError`, `allow_config_drift=True` | raises / returns state |
| Mirror seam | 1 dispatch for `checkpoint`, 0 for `cache` |
| Unknown kind | raises, leaves no file |
| Hosted-root literals outside `lrfr/env.py` | 0 |
| Class-centre matrix round-trip | exact, shape (8, 5) |
| `pytest --collect-only` | rc=5 (conftest imports, no tests yet) |

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] `.gitignore` pattern `data/` silently excluded the `lrfr/data/` source package**

- **Found during:** Task 3, at `git add` — git refused the path.
- **Issue:** A gitignore pattern without a leading slash matches at *any* depth, so `data/` (intended for the dataset directory) also matched the `lrfr/data/` **source** package. Left unfixed, `lrfr.data` would have been absent from git while continuing to import fine locally — invisible until a fresh clone failed.
- **Fix:** Kept the broad unanchored deny (correct posture for D-03: a stray `data/` anywhere is ignored) and added a narrow `!lrfr/data/` re-include. Anchoring to `/data/` instead would have satisfied correctness but broken the plan's acceptance grep, which requires `^data/`.
- **Files modified:** `.gitignore`
- **Commit:** `4eeab9f`

**2. [Rule 1 - Bug] The `oc.env` guard fired on its own documentation**

- **Found during:** Task 4 verification.
- **Issue:** T-01-03's mitigation scanned raw YAML text for the substring `"oc.env"`. `configs/base.yaml` contains a *comment* stating that env interpolation is rejected — so `load_config` refused to load the project's own base config. This broke both the config-hash check and the `--checkpoint` run, whose traceback the plan's `2>/dev/null` had hidden.
- **Fix:** Match the actual interpolation syntax, `re.compile(r"\$\{\s*(?:oc\.)?env\s*:")`, covering both `${oc.env:VAR}` and the older `${env:VAR}`. Confirmed it still rejects both real forms and no longer trips on prose.
- **Files modified:** `lrfr/config.py`
- **Commit:** `bb726a2`

### Additive Deviations (documented, not silent)

- **`Env.version_mismatches: tuple[str, ...]`** — added beyond the declared interface. The plan's action requires that on a local host "the mismatch is recorded on the `Env` object", which the listed fields had no place for.
- **`CheckpointLoadError(RuntimeError)`** — added beyond the declared interface. The plan requires `load_checkpoint` to *raise* when both slots are unusable but names no exception; reusing `CheckpointSchemaError` would have been semantically wrong, since the payload never parsed.
- **`LocalStore._maybe_mirror` catches mirror exceptions**, prints an unmissable stderr warning, and continues. This implements D-04's first two obligations (never abort the run; never fail quietly) at the seam. Manifest recording and retry-at-next-checkpoint remain with the mirror implementation in plan 01-04.

### Environment Deviation

The plan anticipated that `python3` (observed at 3.14) might have no torch wheel and directed recreating the venv against Python 3.12. **That fallback did not trigger** — `torch 2.13.0+cpu` publishes a `cp314` wheel, so the venv stands on 3.14, which satisfies `requires-python = ">=3.12"`.

Consequence worth stating plainly: the local dev stack (torch 2.13.0, torchvision 0.28.0, numpy 2.4.4) does **not** match `EXPECTED_VERSIONS` (torch 2.10.0, torchvision 0.25.0). This is correct rather than a conflict — `requirements-dev.txt` is explicitly a distinct artifact from the notebook lockfile, and host-scoped enforcement records the drift locally while it would raise on Colab/Kaggle. It also meant the local-host lenient branch was exercised for real rather than only in theory. Every local `resolve_env()` call prints two drift lines to stderr; that is the designed behaviour, not noise to suppress.

## Known Stubs

Both are deliberate and named in the plan, not oversights.

| Stub | File | Reason / resolver |
|---|---|---|
| `Mirror` protocol has no implementation | `lrfr/storage.py` | By design. The seam is inert in wave 1 (no call site injects a mirror); plan **01-04** implements it. Placing the seam here is what let the one-way egress decision be gated upstream of the code implementing it. |
| `sampler` slot accepts a dict but no sampler exposes a state-dict hook | `lrfr/train/checkpoint.py` | Per D-10: PyTorch samplers have no native `state_dict`, and epoch-boundary-only checkpointing makes mid-epoch resume unnecessary at ~7,800 images / ~1 min per epoch. The slot exists so the schema is complete; the hook stays unimplemented until an epoch gets long. |

No stub blocks this plan's goal: the checkpoint round-trips completely, and the mirror's absence is the wave-1 state the plan specifies.

## Threat Flags

None. No security surface was introduced beyond what `<threat_model>` anticipated. Mitigations applied as specified: T-01-01/T-01-SC (blocking gate before install, exact `==` pins, PyTorch index scoped to torch/torchvision rather than passed as `--extra-index-url`, which would have opened a dependency-confusion path), T-01-02 (`weights_only=True`, plain-type RNG serialization), T-01-03 (env interpolation refused — see deviation 2), T-01-04 (`.gitignore` written first), T-01-21 (allowlist gated before it was written, module constant in source).

## Notes for Downstream Plans

- **Plan 01-04** reads the `## Gate Decisions` anchor above: implement against the four-element `MIRRORABLE_KINDS`.
- **Store rooting is a contract.** `save_checkpoint`/`load_checkpoint` use bare slot filenames (`last.pt`, `prev.pt`, `best.pt`), so the `LocalStore` passed to them must be rooted at the **run's own directory** (`runs_root / run_id`). This is what lets `load_checkpoint` find a checkpoint without being told a run id.
- **`resolve_env()` creates no directories.** Path resolution is pure; `LocalStore.put` creates parents on first write.
- The `eval/` ↛ `train/` boundary test is Phase 3's to write; the layout is in place for it.

## Self-Check: PASSED

All 17 claimed files verified present on disk. Both claimed commits (`4eeab9f`, `bb726a2`) verified in git history. No deletions in either commit.
