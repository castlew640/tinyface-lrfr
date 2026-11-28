# tinyface-lrfr

Low-resolution face recognition evaluated on the [TinyFace](https://qmul-tinyface.github.io/) benchmark (QMUL, ACCV 2018): native low-resolution faces averaging about 20×16 pixels, taken from real web and surveillance imagery rather than down-sampled from high-resolution photos.

The goal is a **reproducible, honestly reported** Rank-1 / Rank-20 identification result on TinyFace's published protocol, built on free-tier Colab and Kaggle GPUs, plus an annotated notebook explaining why the approach works. A high number that cannot be reproduced counts as a failure.

## Status

**Phase 1 (reproducibility rig) is complete, and the Phase 3 evaluation harness is built and tested on a synthetic protocol of TinyFace's exact shape.** There is no accuracy result yet. Phase 1 is the infrastructure that makes a later result trustworthy:

- **Seeded and resumable.** All four RNG streams are seeded and checkpointed. A training run killed mid-flight and resumed reproduces the uninterrupted loss trajectory exactly on CPU (`scripts/01_kill_resume_demo.py`).
- **Crash-safe artifacts.** Every artifact is written atomically. A killed write leaves the previous checkpoint intact and loadable.
- **Survives preemption.** Checkpoints, embeddings, and results are mirrored to a private Hugging Face repository so they outlive a free-tier session. Face imagery is structurally excluded from that mirror.
- **Pinned notebook environment.** Notebooks install from a closed, pinned manifest with dependency resolution disabled, so the host's preinstalled PyTorch build is never replaced.
- **No logic or outputs in notebooks.** Notebook outputs are stripped at commit time, and a checker proves every notebook cell is a call into the `lrfr` package rather than inline logic.

The evaluation harness (`lrfr/eval/`) builds the gallery as match ∪ distractors and refuses to score a protocol whose counts, mates, or identity sets are wrong. It ranks by a chunked counting reduction (full 3,728 × 157,871 in seconds, under 2 GB), agrees with a port of the reference `DIR_FAR` at every rank, charges an append-only test-run budget before scoring, and writes a manifest of every result-affecting switch. Run `scripts/05_eval_synthetic_demo.py --runs-root <dir>` to see it end to end with no data.

The roadmap is in [`.planning/ROADMAP.md`](.planning/ROADMAP.md).

## Data and licensing

The **code** in this repository is MIT-licensed (see [`LICENSE`](LICENSE)).

**TinyFace is not included and never will be.** It is released for non-commercial research use under no-redistribution terms. This repository therefore contains no face images, no derived image caches, and no weights trained on TinyFace. `.gitignore` and a commit-time hook enforce this. To run anything that touches the data, download TinyFace yourself from the [official site](https://qmul-tinyface.github.io/) and accept its terms.

Pretrained backbones come from [CVLface](https://github.com/mk-minchul/CVLface) (MIT) and are subject to their own licenses.

## Running it

**On Colab or Kaggle:** open [`notebooks/00_setup.ipynb`](notebooks/00_setup.ipynb). Its first cell clones this repository and installs `requirements.lock.txt` without touching the preinstalled torch build. It then prints the detected host and storage paths.

To back up checkpoints across sessions, add an `HF_TOKEN` secret with write scope and set `storage.mirror_enabled=true` and `storage.hub_repo_id=<you>/<private-repo>`. The mirror refuses to upload to a public repository.

**Locally (tests):**

```bash
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu torchvision==0.28.0+cpu
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pre-commit install
.venv/bin/python -m pytest -q
```

## Layout

| Path | What it is |
|---|---|
| `lrfr/` | The package. Notebooks and scripts are thin clients of it. |
| `configs/base.yaml` | Config values. The schema lives in `lrfr/config.py`. |
| `scripts/` | Command-line entry points, including the hygiene checks (`03_`, `04_`). |
| `notebooks/` | Demo notebooks: bootstrap cell plus calls into `lrfr`. |
| `tests/` | Pytest suite. Runs on CPU with no dataset. |
| `.planning/` | Project plan, research, and design decisions. |

## Reproducibility claims

PyTorch does not guarantee identical results across releases, platforms, or between CPU and GPU. Every result here is reported together with the host, GPU model, driver, CUDA, and torch version that produced it, and is claimed only for that configuration.
