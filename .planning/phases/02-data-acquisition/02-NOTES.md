# Phase 2: Data Acquisition & Preparation (notes)

**Status:** the code and the Colab notebook (`notebooks/10_data_prep.ipynb`) are built and tested on a fake TinyFace tree. They have not yet run on real data. Alignment (DATA-05, DATA-06) is deliberately deferred until the real images have been inspected.

## What the notebook does, in order

| Step | Requirement | Module |
|---|---|---|
| Mount Drive. Reuse `MyDrive/tinyface/tinyface.zip` or download it with gdown, check the sha256, and persist the zip to Drive once | DATA-01 | `lrfr/data/acquire.py`, `lrfr/env.py:colab_drive_dir` |
| Extract with a zip-slip and symlink guard, skipping `__MACOSX/`. A sha-named marker makes re-extraction a no-op | DATA-01 | `extract_archive` |
| Print the tree and the dataset's own evaluation code | EVAL-04 confirmation | `describe_tree`, `show_text_files` |
| Read every `.mat` variable and the per-role counts from disk, and diff them against `TINYFACE_EXPECTED` | DATA-02 | `lrfr/data/manifest.py:inspect_protocol` |
| Manifest of every image (key, relpath, split, role, label). Key and stem uniqueness asserted, train/test identities disjoint | DATA-03, DATA-07 | `build_manifest` |
| Real protocol through the frozen Phase 3 checks | EVAL-01..03 on real data | `build_protocol` |
| Decode once at native size into a ragged uint8 RGB cache. A decode failure raises and never drops the image | DATA-04 | `lrfr/data/cache.py` |
| Raw-image sample grids | sanity check (not yet DATA-06) | `sample_grid` |
| Validation mini-protocol, generated once | EVAL-09 | `lrfr/eval/valproto.py` |
| One JSON report and the val file, downloaded back | — | `lrfr/data/report.py` |

`phase2_report.json` is gitignored because it embeds the evaluation code from the licensed archive. It is read locally and summarised here. `protocols/tinyface_val.json` holds filenames only and is committed.

## Incident, 2026-11-28: the dataset was downloaded to the dev machine

A test bug briefly downloaded the real `tinyface.zip` to the local dev machine. `test_end_to_end_manifest_cache_and_protocol` never staged its fake archive, so `acquire_tinyface` fell through to a real gdown download, and the archive was extracted under pytest's temp directory. The user had chosen Colab, not the dev machine, as the place for the data. Every copy was deleted within a minute (the zip, the extracted tree, and gdown's cookie cache) and verified gone. The test was fixed, and `tests/conftest.py` now has an autouse fixture that makes any real download inside a test fail.

What the accidental download revealed, recorded here because it cannot be unseen. **Nothing below has been acted on**, and the Colab run is the authoritative source:

- `tinyface.zip` was 147,885,443 bytes with sha256 `4747c20c5bfd71c29f0eda156fc3a40c1c13c62ddba41297c3a9c28c0bd2bb44`. If the Colab first acquisition prints the same digest, that is a cross-host re-verification, and the digest becomes `TINYFACE_ZIP_SHA256`.
- The archive contains `tinyface/Face_Identification_Evaluation/compute_AP.m`, which looks like a Market-1501-style `[ap, cmc] = compute_AP(...)`. The dataset's own evaluation therefore reports CMC and AP (mAP). Phase 3 must reconcile this with the AdaFace reference once the code can be read on Colab.

## First Colab run, 2026-11-28: the bootstrap failed

Colab has moved to Python 3.13. Its preinstalled IPython 7.34 `autoreload` does `from imp import reload`, and `imp` was removed in Python 3.12, so the bootstrap's `%load_ext autoreload` raised `ModuleNotFoundError`. The pinned install itself had succeeded. Colab's published freeze (googlecolab/backend-info, 2026-11-20) also showed the version check would have failed next: torch 2.14.1, torchvision 0.29.1, scipy 1.16.3 against the asserted 2.10.0 / 0.25.0 / >=1.18. Fixed in one commit: autoreload is best-effort in the shared bootstrap, `EXPECTED_VERSIONS` moved to the current runtime, and the lockfile checker now evaluates markers for Python 3.13.

Follow-up before Phase 4: under `--no-deps`, the lockfile **downgrades** several packages Colab preinstalls: huggingface-hub 1.33.0→1.27.0, hf-xet 1.8.0→1.6.0, filelock 4.2.12→3.29.0, omegaconf 2.4.0→2.3.1. Data prep does not touch the affected code paths. Phase 4 loads CVLface checkpoints through Colab's transformers 5.23, though, so the pins should be re-synced to the runtime's versions before then.

## Counts read from the files (DATA-02), 2026-11-28

`inspect_protocol` on Colab reported Probe 3,728, Gallery_Match 4,443, and Gallery_Distractor 153,428. These match the literature. The directories and both `.mat` files agree (`mat_matches_dirs: true`). Each `.mat` has an `(N,1)` cell of names (`probe_set` / `gallery_set`) and an `(N,1)` uint16 id column (`probe_ids` / `gallery_ids`). The `.mat` files appear twice, in `Testing_Set/` and in `Face_Identification_Evaluation/`, with identical heads. **There are 2,563 probe identities, not 2,569:** 6 identities exist only in Gallery_Match. Step 6 of the notebook raised on exactly this, because Phase 3 had asserted that every gallery identity has a probe. `TINYFACE_EXPECTED` now records `identities=2563, gallery_only_identities=6`.

## The Colab report, 2026-11-28 (phase2_report.json, read in full; gitignored)

- **Archive:** sha256 `4747c20c…bb44`, 147,885,443 bytes, source `download`, now persisted to Drive. It is identical to the earlier accidental download on a different host, so it is cross-host verified. It is recorded as `TINYFACE_ZIP_SHA256`, and every later session checks it.
- **Env:** host `colab`, CPU runtime, Python 3.13.18, torch 2.14.1+cpu, torchvision 0.29.1+cpu, numpy 2.4.6, scipy 1.16.3, `strict_versions=True`, no mismatches.
- **Manifest:** 169,403 images (Probe 3,728 · Gallery_Match 4,443 · Gallery_Distractor 153,428 · Training_Set 7,804), sha256 `94ce3c40…0c3a`. All key, stem, and train/test-disjointness checks passed. Training_Set is one directory per identity (2,570), with files named `[PersonID]_[ImageName].jpg`, so labels parse from the filename as assumed.
- **Cache:** 169,403 images decoded. Every source image is RGB, with no failures.
- **Native sizes. This matters for Phase 5.** Probe, Gallery_Match, and Training_Set are **capped at 32×32**: the median is 32×32, and pixel area p50 = p95 = 1,024, p05 ≈ 720–736. Distractors are much smaller and far more varied: median 17×14, area p05/p50/p95 = 48/224/1,120, height 2–145 px. Consequences:
  - The "~20×16 average" in the literature is the distractors' figure, not the probes'.
  - ANLY-02 (Rank-1 by probe resolution band) will be **nearly degenerate**. Most probes sit at the 32×32 cap, so the bands need defining by the tail below 1,024 px, or the analysis needs reframing.
  - Mates and distractors have different resolution distributions. A model that keys on image size could reject distractors without recognising anyone. That makes the distractor ablation (ANLY-03) more interesting, and it is worth stating in the pitfalls section.
- **Val mini-protocol:** 500 held-out training identities, 693 probes, 819 mates, 20,000 distractors, seed 1337. Committed at `protocols/tinyface_val.json` after re-verifying its sha256 locally. It holds filenames only; the large-file hook exempts that one path.

## Open

- The next Colab session re-verifies the archive against the committed `TINYFACE_ZIP_SHA256` (DATA-01 criterion 1). It does this automatically, copying from Drive.
- Raw sample grids: the user's visual read is still to be recorded.
- Alignment: choose a path (pre-aligned release via the Google Form, CVLface DFA aligner, RetinaFace, or a centre-crop fallback) after seeing native sizes and the raw grids.
