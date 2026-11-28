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

## Open

- First Colab run: confirm the sha256, the counts (update `TINYFACE_EXPECTED` if they differ), the `.mat` layout, and the Training_Set naming (labels are assumed to come from the `<id>_<n>` filename prefix; `build_manifest` raises if they do not).
- Commit `protocols/tinyface_val.json` from that run.
- Alignment: choose a path (pre-aligned release via the Google Form, CVLface DFA aligner, RetinaFace, or a centre-crop fallback) after seeing native sizes and the raw grids.
