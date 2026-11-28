# Phase 3: Frozen Evaluation Harness (notes)

**Status:** harness built and tested against a synthetic protocol of TinyFace's exact shape. Three items need real data and close in Phases 2 and 4 (see *Open*).

## The operative metric (EVAL-04)

> **TinyFace Rank-k** is the fraction of *all* test probes whose k highest-scoring gallery entries, by inner product of L2-normalised embeddings over a gallery of every `Gallery_Match` image plus every `Gallery_Distractor` image, include at least one image of the probe's own identity. No score threshold is applied, and distractors (label `-100`) can never count as a match.

This was resolved against the reference evaluator `AdaFace/validation_lq/tinyface_helper.py` (`TinyFaceTest` + `DIR_FAR` with the default `FARs=[1.0]`), read in full on 2026-11-28. It is closed-set CMC over a gallery that is open-set in composition. It still has to be confirmed against the evaluation code inside `tinyface.zip` when Phase 2 opens it.

## Confirmed against the dataset's own evaluation code (2026-11-28)

The archive ships `Face_Identification_Evaluation/test_face_identification.m` and `compute_AP.m`, read from the Colab report. They agree with the sentence above:

- **Gallery:** `[gallery_feature_map; distractor_feature_map]`, with distractors labelled `-100`. Same as ours.
- **Scoring:** `pdist2(..., 'euclidean')`, sorted ascending, single query per probe. On L2-normalised features, ‖a−b‖² = 2 − 2a·b, so the Euclidean ranking equals our inner-product ranking. This holds only because the runner refuses non-unit embeddings; on raw features the two would differ.
- **Denominator:** `CMC = mean(CMC)` over **every** probe, with no mated-probe filter. That is our denominator too. (The AdaFace port's silent exclusion never triggers on TinyFace, since every probe is mated.)
- **Reported metrics:** mAP plus Rank-1/5/10/20. Our `DEFAULT_RANKS` are exactly those ranks. mAP is not computed yet; it stays under v2 XANLY-03, though the official script makes it a natural companion figure.
- **Ties:** MATLAB `sort` is stable, so tied scores keep gallery order (matches first). That is neither our optimistic nor our pessimistic rule. It is immaterial on continuous scores, and `n_tie_affected` reports whether it ever matters.
- **The readme is wrong about identities.** It says probes come from "2,569 test IDs". The files contain 2,563 probe identities plus 6 gallery-only identities.

EVAL-04 is therefore **resolved against the official code**, not only the AdaFace port.

## Findings from reading the reference code

1. **Open-set DIR@FAR cannot be computed on TinyFace with the reference code.** Its thresholds come from *non-mate probes*, and every TinyFace probe has a mate, so `FARs < 1.0` fails the code's own assertion. `PITFALLS.md` suggests reporting DIR@FAR=1% as extra analysis. That would need a self-defined open-set protocol, and it is not a reference number. Tested in `test_reference_open_set_is_not_computable_on_an_all_mated_protocol`.
2. **The reference ignores the protocol `.mat` files.** It loads them and builds paths from them, but scores using the directory listings of `Probe/` and `Gallery_Match/`. `load_tinyface_lists` also uses the listing, and it refuses to proceed unless the listing equals the `.mat` contents.
3. **Embedding rows are keyed by basename stem across the whole aligned tree**, so two files with the same stem silently swap embeddings. Here, keys are directory-qualified, which makes that impossible. Stem uniqueness is still asserted, because a collision would mean the reference itself diverges from us.
4. **Ties are implementation-defined in the reference** (`argsort` reversed). The scorer reports optimistic ranks (headline) and pessimistic ranks. A `rank{k}_pessimistic` entry appears in `metrics.json` whenever they differ.
5. **Defaults that move the number:** `use_flip_test=True` and `fusion_method=pre_norm_vector_add`. These are `EvalFlags` / `cfg.eval`, recorded in every manifest. The reference's `concat` fusion is not renormalised. Ours is renormalised, which leaves ranks unchanged.
6. **The reference reads images with `cv2.imread`, which gives BGR, with no conversion to RGB.** This is not a harness concern, but the Phase 4 extraction loop must match whatever channel order the CVLface checkpoint was trained with. That is a likely cause of a calibration shortfall.
7. **The scorer has one ulp of non-determinism.** BLAS picks kernels by matrix shape, so the probe-chunk size moves scores by ~1e-7. Ranks were identical in every test. The chunk size is recorded in the manifest anyway.

## What was built

| Requirement | Where | Evidence |
|---|---|---|
| EVAL-01 gallery = match ∪ distractors, shape asserted and printed | `lrfr/eval/protocol.py` `build_protocol`; runner prints `score_matrix=PxG` | `test_full_tinyface_shape_…`, `test_distractor_free_gallery_aborts` |
| EVAL-02 probe/mate counts asserted | `build_protocol` | `test_unmated_probe_aborts_even_when_counts_are_adjusted_to_match` and other corruption tests |
| EVAL-03 train/test identities disjoint | `build_protocol(train_identities=…)` | `test_train_test_identity_overlap_aborts` |
| EVAL-04 metric pinned in one sentence | module docstring + above | provisional on the zip's own code |
| EVAL-05 counting reduction, chunked | `lrfr/eval/score.py` | full 3728×157871 at d=512: **8 s, 1.96 GB peak RSS** (local CPU) |
| EVAL-06 ranks + top-K retained, optional full matrix | `ranks.npz`, `score_matrix_f16.npy` | `test_topk_matches_full_sort_and_score_matrix_is_written` |
| EVAL-07 R1/5/10/20 vs hand-computed and reference | `lrfr/eval/metrics.py` | hand-computed 5×8 case; agreement with ported `DIR_FAR` at ranks 1–20, 50, 100 |
| EVAL-08 eval never imports train | — | AST scan + subprocess `sys.modules` check |
| EVAL-09 val mini-protocol | `lrfr/eval/valproto.py` | generator tested; **committed file pending real data** |
| EVAL-10 test budget, append-only, charged before scoring | `lrfr/eval/budget.py` | exhaustion, crash-still-counts, torn-log-refused tests |
| INFRA-09 run manifest | `lrfr/eval/runner.py` `build_manifest` | config hash, git sha, seed, env, flags, scorer chunk, protocol fingerprint, bank sha256 |

The demo is `scripts/05_eval_synthetic_demo.py --runs-root <dir>`. It runs end to end on a synthetic bank with the full TinyFace shape, then shows two gallery corruptions aborting.

## Open (closes with real data)

- ~~`TINYFACE_EXPECTED` is provisional~~ **Confirmed from the files on 2026-11-28:** 3,728 probes, 4,443 gallery matches, and 153,428 distractors, as the literature says. The identity count differs: **2,563 probe identities plus 6 gallery-only identities**, where the literature's 2,569 is the gallery figure. The harness had asserted `probe_ids == match_ids`, and that assertion was wrong; it now asserts the gallery-only count exactly. The `.mat` `*_ids` columns are cross-checked against the filename labels as well.
- **Commit the val mini-protocol once** from the real `Training_Set` listing: `make_val_protocol` → `write_val_protocol(…, "protocols/tinyface_val.json")`. Defaults are 500 identities and 20,000 distractors, seed 1337. It holds filenames only, so it is safe to commit. Its `val_identities` must be excluded from any v2 training.
- **Budget log location.** `TestBudget` enforces the count, but it is only meaningful if the log persists across sessions. In Phase 4, the notebook pulls the Hub-mirrored log before the first test run and pushes it after each one.
- **The `.mat` layout is assumed** to be the reference's `p[0].item()` cell-array form. `load_tinyface_lists` raises if a variable is missing, but it has not seen a real file yet.
