# Walking Skeleton — Low-Resolution Face Recognition (TinyFace)

**Phase:** 1
**Generated:** 2026-07-30

> This is a research/ML notebook project, not a web application. There is no web server,
> no database, and no deployment target, and none are in scope. The skeleton's equivalent
> of "routing + DB read/write + UI interaction + dev deployment" is: importable package
> boundary, one real seeded run, one real atomic checkpoint write-and-load round trip
> through the storage adapter, and one real notebook that imports the package.

## Capability Proven End-to-End

A developer runs one command in a fresh interpreter and the project resolves which host it is on, seeds all four RNG streams, writes a complete resumable training-state checkpoint atomically to the resolved persistent root, and reads it back — and running it twice at the same seed produces byte-identical output.

## Architectural Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Package layout | `lrfr/` importable package with `data/`, `models/`, `train/`, `eval/` subpackages from day one, and the shared facilities — `env.py`, `seeding.py`, `config.py`, `storage.py`, `mirror.py` — at package root | Modules are the single source of truth; notebooks are thin clients. The four subpackages exist before any of them has content so the `eval/` must-never-import-`train/` boundary is visible in the layout rather than maintained by discipline; a test enforcing it lands in Phase 3. `storage.py` and `mirror.py` sit at package root rather than under `train/` (where the research tree originally sketched them) precisely because of that boundary: `embeddings` and `results` are mirrorable kinds, so Phase 4 and Phase 5 need the adapter, and under `train/` they would have to either trip the boundary test or bypass the adapter and lose both the atomic write and the egress allowlist. `checkpoint.py` stays under `train/` — it is training state, and eval reads its output by path, never by import. |
| Notebook import mechanism | Insert the discovered repo root onto the module search path, plus autoreload | Decided and not to be revisited (D-Claude's-discretion, research-prescribed). An editable install of the project's own package commonly requires a kernel restart on a hosted runtime, and a mid-notebook restart breaks the demo narrative. A run-the-script magic is not an import mechanism and makes cells order-dependent. |
| Dependency strategy | Assert the preinstalled framework build; never reinstall it | Reinstalling the framework costs ~5 minutes of a 12-hour session and routinely desyncs the framework against the host CUDA driver. `lrfr.env.EXPECTED_VERSIONS` fails loudly on a hosted host; the notebook manifest carries no install line for the preinstalled quartet. |
| Two dependency manifests | `requirements-dev.txt` (local testing, includes CPU framework) and `requirements.lock.txt` (hosted notebooks, excludes the preinstalled quartet) | A single file cannot both pin the framework for a bare local machine and refuse to install it on a host that already has it. Splitting them makes both intents explicit. |
| Config | Dataclass schema + YAML + OmegaConf merge with dotlist overrides | ~40 lines, type-validated, and — crucially — resolves identically inside a notebook and from a script. Full Hydra is overkill and its working-directory rewriting fights notebooks, which is where the demo artifact lives. |
| Persistent storage | Local atomic write on the critical path, private HuggingFace Hub mirror off it (D-01/D-02) | Local-first is what makes the atomic guarantee real; the Hub is the durability layer. The Hub was chosen over Google Drive (mid-write truncation, quota fragility) and Kaggle Datasets (each save is a dataset version) because it behaves identically on both hosted runtimes, which reduces host detection to a thin path lookup. |
| Data egress | Hard-coded mirrorable-kind allowlist: checkpoint, embeddings, results, manifest (D-03) | One-way door. Face imagery, raw files, and cached arrays are local-only and the local-only path is the default. The allowlist is a module constant, not a config value, because a permissive default is not recoverable. |
| Checkpoint schema | Full 13-slot `CheckpointState` built now (D-06/D-07) | The omitted slots fail *silently*, not loudly — a missing margin head re-initializes learned class centres into a nonsense loss, and a missing AMP scaler restarts its loss scale into a burst of skipped steps. Discovering these during v2 training means debugging a mysterious curve rather than reading an error. |
| Checkpoint cadence | Epoch boundaries only (D-10) | Sufficient rather than compromised: ~7,800 training images, ~1 minute per epoch on a T4, and the framework's samplers expose no native state dict. The `sampler` slot exists and its hook is left unimplemented until an epoch gets long. |
| Retention | Three slots — `last`, `prev`, `best` (D-05) | `prev` is what makes the atomic guarantee *meaningful*: an interrupted write always leaves a loadable prior state. `best` is selected on the Phase 3 validation mini-protocol, never on the test protocol. |
| Experiment tracking | Flushed JSONL at `runs/<run_id>/log.jsonl`; third-party tracking opt-in only | Costs nothing, survives preemption, cannot break, and is what gets plotted in the final notebook. No tracking credentials have been confirmed, so the client is never imported at module scope and its absence is never an error. |
| Determinism claim | Bit-identical asserted on CPU, tight tolerance on GPU (D-09) | The framework does not guarantee reproducibility across releases, platforms, or CPU-to-GPU. Asserting the strict claim where it genuinely holds is more useful than a loose claim everywhere — and a tolerance alone could mask a genuinely wrong resume. |

## Stack Touched in Phase 1

- [ ] Project scaffold — package, subpackages, `pyproject.toml`, `.gitignore`, local dev venv, pytest
- [ ] Host resolution — `resolve_env()` detects Colab vs Kaggle vs local and resolves the persistent roots (the "routing" equivalent)
- [ ] Persistence — one real atomic checkpoint WRITE and one real LOAD round trip through the storage adapter (the "DB read/write" equivalent)
- [ ] Determinism — one real seeded run that records the seed across all four RNG streams
- [ ] Interaction — one real notebook that imports the package, calls into it, and whose outputs strip on commit (the "UI" equivalent)
- [ ] Durability — private Hub mirror behind an egress allowlist, non-blocking, degrading to local-only on failure (the "deployment" equivalent)

## Out of Scope (Deferred to Later Slices)

This list exists so later phases do not re-litigate Phase 1's minimalism.

- No data acquisition, no dataset download, no image decoding — Phase 2
- No evaluation protocol, no scorer, no metrics, no per-run manifest (INFRA-09) — Phase 3
- No real backbone, no pretrained weight loading, no embedding extraction — Phase 4
- No training loop beyond the synthetic-tensor stub that exercises the checkpoint machinery
- No sampler implementation (the `sampler` slot exists; the data module that fills it is Phase 2)
- No Google Drive adapter and no Kaggle Dataset adapter — explicitly rejected, not deferred
- No LICENSE file and no publication of any kind — repository publicity is unsettled; ask first
- No third-party experiment-tracking integration — opt-in, revisit only if a training arm activates in v2
- No Jupytext text pairing — mentioned in research, not decided; output stripping alone may suffice

## Subsequent Slice Plan

Each later phase adds one vertical slice on top of this skeleton without altering the architectural decisions above.

- **Phase 2** — the developer can turn the TinyFace archive into a verified, auditable manifest and a decoded cache on persistent storage, resolved through the same `Env` and written through the same storage adapter.
- **Phase 3** — the developer can run a frozen evaluation harness end to end against a synthetic protocol of the real protocol's shape, and it aborts loudly on a protocol violation. Adds the per-run manifest (INFRA-09) on top of this phase's config hash, git sha, and seed plumbing.
- **Phase 4** — the developer can score a published pretrained checkpoint through the harness on the real protocol and compare the result to a published figure.
- **Phase 5** — the developer can recompute every rank metric, the CMC curve, the resolution stratification, and the distractor ablation on CPU in seconds from the cached embedding bank.
- **Phase 6** — a reader can restart-and-run-all the annotated notebook from a clean clone and reach the reported number.
