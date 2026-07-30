# API Coverage — HuggingFace Hub (`huggingface_hub`)

> Full coverage by default. Opt-outs are explicit, reasoned decisions.

**Detector result:** the deterministic scan over the phase scope (ROADMAP §"Phase 1" + `01-CONTEXT.md`)
returned `detected: false` — the phase prose names the service by product name rather than by an
integration verb plus an API/SDK noun. Re-reading the scope confirms a genuine external-SDK
integration *is* in scope: D-01/D-02 make a private HuggingFace Hub repository the checkpoint
durability layer, and plan `01-04` calls `create_repo`, `upload_file`, and `hf_hub_download`. This
matrix is therefore produced deliberately rather than skipped, so the capability surface is decided
at plan time and the seal-time gate has a validated matrix to read.

**Scope of this matrix:** the Hub client surface this project touches as a *checkpoint and artifact
sink*. Hub capabilities belonging to entirely different product areas (Spaces, Inference Endpoints,
Datasets-as-a-service, Collections, the model-card editor) are out of the integration's problem
domain and are not enumerated as rows.

| capability | decision | reason |
|---|---|---|
| repo create (`create_repo`, private) | INTEGRATE | |
| repo exists / resolve (`repo_exists`, `repo_info`) | INTEGRATE | |
| repo visibility check (confirm private before first upload) | INTEGRATE | |
| auth / whoami (`whoami`, token from the hosted-runtime secret store) | INTEGRATE | |
| file upload (`upload_file`, `run_as_future=True`) | INTEGRATE | |
| file download (`hf_hub_download`, on resume) | INTEGRATE | |
| file exists (`file_exists`) | INTEGRATE | |
| list repo files (`list_repo_files`) | INTEGRATE | |
| **image / dataset upload of any kind** | **OPT-OUT** | **Deliberate and permanent, not "not yet".** D-03: TinyFace is released under a research-only, no-redistribution license and face imagery never leaves the machine. There is no image-upload code path to integrate, and one must not be added — the mirrorable-kind allowlist (`checkpoint`, `embeddings`, `results`, `manifest`) exists specifically to make this structurally impossible rather than a matter of discipline. Once licensed imagery reaches a third-party host it cannot be meaningfully un-published, and the DOC-06 license-compliance claim stops being truthfully assertable. |
| folder upload (`upload_folder`) | OPT-OUT | Not needed, and actively unsafe here: a folder upload cannot express the per-artifact kind that the egress allowlist is keyed on, so it would bypass the D-03 control. Artifacts are mirrored one file at a time with an explicit kind. |
| repo deletion (`delete_repo`) | OPT-OUT | Not needed — the mirror is append-only from this project's side. Destructive remote operations are performed by the developer through the web console, deliberately. |
| file deletion (`delete_file`) | OPT-OUT | Not needed — retention is managed locally through the last/prev/best rotation; the remote is a durability sink, not a rotation target. |
| revision / branch management (`create_branch`, `create_tag`, revisions) | OPT-OUT | Not needed yet — run identity is carried by `run_id`, `config_hash`, and `git_sha` inside the artifact itself, so remote revisions would duplicate provenance that already travels with the file. Revisit if a v2 training arm needs remote run branching. |
| repo visibility change (`update_repo_visibility`) | OPT-OUT | Not needed, and the wrong direction of travel: repository publicity is explicitly unsettled and deferred, and nothing in this project may make a repository public without asking the developer first. |
| model card / metadata push (`ModelCard`, `metadata_update`) | OPT-OUT | Not needed yet — this is a durability mirror, not a model release. Publishing weights trained on research-licensed data is out of scope for v1. |
| Hub-hosted inference (`InferenceClient`) | OPT-OUT | Explicitly out of scope — a deployed service or hosted demo is excluded by PROJECT.md; the demo artifact is an annotated notebook. |
| Spaces (`create_repo(repo_type="space")`, Spaces SDK) | OPT-OUT | Explicitly out of scope — same reason: no deployed demo. |

## Notes

- The mirror is **off the critical path**: the local atomic write completes and is verified before
  any upload is dispatched, and the upload runs as a non-blocking future so a Hub outage cannot stall
  a preemptible GPU session (D-04).
- Every integrated capability is exercised through `lrfr/mirror.py`; no caller anywhere else in
  the project names the Hub, a repository id, or a token. (The module sits at package root rather
  than under `lrfr/train/`, alongside `lrfr/storage.py`, so `lrfr/eval/` can reach the adapter
  without crossing the forbidden eval-to-train boundary.)
- The `local_dir_use_symlinks` keyword that appears in the officially published download snippet was
  removed in the 1.x client line and is not used.
