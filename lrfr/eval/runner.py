"""``evaluate(embeddings, protocol)``: the one path every reported number takes.

The order is fixed: validate the embeddings, build the manifest, charge the
test budget, score, compute metrics, persist, then mark the budget entry
complete. Charging happens before scoring so that a run which crashes after its
scores existed still counts.

Persisted under ``<run_id>/eval/<protocol>/`` through the storage adapter, so
every write is atomic and the egress allowlist applies:

* ``manifest.json`` (kind ``manifest``): config hash, git sha, seed, host, eval
  flags, protocol fingerprint, embedding-bank digest (INFRA-09)
* ``metrics.json`` (kind ``results``): Rank-1/5/10/20, CMC to rank 100, score
  matrix shape
* ``ranks.npz`` (kind ``results``): per-probe ranks, best-mate scores, top-K

The score matrix shape is printed next to the figures and stored with them,
every time. A gallery missing its distractors shows up as a short second
dimension right beside the number it inflated.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

import lrfr
from lrfr.eval.budget import TestBudget
from lrfr.eval.embed import EvalFlags
from lrfr.eval.metrics import DEFAULT_RANKS, cmc, rank_accuracy
from lrfr.eval.protocol import Protocol, ProtocolError
from lrfr.eval.score import DEFAULT_CHUNK, DEFAULT_TOPK, ScoreResult, score_protocol
from lrfr.storage import Store

__all__ = ["CMC_MAX_RANK", "EvalResult", "bank_digest", "build_manifest", "evaluate"]

#: CMC length stored with every result (ANLY-01 plots ranks 1..100).
CMC_MAX_RANK = 100

#: Tolerance on ||e|| - 1. fp16 banks round-trip at about 1e-3.
NORM_ATOL = 5e-3


@dataclass(frozen=True, eq=False)
class EvalResult:
    metrics: dict[str, Any]
    manifest: dict[str, Any]
    scores: ScoreResult
    budget_run: int | None


def bank_digest(embeddings: np.ndarray) -> str:
    """sha256 of the bank's dtype, shape, and bytes."""
    h = hashlib.sha256(f"{embeddings.dtype.str}{embeddings.shape}".encode())
    h.update(np.ascontiguousarray(embeddings).tobytes())
    return h.hexdigest()


def _check_normalized(embeddings: np.ndarray) -> None:
    if not np.issubdtype(embeddings.dtype, np.floating):
        raise ProtocolError(f"embeddings must be floating point, got {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ProtocolError("embedding bank contains NaN or inf")
    norms = np.linalg.norm(embeddings.astype(np.float32), axis=1)
    worst = float(np.max(np.abs(norms - 1.0)))
    if worst > NORM_ATOL:
        raise ProtocolError(
            f"embeddings are not L2-normalised (max | ||e|| - 1 | = {worst:.4g}); the "
            "protocol scores by inner product of unit vectors"
        )


def build_manifest(
    *,
    run_id: str,
    protocol: Protocol,
    flags: EvalFlags,
    embeddings: np.ndarray,
    cfg: Any | None = None,
    env: Any | None = None,
    model: str | None = None,
    chunk: int | None = None,
) -> dict[str, Any]:
    """Everything needed to say which code, data, and switches made a number.

    ``chunk`` is recorded because BLAS selects kernels by matrix shape: the
    chunk size moves scores by about 1 ulp, which can reorder an exact near-tie.
    """
    from lrfr.config import config_hash, git_sha

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "lrfr_version": lrfr.__version__,
        "git_sha": git_sha(),
        "model": model,
        "flags": flags.as_dict(),
        "scorer": {"chunk": chunk},
        "protocol": {
            "name": protocol.name,
            "fingerprint": protocol.fingerprint(),
            "score_shape": list(protocol.score_shape),
            "n_match": protocol.n_match,
            "n_distractor": protocol.n_distractor,
        },
        "embeddings": {
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "sha256": bank_digest(embeddings),
        },
        "config_hash": None,
        "seed": None,
        "env": None,
    }
    if cfg is not None:
        manifest["config_hash"] = config_hash(cfg)
        manifest["seed"] = int(cfg.seed)
    if env is not None:
        manifest["env"] = {
            "host": env.host,
            "device": env.device,
            "gpu_name": env.gpu_name,
            "driver_version": env.driver_version,
            "cuda_version": env.cuda_version,
            "python": env.python_version,
            "torch": env.torch_version,
            "numpy": env.numpy_version,
            "scipy": env.scipy_version,
        }
    return manifest


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")


def evaluate(
    embeddings: np.ndarray,
    protocol: Protocol,
    *,
    run_id: str,
    store: Store,
    budget: TestBudget,
    flags: EvalFlags | None = None,
    cfg: Any | None = None,
    env: Any | None = None,
    model: str | None = None,
    ranks: tuple[int, ...] = DEFAULT_RANKS,
    chunk: int = DEFAULT_CHUNK,
    topk: int = DEFAULT_TOPK,
    save_score_matrix: bool = False,
) -> EvalResult:
    """Score a bank on a protocol and persist the result.

    ``budget`` is required, not optional. A test-protocol run with no budget
    attached would be uncounted, so there is no code path that allows one.

    Raises:
        ProtocolError: The bank is malformed or does not match the protocol.
        BudgetExhausted: The protocol is charged and the budget is spent.
    """
    flags = flags or EvalFlags()
    if embeddings.ndim != 2 or embeddings.shape[0] != protocol.bank_size:
        raise ProtocolError(
            f"embedding bank shape {embeddings.shape} != protocol bank size {protocol.bank_size}"
        )
    _check_normalized(embeddings)
    if (flags.gallery == "match+distractor") != (protocol.n_distractor > 0):
        raise ProtocolError(
            f"flags.gallery={flags.gallery!r} but the protocol has {protocol.n_distractor} distractors"
        )

    manifest = build_manifest(
        run_id=run_id, protocol=protocol, flags=flags, embeddings=embeddings, cfg=cfg, env=env, model=model,
        chunk=chunk,
    )
    # Charge first: an exhausted budget must stop the run before anything is
    # written or scored.
    budget_run = budget.reserve(protocol.name, run_id, manifest)

    prefix = f"{run_id}/eval/{protocol.name}"
    store.put(f"{prefix}/manifest.json", kind="manifest", write_fn=lambda fh: fh.write(_json_bytes(manifest)))

    matrix_path = store.get(f"{prefix}/score_matrix_f16.npy") if save_score_matrix else None
    scores = score_protocol(embeddings, protocol, chunk=chunk, topk=topk, score_matrix_path=matrix_path)

    metrics: dict[str, Any] = {
        "run_id": run_id,
        "protocol": protocol.name,
        "score_shape": list(scores.score_shape),
        "n_probe": protocol.n_probe,
        "n_tie_affected": scores.n_tie_affected,
        "budget_run": budget_run,
        "budget_declared": budget.declared if budget_run is not None else None,
        **rank_accuracy(scores.rank_opt, scores.rank_pes, ranks),
        "cmc": cmc(scores.rank_opt, CMC_MAX_RANK).tolist(),
    }
    store.put(f"{prefix}/metrics.json", kind="results", write_fn=lambda fh: fh.write(_json_bytes(metrics)))

    buf = io.BytesIO()
    np.savez(
        buf,
        rank_opt=scores.rank_opt,
        rank_pes=scores.rank_pes,
        best_mate_score=scores.best_mate_score,
        best_mate_pos=scores.best_mate_pos,
        topk_pos=scores.topk_pos,
        topk_score=scores.topk_score,
        probe_labels=protocol.probe_labels,
        gallery_labels=protocol.gallery_labels,
    )
    store.put(f"{prefix}/ranks.npz", kind="results", write_fn=lambda fh: fh.write(buf.getvalue()))

    if budget_run is not None:
        budget.complete(budget_run, run_id, {k: v for k, v in metrics.items() if k != "cmc"})

    figures = "  ".join(f"R{k}={metrics[f'rank{k}'] * 100:.2f}" for k in ranks)
    charged = f" [test run {budget_run}/{budget.declared}]" if budget_run is not None else ""
    print(
        f"[lrfr.eval] {protocol.name}{charged}: {figures}  "
        f"score_matrix={scores.score_shape[0]}x{scores.score_shape[1]}",
        file=sys.stdout,
    )
    return EvalResult(metrics=metrics, manifest=manifest, scores=scores, budget_run=budget_run)
