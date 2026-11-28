"""Typed config schema, YAML + dotlist resolution, ``config_hash``, and ``git_sha``.

dataclass schema + YAML + OmegaConf. Deliberately NOT full Hydra: its ``@hydra.main``
decorator and working-directory rewriting fight notebooks, and a notebook is
where this project's demo artifact lives.

The dotlist override path is the point, not a convenience. A script passes
``--set train.lr=1e-4`` and a notebook passes ``["train.lr=1e-4"]``, and both
resolve to the identical config -- that equivalence is a requirement, because a
result produced in a cell must be reproducible from a script and vice versa.

The dataclasses own the SCHEMA; ``configs/base.yaml`` supplies the VALUES. Data,
model, and loss sub-schemas carry provisional defaults that firm up in later
phases. What has to be right now is the hashing and serialization contract:
``config_hash`` becomes a checkpoint guard, and silent config drift on resume is
the worst class of reproducibility bug precisely because nothing errors.

RESOLUTION IS CLOSED OVER ITS INPUTS. Only the YAML file and explicit dotlist
overrides feed a resolved config. The process environment is never merged in,
and ``oc.env`` interpolation is rejected outright, because the resolved config is
serialized to disk and hashed -- an interpolated secret would be written into an
artifact and folded into a hash that gets recorded in every checkpoint.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

from lrfr.storage import atomic_write

__all__ = [
    "CONFIG_HASH_LEN",
    "Cfg",
    "DataCfg",
    "EvalCfg",
    "LossCfg",
    "ModelCfg",
    "StorageCfg",
    "TrainCfg",
    "config_hash",
    "git_sha",
    "load_config",
    "save_resolved_config",
]

#: Truncation length of the config hash, in hex characters. 16 hex chars is 64
#: bits -- ample for detecting accidental drift, which is the threat here. This
#: is not a security digest and must never be relied on as one.
CONFIG_HASH_LEN = 16

#: Matches an actual environment interpolation -- ``${oc.env:VAR}`` and the older
#: ``${env:VAR}`` -- rather than the bare substring "oc.env". A substring scan
#: would also fire on any COMMENT that merely mentions the rule, which is both
#: wrong and a trap for the next person who documents this behaviour in a YAML
#: file. Match the syntax, not the topic.
_ENV_INTERPOLATION_RE = re.compile(r"\$\{\s*(?:oc\.)?env\s*:")


@dataclass
class DataCfg:
    """Dataset staging and loading. Firms up in Phase 2."""

    root: str = "data/tinyface"
    split: str = "test"
    image_size: int = 112
    num_workers: int = 2
    batch_size: int = 128


@dataclass
class ModelCfg:
    """Backbone selection. Firms up in Phase 4."""

    backbone: str = "ir101"
    pretrained: str = "minchul/cvlface_adaface_ir101_webface12m"
    emb_dim: int = 512


@dataclass
class LossCfg:
    """Margin head selection. Consumed by lrfr.models.heads."""

    margin_head: str = "arcface"
    margin: float = 28.6
    scale: float = 64.0
    num_classes: int = 2570


@dataclass
class TrainCfg:
    """Optimization. No v1 consumer -- the consumer is the deferred v2 arm."""

    epochs: int = 1
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 5e-4
    amp: bool = True


@dataclass
class EvalCfg:
    """Evaluation switches that change results silently, plus scorer sizing.

    ``flip_test`` and ``fusion_method`` default to the reference script's values
    and are recorded in every run manifest (INFRA-09).
    """

    flip_test: bool = True
    fusion_method: str = "pre_norm_vector_add"
    chunk: int = 256
    topk: int = 50
    save_score_matrix: bool = False
    test_budget: int = 3


@dataclass
class StorageCfg:
    """Where artifacts go, and whether the durability mirror is active."""

    runs_root: Optional[str] = None
    mirror_enabled: bool = False
    hub_repo_id: Optional[str] = None


@dataclass
class Cfg:
    """Top-level resolved configuration."""

    seed: int = 1337
    run_id: str = "dev"
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)


def load_config(yaml_path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    """Resolve the structured schema against a YAML file and dotlist overrides.

    Args:
        yaml_path: Path to the YAML values file.
        overrides: Dotlist entries such as ``["train.lr=1e-4", "seed=7"]``.
            Identical in form whether they came from a CLI or a notebook cell.

    Raises:
        ValueError: The YAML uses ``oc.env`` interpolation. Refused rather than
            resolved: the result is hashed and written to disk, so pulling the
            process environment in would leak it into every artifact.
    """
    yaml_path = Path(yaml_path)
    raw = yaml_path.read_text(encoding="utf-8")
    if _ENV_INTERPOLATION_RE.search(raw):
        raise ValueError(
            f"{yaml_path} uses environment interpolation. Config is serialized and "
            "hashed, so environment values must not enter it. Pass the value as an "
            "explicit dotlist override instead."
        )

    merged = OmegaConf.merge(OmegaConf.structured(Cfg), OmegaConf.load(yaml_path))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))
    return merged  # type: ignore[return-value]


def config_hash(cfg: Any) -> str:
    """Stable short hash of the RESOLVED, key-sorted config.

    Hashing the resolved-and-sorted rendering rather than the source file is what
    makes the hash insensitive to key order and comment churn while still
    catching a genuine value change. This becomes a checkpoint guard, so it must
    be reproducible across sessions on identical inputs.
    """
    rendered = OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:CONFIG_HASH_LEN]


def save_resolved_config(cfg: Any, path: Path) -> Path:
    """Write the resolved config atomically, so a killed run leaves no half file."""
    rendered = OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True)
    return atomic_write(Path(path), lambda fh: fh.write(rendered.encode("utf-8")))


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_sha() -> str:
    """Short commit sha, suffixed ``-dirty`` when the working tree is modified.

    Returns ``"unknown"`` outside a git checkout rather than raising -- a hosted
    notebook may run from an unpacked archive, and refusing to record anything
    would be worse than recording that the code state is unattributable.

    The dirty flag matters: a result produced from an uncommitted tree cannot be
    reconstructed from its sha alone, and the flag is what makes that visible
    instead of quietly implied.
    """
    repo_root = Path(__file__).resolve().parent.parent
    sha = _git(["rev-parse", "--short", "HEAD"], repo_root)
    if not sha:
        return "unknown"
    status = _git(["status", "--porcelain"], repo_root)
    return f"{sha}-dirty" if status else sha
