"""Runner, test budget, val mini-protocol, the eval-never-imports-train boundary,
and full-shape memory (EVAL-06/08/09/10, INFRA-09)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from lrfr.eval import runner as runner_mod
from lrfr.eval.budget import BudgetExhausted, TestBudget
from lrfr.eval.embed import EvalFlags
from lrfr.eval.protocol import (
    TINYFACE_EXPECTED,
    ProtocolCounts,
    ProtocolError,
    build_protocol,
    parse_label,
)
from lrfr.eval.runner import evaluate
from lrfr.eval.score import score_protocol
from lrfr.eval.synthetic import make_synthetic
from lrfr.eval.valproto import (
    load_val_protocol,
    make_val_protocol,
    val_role_lists,
    write_val_protocol,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SMALL = ProtocolCounts(probe=40, match=50, distractor=400, identities=20)


@pytest.fixture
def small():
    syn = make_synthetic(SMALL, dim=16, noise=0.8, seed=2)
    proto = build_protocol(syn.bank_keys, syn.lists, expected=syn.counts, name="tinyface_test")
    return syn, proto


def _run(syn, proto, store, budget, run_id="r1", **kw):
    return evaluate(syn.embeddings, proto, run_id=run_id, store=store, budget=budget, **kw)


def test_end_to_end_writes_artifacts_and_manifest(small, tmp_store, tmp_path, base_cfg, capsys):
    syn, proto = small
    budget = TestBudget(tmp_path / "budget.jsonl")
    res = _run(syn, proto, tmp_store, budget, cfg=base_cfg, model="synthetic")

    out = capsys.readouterr().out
    assert "score_matrix=40x450" in out and "[test run 1/3]" in out
    root = tmp_store.get("r1/eval/tinyface_test")
    metrics = json.loads((root / "metrics.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    ranks = np.load(root / "ranks.npz")

    assert metrics["score_shape"] == [40, 450]
    assert set(metrics) >= {"rank1", "rank5", "rank10", "rank20", "cmc"}
    assert len(metrics["cmc"]) == 100
    assert metrics == res.metrics
    assert ranks["rank_opt"].shape == (40,) and ranks["topk_pos"].shape == (40, 50)

    # INFRA-09: config, git sha, seed, and the result-affecting flags.
    assert manifest["config_hash"] and manifest["git_sha"] and manifest["seed"] == 1337
    assert manifest["flags"]["flip_test"] is True
    assert manifest["flags"]["fusion_method"] == "pre_norm_vector_add"
    assert manifest["scorer"]["chunk"] == 256
    assert manifest["protocol"]["fingerprint"] == proto.fingerprint()
    assert len(manifest["embeddings"]["sha256"]) == 64


def test_budget_is_enforced_and_logged(small, tmp_store, tmp_path):
    syn, proto = small
    budget = TestBudget(tmp_path / "budget.jsonl", declared=2)
    _run(syn, proto, tmp_store, budget, run_id="a")
    _run(syn, proto, tmp_store, budget, run_id="b")
    with pytest.raises(BudgetExhausted):
        _run(syn, proto, tmp_store, budget, run_id="c")
    assert not tmp_store.exists("c/eval/tinyface_test/manifest.json"), "refused run wrote files"

    events = [(r["event"], r["n"]) for r in budget.records()]
    assert events == [("reserve", 1), ("complete", 1), ("reserve", 2), ("complete", 2)]
    assert budget.remaining() == 0


def test_crashed_run_still_counts(small, tmp_store, tmp_path, monkeypatch):
    syn, proto = small
    budget = TestBudget(tmp_path / "budget.jsonl")

    def boom(*a, **k):
        raise RuntimeError("preempted")

    monkeypatch.setattr(runner_mod, "score_protocol", boom)
    with pytest.raises(RuntimeError):
        _run(syn, proto, tmp_store, budget)
    assert budget.spent() == 1
    assert [r["event"] for r in budget.records()] == ["reserve"]


def test_torn_budget_log_is_refused_not_skipped(tmp_path):
    path = tmp_path / "budget.jsonl"
    path.write_text('{"event": "reserve", "n": 1}\n{"event": "res')
    with pytest.raises(ValueError, match="not valid JSON"):
        TestBudget(path).spent()


def test_uncharged_protocol_is_free(small, tmp_store, tmp_path):
    syn, _ = small
    proto = build_protocol(syn.bank_keys, syn.lists, expected=syn.counts, name="tinyface_val")
    budget = TestBudget(tmp_path / "budget.jsonl", declared=0)
    res = _run(syn, proto, tmp_store, budget)
    assert res.budget_run is None and budget.records() == []


def test_unnormalised_or_mismatched_bank_is_refused(small, tmp_store, tmp_path):
    syn, proto = small
    budget = TestBudget(tmp_path / "budget.jsonl")
    with pytest.raises(ProtocolError, match="L2-normalised"):
        evaluate(syn.embeddings * 2, proto, run_id="x", store=tmp_store, budget=budget)
    with pytest.raises(ProtocolError, match="bank"):
        evaluate(syn.embeddings[:-1], proto, run_id="x", store=tmp_store, budget=budget)
    nan = syn.embeddings.copy()
    nan[0, 0] = np.nan
    with pytest.raises(ProtocolError, match="NaN"):
        evaluate(nan, proto, run_id="x", store=tmp_store, budget=budget)
    with pytest.raises(ProtocolError, match="distractors"):
        evaluate(syn.embeddings, proto, run_id="x", store=tmp_store, budget=budget,
                 flags=EvalFlags(gallery="match_only"))
    assert budget.spent() == 0, "refused inputs must not consume budget"


def test_fp16_bank_is_accepted(small, tmp_store, tmp_path):
    syn, proto = small
    res = evaluate(syn.embeddings.astype(np.float16), proto, run_id="h", store=tmp_store,
                   budget=TestBudget(tmp_path / "b.jsonl"))
    full = evaluate(syn.embeddings, proto, run_id="f", store=tmp_store,
                    budget=TestBudget(tmp_path / "b2.jsonl"))
    assert abs(res.metrics["rank1"] - full.metrics["rank1"]) <= 1 / proto.n_probe


# --- validation mini-protocol -------------------------------------------------


def _train_keys(n_ids=300, seed=0):
    rng = np.random.default_rng(seed)
    keys = []
    for ident in range(5000, 5000 + n_ids):
        for j in range(int(rng.integers(1, 6))):
            keys.append(f"Training_Set/{ident}_{j + 1}.jpg")
    return keys


def test_val_protocol_is_deterministic_and_well_formed(tmp_path):
    train = _train_keys()
    distractors = [f"Gallery_Distractor/d_{i}.jpg" for i in range(2000)]
    a = make_val_protocol(train, distractors, n_identities=50, n_distractors=500, seed=7)
    b = make_val_protocol(list(reversed(train)), distractors[::-1], n_identities=50, n_distractors=500, seed=7)
    assert a == b, "split depends on input order"
    assert make_val_protocol(train, distractors, n_identities=50, n_distractors=500, seed=8) != a

    lists, counts = val_role_lists(a)
    ids = set(a["val_identities"])
    held_out_train = {parse_label(k) for k in train} - ids
    proto = build_protocol(
        lists.keys(), lists, expected=counts, name="tinyface_val", train_identities=held_out_train
    )
    assert proto.n_probe == counts.probe and counts.identities == 50
    assert not set(a["probe"]) & set(a["match"])

    path = write_val_protocol(a, tmp_path / "val.json")
    assert load_val_protocol(path)["probe"] == a["probe"]
    with pytest.raises(FileExistsError):
        write_val_protocol(a, path)

    tampered = json.loads(path.read_text())
    tampered["probe"] = tampered["probe"][1:]
    path.write_text(json.dumps(tampered))
    with pytest.raises(ProtocolError, match="sha256"):
        load_val_protocol(path)


def test_val_protocol_does_not_touch_global_rng():
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    make_val_protocol(_train_keys(), [f"Gallery_Distractor/d_{i}.jpg" for i in range(100)],
                      n_identities=10, n_distractors=10)
    assert np.random.random() == expected


# --- EVAL-08: eval never imports train ----------------------------------------


def test_eval_package_has_no_train_import_statically():
    offenders = []
    for path in sorted((REPO_ROOT / "lrfr" / "eval").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:  # relative import: resolve against lrfr.eval
                    base = "lrfr.eval." + base if node.level == 1 else "lrfr." + base
                names = [base] + [f"{base}.{a.name}" for a in node.names]
            offenders += [f"{path.name}: {n}" for n in names if n == "lrfr.train" or n.startswith("lrfr.train.")]
    assert not offenders, offenders


def test_importing_every_eval_module_loads_no_train_module():
    mods = sorted(p.stem for p in (REPO_ROOT / "lrfr" / "eval").glob("*.py") if p.stem != "__init__")
    code = (
        "import sys; sys.path.insert(0, %r)\n" % str(REPO_ROOT)
        + "".join(f"import lrfr.eval.{m}\n" for m in mods)
        + "bad = [m for m in sys.modules if m.startswith('lrfr.train')]\n"
        + "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT)


# --- full TinyFace shape within free-tier memory --------------------------------


def test_full_shape_scoring_peak_memory_is_bounded():
    """P x G = 3728 x 157871. Peak Python-tracked memory stays far below ~12 GB.

    The dense float32 score matrix alone would be 2.35 GB; the chunked scorer
    must stay well under that on top of the bank itself.
    """
    syn = make_synthetic(TINYFACE_EXPECTED, dim=32, noise=0.8, seed=0)
    proto = build_protocol(syn.bank_keys, syn.lists, expected=syn.counts)
    bank_bytes = syn.embeddings.nbytes
    tracemalloc.start()
    try:
        res = score_protocol(syn.embeddings, proto)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res.score_shape == (3728, 157871)
    dense = 3728 * 157871 * 4
    assert peak - bank_bytes < dense / 2, f"peak {peak / 1e9:.2f} GB"
