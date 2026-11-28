"""Evaluation harness: protocol, scoring, metrics, budget, and run manifests.

Modules: ``protocol`` (gallery construction and validation, frozen),
``score`` (chunked counting-reduction ranks), ``metrics`` (CMC, Rank-k, and the
reference ``DIR_FAR`` port), ``embed`` (Embedder interface, flip fusion,
EvalFlags), ``budget`` (test-protocol run budget), ``valproto`` (validation
mini-protocol), ``runner`` (``evaluate``), ``synthetic`` (data-free protocol).

BOUNDARY: this package never imports from ``lrfr.train``. The reverse direction
is permitted for monitoring only. Enforced by ``tests/test_eval_runner.py``
with both an AST scan and a fresh-interpreter ``sys.modules`` check.

``lrfr.train.checkpoint`` writes a file that eval may read BY PATH -- the
output crosses the boundary, never the import.
"""
