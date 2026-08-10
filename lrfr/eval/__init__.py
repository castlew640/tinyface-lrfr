"""Evaluation harness: protocol loading, scoring, CMC/DIR metrics (Phase 3).

BOUNDARY: this package must never import from ``lrfr.train``. The reverse
direction is permitted for monitoring only. A one-line import-grep test lands
in Phase 3; the directory split exists from day one so the boundary is obvious
before anything is written that could violate it.

``lrfr.train.checkpoint`` writes a file that eval may read BY PATH -- the
output crosses the boundary, never the import.
"""
