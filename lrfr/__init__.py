"""Low-resolution face recognition on the TinyFace benchmark.

Nothing executes at import time anywhere in this package: no directory
creation, no mounting, no network, no filesystem probe. That is what lets the
identical code run under ``python scripts/...`` and inside a notebook cell, and
it is asserted by a test that snapshots the working tree across an import.

Submodules are deliberately NOT imported here. ``import lrfr`` stays cheap and
side-effect-free; callers import what they need explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
