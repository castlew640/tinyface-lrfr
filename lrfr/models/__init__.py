"""Model components: backbones and margin heads.

PURITY: modules here may import torch and third-party model libraries, but
nothing project-local. No I/O, no config globals, no filesystem. This is what
makes the margin head trivially unit-testable and is asserted by a grep in the
plan's acceptance criteria.
"""
