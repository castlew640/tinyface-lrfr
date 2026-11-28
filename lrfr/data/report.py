"""One JSON report per data-prep session, written atomically.

The report carries what a reviewer needs to check Phase 2 without the data:
the archive digest, the directory tree, the evaluation code shipped with the
dataset, protocol counts read from the files, manifest counts and digest, and
native-size statistics. It contains filenames and numbers only, never pixels,
so it can be brought back into the repository.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lrfr.storage import atomic_write

__all__ = ["write_report"]


def write_report(path: Path, **sections: Any) -> Path:
    """Write ``sections`` as indented JSON. Non-JSON values are stringified."""
    text = json.dumps(sections, indent=1, sort_keys=True, default=str) + "\n"
    return atomic_write(Path(path), lambda fh: fh.write(text.encode("utf-8")))
