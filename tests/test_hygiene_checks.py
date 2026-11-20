"""The two hygiene scripts have teeth: each check fails on the input it exists to catch.

A checker that only ever runs against the clean input it was written alongside
proves nothing. Every check in scripts/03_check_notebook_hygiene.py and
scripts/04_check_lockfile.py is driven here against a deliberately broken input
and asserted to fail -- and the false-positive guards (empty and comment-only
cells, a genuinely cited runtime exemption) are asserted to pass.

Both scripts are run as subprocesses, exactly as a person or a later phase runs
them, rather than imported: their file names are not importable module names,
and the exit code IS their interface.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCKFILE_CHECK = REPO_ROOT / "scripts" / "04_check_lockfile.py"
NOTEBOOK_CHECK = REPO_ROOT / "scripts" / "03_check_notebook_hygiene.py"
MANIFEST = REPO_ROOT / "requirements.lock.txt"

BOOTSTRAP = (
    "import sys, pathlib\n"
    "def _find_repo():\n"
    "    return pathlib.Path.cwd()\n"
    "# Resolution disabled on purpose.\n"
    'get_ipython().run_line_magic("pip", "install -q --no-deps -r requirements.lock.txt")\n'
    "import lrfr\n"
    "from lrfr.env import resolve_env\n"
    "ENV = resolve_env()"
)


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)


# ---------------------------------------------------------------------------
# scripts/04_check_lockfile.py
# ---------------------------------------------------------------------------


def _manifest(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "requirements.lock.txt"
    path.write_text(text, encoding="utf-8")
    return path


def _runtime_block(text: str, entry: str) -> str:
    marker = "#   (none -- everything reachable is pinned)\n"
    assert marker in text
    return text.replace(marker, f"#   - {entry}\n")


def test_committed_manifest_is_closed() -> None:
    result = _run(LOCKFILE_CHECK, str(MANIFEST))
    assert result.returncode == 0, result.stderr
    assert "closed" in result.stdout


def test_dropping_a_required_pin_fails_naming_it(tmp_path) -> None:
    """Pin branch: pyyaml is required by omegaconf and huggingface-hub."""
    text = MANIFEST.read_text(encoding="utf-8").replace("pyyaml==6.0.3\n", "")
    result = _run(LOCKFILE_CHECK, str(_manifest(tmp_path, text)))
    assert result.returncode != 0
    assert "UNACCOUNTED: pyyaml" in result.stderr


def test_moving_a_required_pin_into_the_runtime_block_uncited_still_fails(tmp_path) -> None:
    """Header-block branch: the exemption block is not an escape hatch."""
    text = MANIFEST.read_text(encoding="utf-8").replace("pyyaml==6.0.3\n", "")
    text = _runtime_block(text, "pyyaml")
    result = _run(LOCKFILE_CHECK, str(_manifest(tmp_path, text)))
    assert result.returncode != 0
    assert "UNCITED: pyyaml" in result.stderr
    assert "UNACCOUNTED: pyyaml" in result.stderr


def test_a_citation_to_a_line_that_does_not_say_preinstalled_fails(tmp_path) -> None:
    text = MANIFEST.read_text(encoding="utf-8").replace("pyyaml==6.0.3\n", "")
    text = _runtime_block(text, "pyyaml  STACK.md:1")
    result = _run(LOCKFILE_CHECK, str(_manifest(tmp_path, text)))
    assert result.returncode != 0
    assert "UNCITED: pyyaml" in result.stderr


def test_a_genuine_citation_is_accepted(tmp_path) -> None:
    """False-positive guard: STACK.md documents safetensors as preinstalled."""
    stack = (REPO_ROOT / ".planning" / "research" / "STACK.md").read_text(encoding="utf-8").splitlines()
    line = next(i for i, text in enumerate(stack, 1) if "**safetensors**" in text and "preinstalled" in text)

    text = MANIFEST.read_text(encoding="utf-8").replace("safetensors==0.8.0\n", "")
    text = _runtime_block(text, f"safetensors  STACK.md:{line}")
    result = _run(LOCKFILE_CHECK, str(_manifest(tmp_path, text)))
    assert result.returncode == 0, result.stderr
    assert "1 cited runtime-image exemptions" in result.stdout


def test_pinning_a_preinstalled_framework_package_fails(tmp_path) -> None:
    text = MANIFEST.read_text(encoding="utf-8") + "torch==2.10.0\n"
    result = _run(LOCKFILE_CHECK, str(_manifest(tmp_path, text)))
    assert result.returncode != 0
    assert "torch must never be installed" in result.stderr


def test_manifest_has_no_install_line_for_the_quartet() -> None:
    install_lines = [
        line for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")
    ]
    names = {line.split("==", 1)[0].lower() for line in install_lines}
    assert not names & {"torch", "torchvision", "numpy", "scipy"}
    assert len(install_lines) >= 4


# ---------------------------------------------------------------------------
# scripts/03_check_notebook_hygiene.py
# ---------------------------------------------------------------------------


def _notebook(tmp_path: Path, *sources: str, bootstrap: str = BOOTSTRAP) -> Path:
    cells = [new_markdown_cell("# test"), new_code_cell(bootstrap)]
    cells += [new_code_cell(source) for source in sources]
    path = tmp_path / "nb.ipynb"
    nbformat.write(new_notebook(cells=cells), path)
    return path


def _check(path: Path) -> subprocess.CompletedProcess:
    return _run(NOTEBOOK_CHECK, "--worktree", str(path))


PRODUCER = 'from lrfr.config import load_config\nCFG = load_config("configs/base.yaml")'
CONSUMER = "print(CFG.seed)"


def test_committed_setup_notebook_is_clean() -> None:
    result = _run(NOTEBOOK_CHECK, str(REPO_ROOT / "notebooks" / "00_setup.ipynb"))
    assert result.returncode == 0, result.stderr


def test_thin_client_notebook_passes(tmp_path) -> None:
    result = _check(_notebook(tmp_path, "print(ENV.host)", PRODUCER, CONSUMER))
    assert result.returncode == 0, result.stderr


def test_empty_and_comment_only_cells_are_exempt(tmp_path) -> None:
    result = _check(_notebook(tmp_path, PRODUCER, "", "# just a note\n# and another", CONSUMER))
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("empty body") == 2


def test_forward_reference_fails_because_propagation_is_document_ordered(tmp_path) -> None:
    result = _check(_notebook(tmp_path, CONSUMER, PRODUCER))
    assert result.returncode != 0
    assert "check 4" in result.stderr and "cell 2" in result.stderr


def test_inline_computation_without_the_package_fails(tmp_path) -> None:
    result = _check(_notebook(tmp_path, PRODUCER, "scores = [0.9, 0.4]\nprint(sum(scores) / len(scores))"))
    assert result.returncode != 0
    assert "check 4" in result.stderr and "cell 3" in result.stderr


@pytest.mark.parametrize(
    "source",
    [
        "def helper(x):\n    return ENV",
        "class Thing:\n    env = ENV",
        "if ENV:\n    for i in range(3):\n        print(ENV, i)",
        "while False:\n    print(ENV)",
    ],
)
def test_definitions_and_loops_fail_even_when_nested(tmp_path, source) -> None:
    result = _check(_notebook(tmp_path, source))
    assert result.returncode != 0
    assert "check 3" in result.stderr


def test_comprehension_is_allowed(tmp_path) -> None:
    result = _check(_notebook(tmp_path, "print([v for v in ENV.version_mismatches])"))
    assert result.returncode == 0, result.stderr


def test_outputs_and_execution_counts_fail(tmp_path) -> None:
    path = _notebook(tmp_path, "print(ENV.host)")
    nb = nbformat.read(path, as_version=4)
    nb.cells[2].outputs = [new_output("stream", name="stdout", text="local\n")]
    nb.cells[2].execution_count = 1
    nbformat.write(nb, path)

    result = _check(path)
    assert result.returncode != 0
    assert "check 2" in result.stderr


def test_install_with_resolution_enabled_fails(tmp_path) -> None:
    bootstrap = BOOTSTRAP.replace(" --no-deps", "")
    result = _check(_notebook(tmp_path, "print(ENV.host)", bootstrap=bootstrap))
    assert result.returncode != 0
    assert "check 5" in result.stderr


def test_a_comment_mentioning_the_flag_does_not_satisfy_check_5(tmp_path) -> None:
    bootstrap = BOOTSTRAP.replace(" --no-deps", "").replace(
        "# Resolution disabled on purpose.", "# Resolution disabled on purpose with --no-deps."
    )
    result = _check(_notebook(tmp_path, "print(ENV.host)", bootstrap=bootstrap))
    assert result.returncode != 0


@pytest.mark.parametrize(
    "line",
    ["%pip install -q -r requirements.lock.txt", "%pip install --no-deps -e .", "%run scripts/00_skeleton_smoke.py"],
)
def test_unsafe_magic_lines_fail(tmp_path, line) -> None:
    result = _check(_notebook(tmp_path, f"{line}\nprint(ENV.host)"))
    assert result.returncode != 0
    assert "check 5" in result.stderr
