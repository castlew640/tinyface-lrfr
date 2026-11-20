#!/usr/bin/env python
"""Prove a COMMITTED notebook carries no outputs, no logic, and a safe install.

Reads the notebook blob at HEAD -- not the working-tree file -- because the
claim is about git history: a notebook committed from a hosted session where
the stripping hook was never installed is exactly the case this backstops.
``--worktree`` checks the file on disk instead, for authoring and tests.

Five checks; the first code cell is the BOOTSTRAP and is exempt from 3 and 4.

  1. At least one code cell exists.
  2. No code cell has outputs or a non-null execution count.
  3. No other code cell contains a function definition, class definition, or
     loop statement ANYWHERE in its syntax tree. The whole tree is walked --
     the outermost statements alone would miss a loop nested inside an `if`,
     and a text scan would trip over the same words inside a string.
     Comprehensions are expressions, not loop statements, and are allowed.
  4. Every other code cell references the package. Checks 1-3 pass a cell that
     defines nothing and loops over nothing but computes a metric inline; this
     is the check that actually catches inline pipeline logic. The allowed set
     is `lrfr`, every name bound by importing from `lrfr`, and every name
     assigned at a cell's top level from an expression that already references
     the set. It is built in DOCUMENT ORDER: a name bound in cell N is allowed
     in cell N+1 but not retroactively in cell N, because that is the order a
     reader runs the notebook in.
  5. Every package install has dependency resolution disabled and none is an
     editable install; no cell uses the run-a-script magic. Comments are
     stripped first, so a comment mentioning the flag cannot satisfy it.

A cell whose parsed body is EMPTY -- blank, or comments only -- holds no logic
and is exempt from 3 and 4. The exemption is on the parsed body, not the raw
text, so a comment-only cell is covered too.

    python scripts/03_check_notebook_hygiene.py notebooks/00_setup.ipynb
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

PACKAGE = "lrfr"

_FORBIDDEN = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor, ast.While)

#: An IPython line magic or shell escape at the start of a line.
_MAGIC_RE = re.compile(r"^\s*[%!]")


def _read(path: Path, worktree: bool) -> dict:
    if worktree:
        return json.loads(path.read_text(encoding="utf-8"))
    path = path.resolve()
    top = Path(
        subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    blob = subprocess.run(
        ["git", "-C", str(top), "show", f"HEAD:{path.relative_to(top).as_posix()}"],
        capture_output=True,
        text=True,
    )
    if blob.returncode != 0:
        raise SystemExit(f"{path}: not committed at HEAD ({blob.stderr.strip()})")
    return json.loads(blob.stdout)


def _source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _strip_comment(line: str) -> str:
    """Drop a trailing comment. Good enough for install lines, which do not
    carry `#` inside quoted strings."""
    return line.split("#", 1)[0]


def _parse(source: str) -> ast.Module:
    """Parse a cell, blanking magic lines so the rest is still checked."""
    lines = ["pass" if _MAGIC_RE.match(line) else line for line in source.splitlines()]
    return ast.parse("\n".join(lines))


def _install_problems(source: str) -> list[str]:
    """Check 5 for one cell, over both magic lines and get_ipython() calls."""
    problems: list[str] = []
    commands: list[str] = []

    for line in source.splitlines():
        code = _strip_comment(line).strip()
        if _MAGIC_RE.match(code):
            if re.match(r"^%run\b", code):
                problems.append("uses %run, which is not an import mechanism")
            if re.search(r"\bpip\b.*\binstall\b", code):
                commands.append(code)

    for node in ast.walk(_parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"run_line_magic", "system"}
            and node.args
        ):
            # Constant pieces only: comments are already gone at the AST level,
            # and an f-string's literal parts carry the flags.
            text = " ".join(
                n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            )
            if node.func.attr == "run_line_magic" and text.split(" ", 1)[0] == "run":
                problems.append("uses the run magic, which is not an import mechanism")
            if re.search(r"\bpip\b.*\binstall\b", text):
                commands.append(text)

    for command in commands:
        if "--no-deps" not in command.split():
            problems.append(f"install without dependency resolution disabled: {command!r}")
        if re.search(r"(^|\s)(-e|--editable)(\s|$)", command):
            problems.append(f"editable install: {command!r}")
    return problems


def _import_bindings(tree: ast.AST) -> set[str]:
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == PACKAGE or alias.name.startswith(PACKAGE + "."):
                    bound.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == PACKAGE or node.module.startswith(PACKAGE + "."):
                bound.update(alias.asname or alias.name for alias in node.names)
    return bound


def _loaded_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _target_names(target: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _propagate(tree: ast.Module, allowed: set[str]) -> None:
    """Extend ``allowed`` with this cell's lrfr imports and top-level assignments
    from allowed names, statement by statement in order."""
    for stmt in tree.body:
        allowed |= _import_bindings(stmt)
        if isinstance(stmt, ast.Assign) and _loaded_names(stmt.value) & allowed:
            for target in stmt.targets:
                allowed |= _target_names(target)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if _loaded_names(stmt.value) & allowed:
                allowed |= _target_names(stmt.target)


def check(path: Path, *, worktree: bool = False) -> int:
    notebook = _read(path, worktree)
    code_cells = [
        (index, cell) for index, cell in enumerate(notebook.get("cells", [])) if cell.get("cell_type") == "code"
    ]
    failures: dict[str, list[str]] = {}

    def fail(check_name: str, message: str) -> None:
        failures.setdefault(check_name, []).append(message)

    # 1
    if not code_cells:
        fail("1 code cells exist", "notebook has no code cells")

    # 2
    for index, cell in code_cells:
        if cell.get("outputs"):
            fail("2 no outputs", f"cell {index}: {len(cell['outputs'])} output(s) present")
        if cell.get("execution_count") is not None:
            fail("2 no outputs", f"cell {index}: execution_count={cell['execution_count']}")

    allowed: set[str] = {PACKAGE}
    report: list[str] = []
    for position, (index, cell) in enumerate(code_cells):
        source = _source(cell)
        try:
            tree = _parse(source)
        except SyntaxError as exc:
            fail("3/4 parse", f"cell {index}: does not parse ({exc.msg}, line {exc.lineno})")
            continue

        # 5
        for problem in _install_problems(source):
            fail("5 safe install", f"cell {index}: {problem}")

        is_bootstrap = position == 0
        exempt_empty = not tree.body

        if not is_bootstrap and not exempt_empty:
            # 3
            forbidden = sorted({type(n).__name__ for n in ast.walk(tree) if isinstance(n, _FORBIDDEN)})
            if forbidden:
                fail("3 no definitions or loops", f"cell {index}: contains {', '.join(forbidden)}")

            # 4 -- checked against what was allowed BEFORE this cell's own
            # bindings, plus its own lrfr imports (an import is a reference).
            references = (_loaded_names(tree) & allowed) | _import_bindings(tree)
            if not references:
                fail("4 references the package", f"cell {index}: references nothing from {PACKAGE}")
            else:
                report.append(f"cell {index}: ok (uses {', '.join(sorted(references))})")
        elif is_bootstrap:
            report.append(f"cell {index}: bootstrap (exempt from checks 3 and 4)")
        else:
            report.append(f"cell {index}: empty body (exempt from checks 3 and 4)")

        _propagate(tree, allowed)

    source_label = "working tree" if worktree else "HEAD"
    if failures:
        print(f"{path} ({source_label}): FAILED", file=sys.stderr)
        for name, messages in failures.items():
            print(f"  check {name}:", file=sys.stderr)
            for message in messages:
                print(f"    - {message}", file=sys.stderr)
        return 1

    print(f"{path} ({source_label}): clean -- {len(code_cells)} code cells checked")
    for line in report:
        print(f"  {line}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebook", type=Path)
    parser.add_argument(
        "--worktree", action="store_true", help="Check the file on disk instead of the HEAD blob"
    )
    args = parser.parse_args(argv)
    return check(args.notebook, worktree=args.worktree)


if __name__ == "__main__":
    raise SystemExit(main())
