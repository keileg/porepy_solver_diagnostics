"""Classify the change between two versions of a standalone Coso runscript.

The standalone runscripts (``runscript_4_standalone.py`` in the Coso repository) are
edited by people who do not use the harness. Before a new version is run or
compared, the harness needs to know what changed: a commit that only touches comments
or the description changes nothing a run can see, one that moves a constant or a
default changes the setup, and one that changes code changes the behaviour.

The classification covers the script and every module of the Coso repository it imports
(``physical_model``, ``run_config``, ...), since the script's behaviour depends on them
as much as on itself. Verdicts, from the least to the most:

- ``identical``: no file of the closure differs;
- ``docs-only``: text differs, but the code, read as a syntax tree without docstrings,
  does not (comments, docstrings, formatting, the description);
- ``constants``: only the values of module-level constants given as literals differ;
- ``data``: code is unchanged but a data file the setup reads differs (``DATA_PATHS``);
- ``code``: anything else, including a module added or removed from the closure.

A syntax-tree hash is comparable only for one Python version, so hashes are not stored
across environments; compare two commits in one run of this script.

Usage:
    python3 scripts/standalone_changes.py OLD NEW [--script NAME] [--repository DIR]
        [--json]

Exit status: 0 for ``identical`` and ``docs-only``, 1 for any other verdict, 2 if a
commit or the script cannot be read.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

COSO_REPOSITORY = Path(os.environ.get("COSO_REPOSITORY", "/workdir/Coso"))
DEFAULT_SCRIPT = "runscript_4_standalone.py"
DATA_PATHS = ("data/", "point_cloud_clusters/", "fault_extensions.json")
"""Files of the Coso repository that the standalone reads; a change is reported."""

VERDICTS = ("identical", "docs-only", "constants", "data", "code")
MASKED = "<masked>"


class CommitError(Exception):
    """A commit, or the script at a commit, cannot be read."""


@dataclass
class FileChange:
    """How one Python file of the closure differs between the two versions."""

    name: str
    verdict: str
    constants_changed: list[tuple[str, str, str]] = field(default_factory=list)
    constants_added: dict[str, str] = field(default_factory=dict)
    constants_removed: dict[str, str] = field(default_factory=dict)
    definitions_changed: list[str] = field(default_factory=list)
    definitions_added: list[str] = field(default_factory=list)
    definitions_removed: list[str] = field(default_factory=list)
    imports_added: list[str] = field(default_factory=list)
    imports_removed: list[str] = field(default_factory=list)
    bases_changed: list[str] = field(default_factory=list)
    imported: str = ""


@dataclass
class Report:
    """The change between two commits for one standalone script."""

    script: str
    old: str
    new: str
    verdict: str
    files: list[FileChange]
    data_changed: list[str]


# ----------------------------------------------------------------------------------
# Reading the repository
# ----------------------------------------------------------------------------------
def _git(repository: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repository), *args], capture_output=True, check=False
    )


def read_blob(repository: Path, commit: str, name: str) -> bytes | None:
    """The file ``name`` at ``commit``; None if the commit does not contain it."""
    result = _git(repository, "show", f"{commit}:{name}")
    return result.stdout if result.returncode == 0 else None


def root_modules(repository: Path, commit: str) -> set[str]:
    """Names (without ``.py``) of the Python files in the root of the commit."""
    result = _git(repository, "ls-tree", "--name-only", commit)
    if result.returncode != 0:
        raise CommitError(f"{commit} is not a commit of {repository}.")
    names = result.stdout.decode().split()
    return {name[:-3] for name in names if name.endswith(".py")}


def changed_data_files(repository: Path, old: str, new: str) -> list[str]:
    """The data files (``DATA_PATHS``) that differ between the commits."""
    result = _git(repository, "diff", "--name-only", old, new, "--", *DATA_PATHS)
    if result.returncode != 0:
        raise CommitError(result.stderr.decode().strip())
    return sorted(result.stdout.decode().split("\n")[:-1])


# ----------------------------------------------------------------------------------
# One file as a syntax tree
# ----------------------------------------------------------------------------------
def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = node.body
        first = body[0] if body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]


def _is_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant)


def _constant_target(node: ast.stmt) -> tuple[str, ast.expr] | None:
    """``(NAME, value)`` of a module-level ``NAME = value`` with an upper-case name."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target, value = node.targets[0], node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        target, value = node.target, node.value
    else:
        return None
    if isinstance(target, ast.Name) and target.id.isupper():
        return target.id, value
    return None


def _digest(*parts: object) -> str:
    text = "\n".join(ast.dump(p) if isinstance(p, ast.AST) else str(p) for p in parts)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Parsed:
    """The parts of a Python file that the classification compares."""

    full: str
    masked: str
    constants: dict[str, str]
    definitions: dict[str, str]
    imports: set[str]
    local_modules: set[str]
    bases: dict[str, list[str]]


def parse_source(source: bytes, modules: set[str]) -> Parsed:
    """Hashes and the named parts of a file; ``modules`` are the repository's own."""
    tree = ast.parse(source)
    _strip_docstrings(tree)
    constants: dict[str, str] = {}
    definitions: dict[str, str] = {}
    imports: set[str] = set()
    local: set[str] = set()
    bases: dict[str, list[str]] = {}
    masked_body: list[ast.stmt] = []
    module_code: list[ast.stmt] = []

    for node in tree.body:
        found = _constant_target(node)
        if found is not None:
            name, value = found
            constants[name] = ast.unparse(value)
            if _is_literal(value):
                masked_body.append(ast.Expr(ast.Constant(f"{MASKED}:{name}")))
                continue
            masked_body.append(node)
            continue
        masked_body.append(node)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for module, names in _imported(node):
                imports.update(f"{module}.{name}" if name else module for name in names)
                if module.split(".")[0] in modules:
                    local.add(module.split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions[f"def {node.name}"] = _digest(node)
        elif isinstance(node, ast.ClassDef):
            _add_class(node, definitions, bases)
        else:
            module_code.append(node)

    if module_code:
        definitions["module-level code"] = _digest(*module_code)
    full = _digest(tree)
    masked = _digest(ast.Module(body=masked_body, type_ignores=[]))
    return Parsed(full, masked, constants, definitions, imports, local, bases)


def _imported(node: ast.Import | ast.ImportFrom) -> list[tuple[str, list[str | None]]]:
    if isinstance(node, ast.Import):
        return [(alias.name, [None]) for alias in node.names]
    module = ("." * node.level) + (node.module or "")
    return [(module, [alias.name for alias in node.names])]


def _add_class(
    node: ast.ClassDef, definitions: dict[str, str], bases: dict[str, list[str]]
) -> None:
    """The class's own statements and bases, and each method, as separate entries."""
    methods = [
        n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    rest = [n for n in node.body if n not in methods]
    header = _digest(
        *node.bases, *node.keywords, *node.decorator_list, *rest, ast.Pass()
    )
    definitions[f"class {node.name}"] = header
    bases[node.name] = [ast.unparse(base) for base in node.bases]
    for method in methods:
        definitions[f"def {node.name}.{method.name}"] = _digest(method)


# ----------------------------------------------------------------------------------
# Comparing two versions
# ----------------------------------------------------------------------------------
def _closure(
    repository: Path, commit: str, script: str
) -> dict[str, tuple[bytes, Parsed]]:
    """The script and the repository modules it imports, transitively, at ``commit``."""
    modules = root_modules(repository, commit)
    found: dict[str, tuple[bytes, Parsed]] = {}
    pending = [script]
    while pending:
        name = pending.pop()
        if name in found:
            continue
        source = read_blob(repository, commit, name)
        if source is None:
            if name == script:
                raise CommitError(f"{commit} does not contain {script}.")
            continue
        parsed = parse_source(source, modules)
        found[name] = (source, parsed)
        pending.extend(f"{module}.py" for module in sorted(parsed.local_modules))
    return found


def _load(repository: Path, commit: str, name: str) -> tuple[bytes, Parsed] | None:
    """A file of the repository at ``commit``, whether or not the script imports it."""
    source = read_blob(repository, commit, name)
    if source is None:
        return None
    return source, parse_source(source, root_modules(repository, commit))


def _compare_file(name: str, old: tuple[bytes, Parsed] | None, new) -> FileChange:
    if old is None or new is None:
        side = new if old is None else old
        parsed = side[1]
        change = FileChange(name, "code")
        added = old is None
        listing = list(parsed.definitions)
        (change.definitions_added if added else change.definitions_removed).extend(
            listing
        )
        return change
    (old_bytes, before), (new_bytes, after) = old, new
    if old_bytes == new_bytes:
        verdict = "identical"
    elif before.full == after.full:
        verdict = "docs-only"
    elif before.masked == after.masked:
        verdict = "constants"
    else:
        verdict = "code"
    change = FileChange(name, verdict)
    if verdict in ("identical", "docs-only"):
        return change
    for key in sorted(before.constants.keys() & after.constants.keys()):
        if before.constants[key] != after.constants[key]:
            change.constants_changed.append(
                (key, before.constants[key], after.constants[key])
            )
    change.constants_added = {
        k: after.constants[k]
        for k in sorted(after.constants.keys() - before.constants.keys())
    }
    change.constants_removed = {
        k: before.constants[k]
        for k in sorted(before.constants.keys() - after.constants.keys())
    }
    change.definitions_changed = sorted(
        k
        for k in before.definitions.keys() & after.definitions.keys()
        if before.definitions[k] != after.definitions[k]
    )
    change.definitions_added = sorted(
        after.definitions.keys() - before.definitions.keys()
    )
    change.definitions_removed = sorted(
        before.definitions.keys() - after.definitions.keys()
    )
    change.bases_changed = _bases_changed(before.bases, after.bases)
    change.imports_added = sorted(after.imports - before.imports)
    change.imports_removed = sorted(before.imports - after.imports)
    return change


def _bases_changed(
    before: dict[str, list[str]], after: dict[str, list[str]]
) -> list[str]:
    """Classes whose bases differ; the order matters, since it sets the MRO."""
    lines = []
    for name in sorted(before.keys() & after.keys()):
        old, new = before[name], after[name]
        if old == new:
            continue
        added = [b for b in new if b not in old]
        removed = [b for b in old if b not in new]
        parts = [f"+{b}" for b in added] + [f"-{b}" for b in removed]
        lines.append(f"class {name}: " + (", ".join(parts) or "bases reordered"))
    return lines


def compare(
    old: str, new: str, script: str = DEFAULT_SCRIPT, repository: Path = COSO_REPOSITORY
) -> Report:
    """Classify the change of ``script`` and its local modules, ``old`` to ``new``."""
    before = _closure(repository, old, script)
    after = _closure(repository, new, script)
    files = []
    for name in sorted(before.keys() | after.keys()):
        change = _compare_file(
            name,
            before.get(name) or _load(repository, old, name),
            after.get(name) or _load(repository, new, name),
        )
        if name in after and name not in before:
            change.imported = "newly imported"
        elif name in before and name not in after:
            change.imported = "no longer imported"
        files.append(change)
    data = changed_data_files(repository, old, new)
    rank = max(VERDICTS.index(change.verdict) for change in files)
    if data:
        rank = max(rank, VERDICTS.index("data"))
    return Report(script, old, new, VERDICTS[rank], files, data)


# ----------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------
def format_report(report: Report) -> str:
    """The report as text, for a person."""
    lines = [
        f"{report.script}: {report.old} -> {report.new}",
        f"verdict: {report.verdict}",
    ]
    for change in report.files:
        note = f" ({change.imported})" if change.imported else ""
        lines.append(f"  {change.name}: {change.verdict}{note}")
        for key, was, now in change.constants_changed:
            lines.append(f"    constant {key}: {was} -> {now}")
        for key, value in change.constants_added.items():
            lines.append(f"    constant {key} added: {value}")
        for key, value in change.constants_removed.items():
            lines.append(f"    constant {key} removed (was {value})")
        for label, names in (
            ("changed", change.definitions_changed),
            ("added", change.definitions_added),
            ("removed", change.definitions_removed),
        ):
            for key in names:
                lines.append(f"    {key} {label}")
        for line in change.bases_changed:
            lines.append(f"    bases of {line}")
        for name in change.imports_added:
            lines.append(f"    import added: {name}")
        for name in change.imports_removed:
            lines.append(f"    import removed: {name}")
    lines.append("data files changed: " + (", ".join(report.data_changed) or "none"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("old", help="the earlier commit")
    parser.add_argument("new", help="the later commit")
    parser.add_argument("--script", default=DEFAULT_SCRIPT)
    parser.add_argument("--repository", type=Path, default=COSO_REPOSITORY)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    arguments = parser.parse_args(argv)
    try:
        report = compare(
            arguments.old, arguments.new, arguments.script, arguments.repository
        )
    except CommitError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(asdict(report), indent=2)
        if arguments.json
        else format_report(report)
    )
    return 0 if report.verdict in ("identical", "docs-only") else 1


if __name__ == "__main__":
    sys.exit(main())
