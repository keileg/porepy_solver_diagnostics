"""What a run's numbers depend on: the code it ran, the environment, and where it began.

A run is only comparable with another one when the commits of the four repositories it
used, their content (tree ids), the numerical environment and the state it was resumed
from are known. A run from a modified tree is marked dirty and carries the diff, so that
it can be reproduced, and so that nobody cites it as evidence.

The functions only read: they run ``git`` and inspect the interpreter, and import
nothing from PorePy or ``pp_solvers`` (their location is found without importing them).

"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

MAX_DIFF_CHARACTERS = 200_000
"""A larger diff is cut here and marked as truncated."""

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "MKL_DYNAMIC",
)

FINGERPRINTED_PACKAGES = ("numpy", "scipy", "petsc4py", "pypardiso", "mkl", "gmsh")


def repository_state(repository: Path) -> dict[str, Any] | None:
    """The state of a git working tree: commit, tree id, and whether it is modified.

    Parameters:
        repository: Any directory inside the working tree.

    Returns:
        ``commit`` (full), ``tree`` (the id of the committed tree, equal for commits
        with the same content), ``dirty`` (tracked changes or untracked files),
        ``diff`` (tracked changes against ``HEAD``, cut at ``MAX_DIFF_CHARACTERS``) and
        ``diff_truncated``; or None if ``repository`` is not a git working tree.

    """
    commit = _git(repository, "rev-parse", "HEAD")
    if commit is None:
        return None
    status = _git(repository, "status", "--porcelain") or ""
    diff = _git(repository, "diff", "HEAD") or ""
    diff = diff + "\n" if diff else diff
    return {
        "commit": commit,
        "tree": _git(repository, "rev-parse", "HEAD^{tree}"),
        "dirty": bool(status.strip()),
        "diff": diff[:MAX_DIFF_CHARACTERS],
        "diff_truncated": len(diff) > MAX_DIFF_CHARACTERS,
    }


def committed_state(repository: Path, commit: str) -> dict[str, Any] | None:
    """The state of a repository that a run used as a snapshot of one commit.

    Such a run never sees the working tree, so it is clean by construction.

    Parameters:
        repository: A git repository containing ``commit``.
        commit: The commit that was used, in any form git accepts.

    Returns:
        ``commit`` (full), ``tree``, ``dirty`` (always False), or None if the commit is
        not in the repository.

    """
    full = _git(repository, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if full is None:
        return None
    return {
        "commit": full,
        "tree": _git(repository, "rev-parse", f"{full}^{{tree}}"),
        "dirty": False,
        "diff": "",
        "diff_truncated": False,
    }


def environment_fingerprint() -> dict[str, Any]:
    """The interpreter, the numerical packages, PETSc's build and the thread settings.

    Two runs reproduce each other bit for bit only within one fingerprint.

    """
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in FINGERPRINTED_PACKAGES},
        "petscvariables_sha256": petscvariables_sha256(),
        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }


def petscvariables_sha256() -> str | None:
    """The full sha256 of the ``petscvariables`` file of the PETSc that petsc4py uses.

    The file records the compilers, flags and libraries PETSc was built with.

    """
    spec = importlib.util.find_spec("petsc4py")
    if spec is None or spec.origin is None:
        return None
    path = Path(spec.origin).resolve().parents[1] / "petsc" / "conf" / "petscvariables"
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boot_id() -> str | None:
    """The kernel's boot id; runs with different ids ran in different lives."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def collect_provenance(
    *,
    harness: Path,
    case: dict[str, Any] | None,
    resumed_from: str | None = None,
) -> dict[str, Any]:
    """Everything that identifies the code, the environment and the start of a run.

    Parameters:
        harness: A directory inside the harness working tree.
        case: The case repository's state, from :func:`repository_state` or
            :func:`committed_state`; None if the case has no repository of its own.
        resumed_from: The saved state or run the run was resumed from, if any.

    Returns:
        ``porepy``, ``pp_solvers``, ``harness`` and ``case``, each as given by
        :func:`repository_state`; ``environment``; ``resumed_from``; ``boot_id``;
        and ``dirty``, true if any of the four repositories is modified.

    """
    repositories = {
        "porepy": _checkout_of("porepy"),
        "pp_solvers": _checkout_of("pp_solvers"),
        "harness": repository_state(harness),
        "case": case,
    }
    return {
        **repositories,
        "dirty": any(s is not None and s["dirty"] for s in repositories.values()),
        "environment": environment_fingerprint(),
        "resumed_from": resumed_from,
        "boot_id": boot_id(),
    }


def _checkout_of(package: str) -> dict[str, Any] | None:
    """The state of the source checkout that supplies ``package``, found unimported."""
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        return None
    return repository_state(Path(spec.origin).resolve().parent)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(repository: Path, *arguments: str) -> str | None:
    """Standard output of a git command in ``repository``, or None if it fails."""
    try:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None
