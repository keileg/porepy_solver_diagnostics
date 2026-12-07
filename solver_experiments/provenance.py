"""What a run's numbers depend on: the code it ran, the environment, and where it began.

A run is only comparable with another one when the commits of the four repositories it
used, their content (tree ids), the numerical environment and the state it was resumed
from are known. A run from a modified tree is marked dirty and carries the diff, so that
it can be reproduced, and so that nobody cites it as evidence.

The functions only read: they run ``git`` and inspect the interpreter, and import
nothing from PorePy or ``pp_solvers`` (their location is found without importing them).

"""

from __future__ import annotations

import difflib
import hashlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import tempfile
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
        ``diff`` (tracked changes and untracked files, as new files, against ``HEAD``,
        cut at ``MAX_DIFF_CHARACTERS``) and
        ``diff_truncated``; or None if ``repository`` is not a git working tree.

    """
    commit = _git(repository, "rev-parse", "HEAD")
    if commit is None:
        return None
    status = _git(repository, "status", "--porcelain") or ""
    diff = _diff_with_untracked(repository)
    diff = diff + "\n" if diff else diff
    return {
        "commit": commit,
        "tree": _git(repository, "rev-parse", "HEAD^{tree}"),
        "dirty": bool(status.strip()),
        "diff": diff[:MAX_DIFF_CHARACTERS],
        "diff_truncated": len(diff) > MAX_DIFF_CHARACTERS,
    }


def committed_state(
    repository: Path,
    commit: str,
    files_as_run: dict[str, Path] | None = None,
    declared_edits: dict[str, bytes] | None = None,
) -> dict[str, Any] | None:
    """The state of a repository that a run used as a snapshot of one commit.

    Such a run never sees the working tree. It is clean, unless a file of the snapshot
    was replaced or edited before the run, which ``files_as_run`` reveals.

    Parameters:
        repository: A git repository containing ``commit``.
        commit: The commit that was used, in any form git accepts.
        files_as_run: Repository-relative name to the file as the run used it. A file
            whose sha256 differs from the commit's blob (or that the commit does not
            contain) makes the state dirty and puts its difference in ``diff``.
        declared_edits: Repository-relative name to the content the file should have
            when the run's declared settings are applied to the commit's blob (a
            cell size written into a runscript). A file equal to it is not dirty.

    Returns:
        ``commit`` (full), ``tree``, ``dirty``, ``diff``, ``diff_truncated`` and
        ``files`` (name to ``sha256`` as run and ``pinned_sha256``, None if not in the
        commit); or None if the commit is not in the repository.

    """
    full = _git(repository, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if full is None:
        return None
    files, diffs = {}, []
    for name, path in (files_as_run or {}).items():
        as_run = path.read_bytes()
        pinned = _blob(repository, full, name)
        files[name] = {
            "sha256": hashlib.sha256(as_run).hexdigest(),
            "pinned_sha256": None
            if pinned is None
            else hashlib.sha256(pinned).hexdigest(),
        }
        expected = (declared_edits or {}).get(name, pinned)
        if as_run != expected:
            diffs.append(_text_diff(name, pinned, as_run))
    diff = "".join(diffs)
    return {
        "commit": full,
        "tree": _git(repository, "rev-parse", f"{full}^{{tree}}"),
        "dirty": bool(diff),
        "diff": diff[:MAX_DIFF_CHARACTERS],
        "diff_truncated": len(diff) > MAX_DIFF_CHARACTERS,
        "files": files,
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
    resumed_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything that identifies the code, the environment and the start of a run.

    Parameters:
        harness: A directory inside the harness working tree.
        case: The case repository's state, from :func:`repository_state` or
            :func:`committed_state`; None if the case has no repository of its own.
        resumed_from: Where the run was resumed from, if anywhere: ``state`` (the saved
            state), ``run_dir`` (the run directory it was in) and ``time`` (the
            simulation time it holds); see :func:`resumed_from_state`.

    Returns:
        ``porepy``, ``pp_solvers``, ``harness`` and ``case``, each as given by
        :func:`repository_state`; ``environment``; ``resumed_from``; ``boot_id``;
        and ``dirty``, true if any of the four repositories is modified. ``boot_id`` is
        read when the record is made, which for a run's metrics is its end; a reset
        kills the process, so it is the boot the run lived in.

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


def resumed_from_state(state: Path | None, time: float | None = None) -> dict | None:
    """The ``resumed_from`` entry for a run started from the saved state ``state``."""
    if state is None:
        return None
    return {"state": str(state), "run_dir": str(state.parent), "time": time}


def _checkout_of(package: str) -> dict[str, Any] | None:
    """The state of the source checkout that supplies ``package``, found unimported.

    This is whatever comes first on the import path, so a path that mixes checkouts
    shows up as the wrong tree id.

    """
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        return None
    return repository_state(Path(spec.origin).resolve().parent)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _diff_with_untracked(repository: Path) -> str:
    """``git diff HEAD`` with untracked files shown as new files.

    The files are added intent-to-add to a copy of the index, so that the repository's
    own index is left alone.

    """
    index = _git(
        repository, "rev-parse", "--path-format=absolute", "--git-path", "index"
    )
    untracked = _git(repository, "ls-files", "--others", "--exclude-standard", "-z")
    if index is None or not untracked:
        return _git(repository, "diff", "HEAD") or ""
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "index"
        if Path(index).exists():
            shutil.copy(index, copy)
        environment = {**os.environ, "GIT_INDEX_FILE": str(copy)}
        names = [name for name in untracked.split("\0") if name]
        subprocess.run(
            ["git", "-C", str(repository), "add", "-N", "--", *names],
            env=environment,
            capture_output=True,
        )
        return subprocess.run(
            ["git", "-C", str(repository), "diff", "HEAD"],
            env=environment,
            capture_output=True,
            text=True,
        ).stdout.strip()


def _blob(repository: Path, commit: str, name: str) -> bytes | None:
    """The content of ``name`` at ``commit``, or None if the commit lacks it."""
    result = subprocess.run(
        ["git", "-C", str(repository), "show", f"{commit}:{name}"], capture_output=True
    )
    return result.stdout if result.returncode == 0 else None


def _text_diff(name: str, pinned: bytes | None, as_run: bytes) -> str:
    return "".join(
        difflib.unified_diff(
            [] if pinned is None else pinned.decode(errors="replace").splitlines(True),
            as_run.decode(errors="replace").splitlines(True),
            f"a/{name}",
            f"b/{name}",
        )
    )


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
