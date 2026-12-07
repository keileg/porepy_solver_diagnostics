"""Tests of the provenance record.

A failure here means a run's record names the wrong code, or hides that the code was
modified, so a result could be cited from a state nobody can reproduce.

"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from solver_experiments import provenance
from solver_experiments.provenance import (
    collect_provenance,
    committed_state,
    environment_fingerprint,
    repository_state,
    resumed_from_state,
)

REPOSITORY_FIELDS = {"commit", "tree", "dirty", "diff", "diff_truncated"}


def git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            *arguments,
        ],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A clean repository with one commit."""
    git(tmp_path, "init", "-q")
    (tmp_path / "file.txt").write_text("one\n")
    git(tmp_path, "add", "file.txt")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def test_clean_repository(repository: Path):
    state = repository_state(repository)

    assert set(state) == REPOSITORY_FIELDS
    assert len(state["commit"]) == 40
    assert not state["dirty"]
    assert state["diff"] == ""


def test_modified_file_is_dirty_and_the_diff_applies(repository: Path):
    (repository / "file.txt").write_text("two\n")

    state = repository_state(repository)

    assert state["dirty"]
    assert "+two" in state["diff"]
    git(repository, "checkout", "--", "file.txt")
    (repository / "patch.diff").write_text(state["diff"])
    git(repository, "apply", "patch.diff")
    assert (repository / "file.txt").read_text() == "two\n"


def test_untracked_file_is_dirty_and_in_the_diff(repository: Path):
    (repository / "new.txt").write_text("x\n")
    index_before = (repository / ".git" / "index").read_bytes()

    state = repository_state(repository)

    assert state["dirty"]
    assert "+++ b/new.txt" in state["diff"]
    assert (repository / ".git" / "index").read_bytes() == index_before
    (repository / "new.txt").unlink()
    (repository / "patch.diff").write_text(state["diff"])
    git(repository, "apply", "patch.diff")
    assert (repository / "new.txt").read_text() == "x\n"


def test_long_diff_is_cut_and_marked(repository: Path, monkeypatch):
    monkeypatch.setattr(provenance, "MAX_DIFF_CHARACTERS", 10)
    (repository / "file.txt").write_text("a long replacement line\n")

    state = repository_state(repository)

    assert len(state["diff"]) == 10
    assert state["diff_truncated"]


def test_not_a_repository(tmp_path: Path):
    assert repository_state(tmp_path) is None


def test_commits_with_equal_content_share_a_tree(repository: Path):
    first = repository_state(repository)
    git(repository, "commit", "-q", "--allow-empty", "-m", "same content")

    second = repository_state(repository)

    assert second["commit"] != first["commit"]
    assert second["tree"] == first["tree"]


def test_committed_state_ignores_the_working_tree(repository: Path):
    commit = repository_state(repository)["commit"]
    (repository / "file.txt").write_text("changed\n")

    state = committed_state(repository, commit[:7])

    assert state["commit"] == commit
    assert not state["dirty"]
    assert committed_state(repository, "0" * 40) is None


def test_a_file_run_in_place_of_the_pinned_one_makes_the_state_dirty(
    repository: Path, tmp_path: Path
):
    """The runscript a run used may not be the commit's: its hash must say so."""
    commit = repository_state(repository)["commit"]
    same = tmp_path / "same.txt"
    same.write_text("one\n")
    edited = tmp_path / "edited.txt"
    edited.write_text("one\ntwo\n")

    clean = committed_state(repository, commit, {"file.txt": same})
    dirty = committed_state(repository, commit, {"file.txt": edited})
    unknown = committed_state(repository, commit, {"missing.txt": edited})

    assert not clean["dirty"]
    assert (
        clean["files"]["file.txt"]["sha256"]
        == clean["files"]["file.txt"]["pinned_sha256"]
    )
    assert dirty["dirty"]
    assert "+two" in dirty["diff"]
    assert (
        dirty["files"]["file.txt"]["sha256"]
        != dirty["files"]["file.txt"]["pinned_sha256"]
    )
    declared = committed_state(
        repository, commit, {"file.txt": edited}, {"file.txt": b"one\ntwo\n"}
    )
    assert not declared["dirty"]
    assert unknown["dirty"]
    assert unknown["files"]["missing.txt"]["pinned_sha256"] is None


def test_resumed_from_names_the_state_and_its_run_directory():
    entry = resumed_from_state(Path("runs/a/state_1s.npz"), time=1.0)

    assert entry == {"state": "runs/a/state_1s.npz", "run_dir": "runs/a", "time": 1.0}
    assert resumed_from_state(None) is None


def test_environment_fingerprint_names_what_reproducibility_depends_on():
    fingerprint = environment_fingerprint()

    assert {"python", "packages", "petscvariables_sha256", "threads"} <= set(
        fingerprint
    )
    assert "numpy" in fingerprint["packages"]
    assert set(fingerprint["threads"]) >= {"OMP_NUM_THREADS", "MKL_DYNAMIC"}


def test_collect_writes_every_field(repository: Path):
    case = committed_state(repository, "HEAD")

    record = collect_provenance(
        harness=repository,
        case=case,
        resumed_from=resumed_from_state(Path("runs/earlier/state_1s.npz")),
    )

    assert set(record) == {
        "porepy",
        "pp_solvers",
        "harness",
        "case",
        "dirty",
        "environment",
        "resumed_from",
        "boot_id",
    }
    assert record["harness"]["commit"] == case["commit"]
    assert record["resumed_from"]["run_dir"] == "runs/earlier"
    repositories = ("porepy", "pp_solvers", "harness", "case")
    assert record["dirty"] == any(record[name]["dirty"] for name in repositories)


def test_a_dirty_harness_makes_the_record_dirty(repository: Path):
    (repository / "file.txt").write_text("two\n")

    record = collect_provenance(harness=repository, case=None)

    assert record["dirty"]
    assert record["harness"]["dirty"]
    assert record["case"] is None
