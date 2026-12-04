"""Tests for the check of a container's GitHub access.

A failure here means the check would pass a container that can push to an upstream
repository, or a container whose git sends a login forwarded from the host.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_github_access.py"
spec = importlib.util.spec_from_file_location("check_github_access", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def git(clone: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(clone), *arguments], check=True)


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


@pytest.mark.parametrize(
    "token, expected",
    [("github_pat_abc", True), ("gho_abc", False), ("ghp_abc", False), ("", False)],
)
def test_only_fine_grained_tokens_are_accepted(token: str, expected: bool):
    assert check.token_is_fine_grained(token) is expected


def test_upstream_remote_pushing_to_its_fetch_url_is_reported(clone: Path):
    git(clone, "remote", "add", "origin", "https://github.com/pmgbergen/porepy.git")
    assert check.pushable_upstream_remotes(clone) == ["origin"]


def test_upstream_remote_with_disabled_push_url_is_not_reported(clone: Path):
    git(clone, "remote", "add", "origin", "https://github.com/pmgbergen/porepy.git")
    git(clone, "remote", "set-url", "--push", "origin", "DISABLED")
    assert check.pushable_upstream_remotes(clone) == []


def test_fork_remote_is_not_reported(clone: Path):
    git(clone, "remote", "add", "keileg", "https://github.com/keileg/porepy.git")
    assert check.pushable_upstream_remotes(clone) == []


def test_upstream_repositories_are_listed_from_fetch_urls(clone: Path):
    git(clone, "remote", "add", "origin", "https://www.github.com/IvarStefansson/Coso")
    git(clone, "remote", "add", "keileg", "https://github.com/keileg/Coso.git")
    assert check.upstream_repositories(clone) == {"IvarStefansson/Coso"}
