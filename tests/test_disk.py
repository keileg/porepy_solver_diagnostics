"""Tests of the disk budget.

A failure here means a resume refused for disk, a launch past the budget, or a usage
report another launcher cannot add up.

"""

from __future__ import annotations

from pathlib import Path

import pytest

from solver_experiments import disk

GB = 1024**3


def test_roots_are_summed_and_written_as_a_usage_report(host, tmp_path: Path):
    root = tmp_path / "results"
    (root / "sub").mkdir(parents=True)
    (root / "a.bin").write_bytes(b"x" * 100)
    (root / "sub" / "b.bin").write_bytes(b"x" * 50)

    total = disk.write_usage(host, "thm", "wells", [root, tmp_path / "missing"])

    assert total == 150
    assert disk.project_bytes(host, "thm") == 150
    assert disk.project_bytes(host, "other") == 0


def test_project_total_adds_the_containers_and_ignores_a_bad_file(host, tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    (root / "f").write_bytes(b"x" * 10)
    disk.write_usage(host, "thm", "wells", [root])
    disk.write_usage(host, "thm", "solvers", [root])
    (host.directory / "usage" / "thm.broken.json").write_text("not json")

    assert disk.project_bytes(host, "thm") == 20


def test_the_shared_reference_data_counts_once_in_the_project_total(host, tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    (root / "f").write_bytes(b"x" * 10)
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "g").write_bytes(b"x" * 7)
    disk.write_usage(host, "thm", "wells", [root])
    disk.write_usage(host, "thm", "solvers", [root])

    assert disk.project_bytes(host, "thm", reference) == 27
    assert disk.project_bytes(host, "thm", tmp_path / "none") == 20


@pytest.mark.parametrize(
    "used_gb, expected_gb, resume, warns, refuses",
    [
        (50, None, False, False, False),
        (80, None, False, True, False),
        (100, None, False, True, True),
        (70, 31, False, False, True),
        (70, 30, False, False, False),
        (100, None, True, True, False),
        (90, 50, True, True, False),
    ],
)
def test_disk_verdict(used_gb, expected_gb, resume, warns, refuses):
    verdict = disk.judge(
        int(used_gb * GB),
        100,
        None if expected_gb is None else int(expected_gb * GB),
        resume,
    )

    assert bool(verdict.warning) == warns
    assert bool(verdict.refuse) == refuses
