"""Fixtures shared by the tests of the leases, the registry and the launcher."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from solver_experiments.leases import Host

START = datetime.now(timezone.utc).replace(microsecond=0)
"""Real time, since a lease file's modification time is the file system's."""


class Clock:
    def __init__(self) -> None:
        self.moment = START

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **delta) -> None:
        self.moment += timedelta(**delta)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def host(tmp_path: Path, clock: Clock) -> Host:
    """A host with 24 GB for agents, project ``thm`` limited to 12, 60 GB available."""
    directory = tmp_path / "host"
    directory.mkdir()
    (directory / "limits.json").write_text(
        json.dumps(
            {
                "protocol": 1,
                "agents_memory_gb": 24,
                "projects": {
                    "thm": {"memory_gb": 12, "disk_gb": 100},
                    "other": {"memory_gb": 20, "disk_gb": 10},
                },
            }
        )
    )
    (tmp_path / "meminfo").write_text(f"MemAvailable: {60 * 1024**2} kB\n")
    (tmp_path / "boot_id").write_text("boot-1\n")
    return Host(directory, tmp_path / "meminfo", tmp_path / "boot_id", clock)
