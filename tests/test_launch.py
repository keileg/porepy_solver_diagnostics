"""Tests of the launcher: registry lines, disk refusal and resets, with real processes.

A failure here means a run missing from the registry or recorded wrongly, a launch the
disk budget should have stopped, or a refusal that started the run.

"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from solver_experiments import launch, leases, registry
from solver_experiments.leases import Host, Refused, UsageError

GB = 1024**3


@pytest.fixture
def exchange(tmp_path: Path) -> Path:
    return tmp_path / "exchange"


def go(host, exchange, run, code="pass", **options) -> int:
    return launch.launch(
        host,
        exchange,
        "thm",
        "wells",
        run,
        [sys.executable, "-c", code],
        **{"expected_peak_gb": 1.0, "case": "rs1", "grid_multiplier": 1.0, **options},
    )


def lines(exchange: Path) -> list[dict]:
    return registry.read_events(registry.registry_file(exchange, "wells"))


def test_a_run_is_registered_at_start_and_at_end(host: Host, exchange, tmp_path):
    data = tmp_path / "out"
    data.mkdir()
    (data / "x.bin").write_bytes(b"x" * 1000)
    (data / "run.json").write_text(json.dumps({"provenance": {"resumed_from": "r0"}}))

    code = go(host, exchange, "r1", data_path=data)

    started, ended = lines(exchange)
    assert code == 0
    assert started["status"] == "running"
    assert started["expected_peak_gb"] == 1.0
    assert started["boot_id"] == "boot-1"
    assert ended["status"] == "done"
    assert ended["exit_code"] == 0
    assert ended["disk_bytes"] > 1000
    assert ended["resumed_from"] == "r0"
    assert ended["measured_peak_gb"] > 0
    assert ended["wall_seconds"] >= 0


def test_the_registry_keeps_the_childs_real_code_for_a_reserved_one(host, exchange):
    code = go(host, exchange, "r1", "raise SystemExit(75)")

    assert code == 1
    assert lines(exchange)[-1]["exit_code"] == 75
    assert lines(exchange)[-1]["status"] == "failed"


def test_a_refused_launch_leaves_no_registry_line(host, exchange):
    with pytest.raises(Refused):
        go(host, exchange, "r1", expected_peak_gb=50.0)

    assert lines(exchange) == []


def test_the_peak_of_a_measured_case_is_used_when_none_is_given(host, exchange):
    go(host, exchange, "r1")

    go(host, exchange, "r2", expected_peak_gb=None)

    assert (
        lines(exchange)[2]["expected_peak_gb"] == lines(exchange)[1]["measured_peak_gb"]
    )


def test_a_first_launch_of_a_case_without_a_peak_is_a_usage_error(host, exchange):
    with pytest.raises(UsageError, match="expected-peak-gb"):
        go(host, exchange, "r1", expected_peak_gb=None)


def test_a_full_disk_refuses_a_new_run_but_lets_a_resume_through(
    host, exchange, tmp_path
):
    root = tmp_path / "results"
    root.mkdir()
    go(host, exchange, "r1", "raise SystemExit(3)", roots=[root])
    go(host, exchange, "r3", roots=[root])
    (host.directory / "usage" / "thm.other.json").write_text(
        json.dumps({"total_bytes": 100 * GB})
    )

    with pytest.raises(Refused, match="results use"):
        go(host, exchange, "r2", roots=[root])
    with pytest.raises(Refused, match="results use"):
        go(host, exchange, "r3", roots=[root])
    code = go(host, exchange, "r1", roots=[root])

    assert code == 0
    assert [e["run"] for e in lines(exchange)].count("r2") == 0


def test_the_expected_output_of_the_case_can_refuse_a_run(host, exchange, tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    go(host, exchange, "r1", roots=[root])
    registry.append_event(
        exchange,
        "wells",
        {
            "run": "big",
            "status": "done",
            "case": "rs1",
            "grid_multiplier": 1.0,
            "disk_bytes": 60 * GB,
        },
    )
    (host.directory / "usage" / "thm.other.json").write_text(
        json.dumps({"total_bytes": 50 * GB})
    )

    with pytest.raises(Refused, match="expected output"):
        go(host, exchange, "r2", roots=[root])


def test_a_launch_after_a_reset_marks_the_unfinished_run_interrupted(host, exchange):
    registry.append_event(
        exchange, "wells", {"run": "lost", "status": "running", "boot_id": "old-boot"}
    )

    go(host, exchange, "r1")

    latest = registry.latest_by_run(lines(exchange))
    assert latest["lost"]["status"] == "interrupted"


def test_a_lease_held_by_this_container_keeps_its_run_running(host, exchange):
    registry.append_event(
        exchange, "wells", {"run": "alive", "status": "running", "boot_id": "old-boot"}
    )
    held = leases.acquire(host, "thm", "wells", "alive", 1.0)
    held.content["boot_id"] = host.boot_id()
    held.heartbeat()
    # a lease from this boot, though the registry line names another
    go(host, exchange, "r1")

    assert registry.latest_by_run(lines(exchange))["alive"]["status"] == "running"


def test_a_run_without_a_case_does_not_borrow_expectations(host, exchange):
    go(host, exchange, "r1", case=None, grid_multiplier=None)

    with pytest.raises(UsageError, match="expected-peak-gb"):
        go(host, exchange, "r2", case=None, grid_multiplier=None, expected_peak_gb=None)


def test_the_measured_peak_is_in_gib(host, exchange, monkeypatch):
    import resource

    class Usage:
        ru_maxrss = 1024**2

    monkeypatch.setattr(resource, "getrusage", lambda _who: Usage)

    go(host, exchange, "r1")

    assert lines(exchange)[-1]["measured_peak_gb"] == 1.0


def test_a_relative_data_path_is_registered_as_an_absolute_one(
    host, exchange, tmp_path, monkeypatch
):
    """The registry is read from other directories: a relative path would be lost."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()

    code = launch.main(
        [
            "--project", "thm", "--container", "wells", "--run", "r1",
            "--expected-peak-gb", "1", "--data-path", "out",
            "--host-directory", str(host.directory),
            "--exchange-directory", str(exchange),
            "--", sys.executable, "-c", "pass",
        ]
    )  # fmt: skip

    assert code == 0
    assert lines(exchange)[0]["data_path"] == str(tmp_path / "out")
