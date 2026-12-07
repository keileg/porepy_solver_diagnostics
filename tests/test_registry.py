"""Tests of the registry of runs.

A failure here means a run that is lost from the registry, or a peak or output size
taken from the wrong case.

"""

from __future__ import annotations

from pathlib import Path

from solver_experiments import registry


def event(run: str, status: str = "done", **fields) -> dict:
    return {"run": run, "status": status, **fields}


def test_events_are_appended_and_read_back_skipping_a_torn_line(tmp_path: Path):
    registry.append_event(tmp_path, "wells", event("a", "running"))
    path = registry.registry_file(tmp_path, "wells")
    path.write_text(path.read_text() + '{"run": "b", "sta')
    registry.append_event(tmp_path, "wells", event("a"))

    events = registry.read_events(path)

    assert [e["status"] for e in events] == ["running", "done"]


def test_the_latest_line_of_a_run_is_its_state(tmp_path: Path):
    events = [event("a", "running"), event("b", "running"), event("a", "failed")]

    assert registry.latest_by_run(events)["a"]["status"] == "failed"
    assert not registry.is_resumable(events, "b")
    assert registry.is_resumable(events, "a")
    assert not registry.is_resumable(events + [event("a", "done")], "a")
    assert registry.is_resumable([event("c", "interrupted")], "c")
    assert not registry.is_resumable(events, "never-launched")


def test_expectations_come_from_the_same_case_and_grid_only():
    events = [
        event("a", case="rs1", grid_multiplier=1.0, measured_peak_gb=3.0, disk_bytes=5),
        event("b", case="rs1", grid_multiplier=1.0, measured_peak_gb=4.0, disk_bytes=9),
        event(
            "c", case="rs1", grid_multiplier=2.0, measured_peak_gb=9.0, disk_bytes=99
        ),
        event("d", "running", case="rs1", grid_multiplier=1.0),
    ]

    assert registry.measured_peak_gb(events, "rs1", 1.0) == 4.0
    assert registry.expected_disk_bytes(events, "rs1", 1.0) == 9
    assert registry.measured_peak_gb(events, "coso", 1.0) is None


def test_unlabelled_runs_have_no_expectations():
    events = [event("a", measured_peak_gb=3.0, disk_bytes=5)]

    assert registry.measured_peak_gb(events, None, None) is None
    assert registry.expected_disk_bytes(events, None, None) is None


def test_a_run_left_running_by_another_boot_is_marked_interrupted(tmp_path: Path):
    registry.append_event(tmp_path, "wells", event("old", "running", boot_id="b1"))
    registry.append_event(tmp_path, "wells", event("live", "running", boot_id="b1"))
    registry.append_event(tmp_path, "wells", event("now", "running", boot_id="b2"))
    registry.append_event(tmp_path, "wells", event("fin", "running", boot_id="b1"))
    registry.append_event(tmp_path, "wells", event("fin", "done", boot_id="b1"))

    marked = registry.mark_interrupted(tmp_path, "wells", "b2", {"live"}, "T")

    assert marked == ["old"]
    latest = registry.latest_by_run(registry.read_all_events(tmp_path))
    assert latest["old"]["status"] == "interrupted"
    assert latest["old"]["ended_at"] == "T"
    assert latest["live"]["status"] == "running"
    assert latest["fin"]["status"] == "done"
