"""Tests of saving a run's state by wall-clock time, and of resuming from such a save.

A failure here most likely means that a run resumed after a reset takes other time
steps than the uninterrupted run would have, or that a save cut by wall-clock time
removes a state that a schedule point needs.

"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

DRIVER = Path(__file__).parents[1] / "cases" / "coso" / "driver.py"
SCHEDULE = np.array([0.0, 100.0, 300.0, 700.0])


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("coso_driver_resume", DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class StubStorage:
    """Stands in for ModelStateStorage: writes a file instead of the arrays."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def save_state(self, model) -> None:
        self.path.write_text(f"state at {model.time_manager.time}")


def model_at(time: float):
    return SimpleNamespace(
        time_manager=SimpleNamespace(time=time, dt=7.0, time_index=3)
    )


@pytest.fixture
def saver(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "ModelStateStorage", StubStorage)
    clock = SimpleNamespace(now=0.0)
    criterion = driver._SaveStateEvery(100.0, tmp_path, clock=lambda: clock.now)
    return criterion, clock


def saved_names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("state_*.npz"))


@pytest.mark.parametrize(
    "restart_time, expected",
    [(0.0, (0, None)), (100.0, (1, None)), (150.0, (1, 200.0)), (699.0, (2, 400.0))],
)
def test_the_interval_to_resume_is_cut_only_inside_an_interval(
    driver, restart_time, expected
):
    assert driver._interval_to_resume(SCHEDULE, restart_time) == expected


@pytest.mark.parametrize("restart_time", [-1.0, 700.5])
def test_a_time_outside_the_schedule_cannot_be_resumed(driver, restart_time):
    with pytest.raises(ValueError, match="outside the schedule"):
        driver._interval_to_resume(SCHEDULE, restart_time)


@pytest.fixture
def stand_in_time_stepping(tmp_path, monkeypatch):
    """A ``time_stepping`` module whose steppers record the schedule they got."""
    (tmp_path / "time_stepping.py").write_text(
        "from types import SimpleNamespace\n"
        "def time_steppers_coso(schedule, *args, dt_start_first=None,"
        " dt_max_divisor=2.0, **kwargs):\n"
        "    lengths = schedule[1:] - schedule[:-1]\n"
        "    intervals = [SimpleNamespace(t_start=s, dt_max=l / dt_max_divisor,\n"
        "                                 dt_start=l / dt_max_divisor)\n"
        "                 for s, l in zip(schedule[:-1], lengths)]\n"
        "    if dt_start_first is not None:\n"
        "        intervals[0].dt_start = dt_start_first\n"
        "    if intervals[0].dt_start > intervals[0].dt_max:\n"
        "        raise ValueError('initial step above the interval maximum')\n"
        "    manager = SimpleNamespace(schedule=SimpleNamespace(intervals=intervals),\n"
        "                              time_index=0,\n"
        "                              dt=min(intervals[0].dt_start,\n"
        "                                     intervals[0].dt_max))\n"
        "    return SimpleNamespace(time_manager=manager), None\n"
    )
    monkeypatch.delitem(sys.modules, "time_stepping", raising=False)
    yield tmp_path
    sys.modules.pop("time_stepping", None)
    sys.path.remove(str(tmp_path))


def test_resuming_inside_an_interval_keeps_that_interval_s_largest_step(
    driver, stand_in_time_stepping
):
    driver._resume_time_stepping_at(
        stand_in_time_stepping, {"time": 150.0, "dt": 5.0, "time_index": 9}
    )
    stepper, _ = sys.modules["time_stepping"].time_steppers_coso(SCHEDULE)
    intervals = stepper.time_manager.schedule.intervals
    assert [i.t_start for i in intervals] == [150.0, 300.0]
    assert intervals[0].dt_max == 100.0, "half of the whole interval, not of the rest"
    assert intervals[1].dt_max == 200.0
    assert stepper.time_manager.time_index == 9


def test_the_saved_step_may_exceed_half_of_the_rest_of_the_cut_interval(
    driver, stand_in_time_stepping
):
    """The step before the save was bounded by the whole interval, not by its rest."""
    driver._resume_time_stepping_at(
        stand_in_time_stepping, {"time": 150.0, "dt": 90.0, "time_index": 9}
    )
    stepper, _ = sys.modules["time_stepping"].time_steppers_coso(SCHEDULE)
    first = stepper.time_manager.schedule.intervals[0]
    assert (first.dt_start, first.dt_max) == (90.0, 100.0)
    assert stepper.time_manager.dt == 90.0, "the stepper clips it at construction"


def test_resuming_at_a_schedule_point_does_not_change_the_schedule(
    driver, stand_in_time_stepping
):
    driver._resume_time_stepping_at(
        stand_in_time_stepping, {"time": 100.0, "dt": 5.0, "time_index": 9}
    )
    stepper, _ = sys.modules["time_stepping"].time_steppers_coso(SCHEDULE)
    intervals = stepper.time_manager.schedule.intervals
    assert [i.t_start for i in intervals] == [100.0, 300.0]
    assert [i.dt_max for i in intervals] == [100.0, 200.0]


def test_a_periodic_save_waits_for_its_interval(saver, tmp_path):
    criterion, clock = saver
    clock.now = 99.0
    criterion.simulation_should_stop(model_at(10.0))
    assert saved_names(tmp_path) == []
    clock.now = 100.0
    criterion.simulation_should_stop(model_at(12.0))
    assert saved_names(tmp_path) == ["state_12s.npz"]
    saved = json.loads((tmp_path / "state_12s.json").read_text())
    assert saved == {"time": 12.0, "dt": 7.0, "time_index": 3}


def test_only_the_latest_periodic_save_is_kept(saver, tmp_path):
    criterion, clock = saver
    for now, time in [(100.0, 12.0), (200.0, 30.0), (300.0, 41.0)]:
        clock.now = now
        criterion.simulation_should_stop(model_at(time))
    assert saved_names(tmp_path) == ["state_41s.npz"]
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["state_41s.json"]


def test_a_scheduled_save_is_neither_replaced_nor_deleted(driver, saver, tmp_path):
    criterion, clock = saver
    scheduled = driver._SaveStateAt(30.0, tmp_path)
    clock.now = 100.0
    criterion.simulation_should_stop(model_at(12.0))
    scheduled.simulation_should_stop(model_at(30.0))
    clock.now = 200.0
    criterion.simulation_should_stop(model_at(30.0))  # same time: left alone
    clock.now = 300.0
    criterion.simulation_should_stop(model_at(41.0))  # deletes only its own
    assert saved_names(tmp_path) == ["state_30s.npz", "state_41s.npz"]
    assert "requested_time" in json.loads((tmp_path / "state_30s.json").read_text())


def test_a_resumed_run_names_the_state_and_run_it_came_from(driver, tmp_path):
    (tmp_path / "state_150s.json").write_text(
        json.dumps({"time": 150.0, "dt": 5.0, "time_index": 9})
    )
    assert driver._resumed_from(tmp_path / "state_150s.npz") == {
        "state": str(tmp_path / "state_150s.npz"),
        "run_dir": str(tmp_path),
        "time": 150.0,
    }


def test_a_save_cut_short_leaves_no_file_that_looks_like_a_state(
    driver, tmp_path, monkeypatch
):
    """A reset during a save must not leave a state that a resume would accept."""

    class BrokenStorage(StubStorage):
        def save_state(self, model) -> None:
            super().save_state(model)
            raise OSError("the machine was reset")

    monkeypatch.setattr(driver, "ModelStateStorage", BrokenStorage)
    with pytest.raises(OSError):
        driver._save_state(model_at(50.0), tmp_path, None)

    assert not list(tmp_path.glob("state_*"))


def test_a_finished_save_leaves_only_the_state_and_its_json(
    driver, tmp_path, monkeypatch
):
    monkeypatch.setattr(driver, "ModelStateStorage", StubStorage)
    driver._save_state(model_at(50.0), tmp_path, None)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "state_50s.json",
        "state_50s.npz",
    ]


@pytest.mark.parametrize(
    "hours, saves_by_wall_clock",
    [("default", True), (0, False), (None, False), (0.5, True)],
)
def test_the_rolling_save_is_on_by_default_and_can_be_turned_off(
    driver, tmp_path, hours, saves_by_wall_clock
):
    """A run without the rolling save loses all work since its last scheduled save."""
    options = {} if hours == "default" else {"save_state_every_hours": hours}
    criteria = driver._stop_criteria(
        driver.Variant(script="runscript_1", **options), tmp_path
    )

    assert (
        any(isinstance(c, driver._SaveStateEvery) for c in criteria)
        is saves_by_wall_clock
    )


def test_the_leftovers_of_a_cut_save_are_removed_by_the_next_save(
    driver, tmp_path, monkeypatch
):
    """Partial files of a reset would otherwise stay in the run's directory for good."""
    monkeypatch.setattr(driver, "ModelStateStorage", StubStorage)
    (tmp_path / "partial_state_20s.npz").write_text("cut short")

    driver._save_state(model_at(50.0), tmp_path, None)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "state_50s.json",
        "state_50s.npz",
    ]
