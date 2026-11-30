"""Tests of how a run is set up around the model.

A failure here means a run does not take the steps its configuration names, so it
studies another time step than the one it is labelled with.

"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from solver_experiments.case import SolverSpec
from solver_experiments.runner import take_own_opening_step

OPENING = 100.0


def restarted_at(time: float, saved_dt: float) -> SimpleNamespace:
    schedule = [SimpleNamespace(start=0.0), SimpleNamespace(start=OPENING)]
    return SimpleNamespace(
        params={"well_schedule": {"injection_well": schedule}},
        time_manager=SimpleNamespace(time=time, dt=saved_dt),
    )


@pytest.mark.parametrize(
    ("time", "opening_step", "expected"),
    [(OPENING, 50.0, 50.0), (OPENING, None, 7.0), (OPENING + 7.0, 50.0, 7.0)],
)
def test_only_a_restart_at_the_opening_takes_its_own_step(
    time: float, opening_step: float | None, expected: float
) -> None:
    """The saved step was shortened by the saving run's opening step, so a restart at
    the opening with another opening step must replace it, and no other restart."""
    model = restarted_at(time, saved_dt=7.0)
    take_own_opening_step(model, SolverSpec(opening_step=opening_step))
    assert model.time_manager.dt == expected
