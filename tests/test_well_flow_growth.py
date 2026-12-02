"""Tests of the time-step cap from the growth rate of well flows.

A failure here most likely means the cap acts on another rate than the flow's, or
never reaches the steps the scheduler takes.

"""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import numpy as np
import porepy as pp
import pytest

from solver_experiments import well_flow_growth
from solver_experiments.case import CaseSpec, SolverSpec, build_model


@pytest.fixture(scope="module")
def well_model(tmp_path_factory):
    """A prepared model with wells: the geothermal example as the harness builds it."""
    directory = tmp_path_factory.mktemp("well_model")
    # gmsh writes the well mesh to the working directory.
    with contextlib.chdir(directory):
        model = build_model(CaseSpec(), SolverSpec(), folder_name="viz")
        model.prepare_simulation()
    return model


def test_growth_rate_estimate_inverts_implicit_euler() -> None:
    """Fluxes stepped by implicit Euler at known rates must give those rates back, and
    the cap must put the fastest growing flux at the given λ dt; a failure means the
    cap acts on another rate than the dynamics'."""
    dt = 20.0
    rates = {"grows": 0.02, "decays": -0.01}
    previous = {"grows": 3.0, "decays": -2.0}
    current = {name: q / (1.0 - rates[name] * dt) for name, q in previous.items()}
    estimated = well_flow_growth.implied_growth_rates(previous, current, dt)
    assert estimated == pytest.approx(rates)
    assert well_flow_growth.growth_rate_cap(estimated, 0.5) == pytest.approx(0.5 / 0.02)
    assert well_flow_growth.growth_rate_cap({"decays": -0.01}, 0.5) == np.inf


@pytest.mark.parametrize(
    "previous, current",
    [(None, {"w": 1.0}), ({"w": 0.0}, {"w": 1.0}), ({"w": -1.0}, {"w": 2.0})],
    ids=["first step", "from zero", "reversal"],
)
def test_no_growth_rate_without_a_flux_of_one_sign(previous, current) -> None:
    """A first step, a flux starting from zero and a reversal imply no rate, so they
    must not cap dt."""
    rates = well_flow_growth.implied_growth_rates(previous, current, 10.0)
    assert rates == {}
    assert well_flow_growth.growth_rate_cap(rates, 0.5) == np.inf


def _newton_status(converged: bool, iterations: int):
    status = (
        pp.solvers.NewtonSolverConverged if converged else pp.solvers.NewtonSolverFailed
    )
    return status(
        convergence_statuses=pp.solvers.ConvergenceStatusCollection(),
        divergence_statuses=pp.solvers.ConvergenceStatusCollection(),
        linear_solver_statuses=[pp.solvers.LinearSolverStatusSuccess(solve_time=0.0)]
        * iterations,
    )


def test_growth_cap_bounds_the_schedulers_next_dt(monkeypatch, tmp_path) -> None:
    """Installed in a time stepper, the cap must bound the dt PorePy's scheduler picks
    after an accepted step, below what the iteration count asks for, and leave a retry
    to the iteration-count control; a failure means the cap never reaches the steps it
    is meant for, or that a failed attempt corrupts its estimate."""
    fluxes = iter([{"w": 1.0}, {"w": 2.0}, {"w": 3.0}])
    monkeypatch.setattr(
        well_flow_growth, "wellhead_fluxes", lambda model, names: next(fluxes)
    )
    intervals = [
        pp.time_stepper.TimeInterval.create(
            t_start=t_start,
            dt_start=10.0,
            dt_min=1e-3,
            dt_max=1e3,
            constraints=[
                pp.time_stepper.TargetNonlinearIterations(
                    iter_min=4,
                    iter_max=7,
                    increase_factor=2.5,
                    decrease_factor=0.6,
                    retry_factor=0.2,
                )
            ],
        )
        for t_start in (0.0, 1e4)
    ]
    time_manager = pp.TimeManager(
        schedule=pp.time_stepper.Schedule(intervals, t_end=2e4)
    )
    scheduler = pp.time_stepper.TimeScheduler(
        time_manager=time_manager, schedule=time_manager.schedule
    )
    log = tmp_path / "growth_cap.jsonl"
    well_flow_growth.cap_dt_by_well_flow_growth(
        time_manager.schedule.intervals, ["w"], 0.5, log
    )
    assert all(len(interval.constraints) == 2 for interval in intervals)
    model = SimpleNamespace(time_manager=time_manager)

    def next_dt(converged: bool) -> float:
        return scheduler.compute_next_time_step(
            time_manager=time_manager,
            success=converged,
            context={
                "model": model,
                "nonlinear_solver_status": _newton_status(converged, 2),
            },
        )

    # Accepted 0 -> 10 s: no estimate yet, so the iteration count alone sets dt.
    time_manager.time, time_manager.dt = 10.0, 10.0
    assert next_dt(True) == pytest.approx(25.0)
    # Accepted 10 -> 35 s with the flux doubled: λ = 0.02 /s caps dt at 25 s.
    time_manager.time, time_manager.dt = 35.0, 25.0
    assert next_dt(True) == pytest.approx(25.0)
    # A failed attempt is retried at the iteration-count control's 0.2 dt.
    assert next_dt(False) == pytest.approx(5.0)
    # Accepted 35 -> 40 s, from the flux of the last accepted step: λ = 1/15 /s.
    time_manager.time, time_manager.dt = 40.0, 5.0
    assert next_dt(True) == pytest.approx(7.5)
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["cap"] for e in entries] == [
        None,
        pytest.approx(25.0),
        pytest.approx(7.5),
    ]


def test_wellhead_fluxes_find_every_named_well(well_model) -> None:
    """Each named well must give the Darcy flux of its face on the domain boundary,
    and an unknown name must be refused rather than leave dt uncapped."""
    names = list(well_model.well_names)
    fluxes = well_flow_growth.wellhead_fluxes(well_model, names)
    assert sorted(fluxes) == sorted(names)
    with pytest.raises(ValueError, match="no-such-well"):
        well_flow_growth.wellhead_fluxes(well_model, [*names, "no-such-well"])


def test_cap_is_installed_once_in_intervals_sharing_constraints(tmp_path) -> None:
    """A TimeManager built from schedule points gives all intervals one constraint
    list; the cap must still appear once per interval, or every step would consult
    it several times."""
    time_manager = pp.TimeManager(schedule=[0.0, 10.0, 20.0], dt_init=1.0)
    intervals = time_manager.schedule.intervals
    well_flow_growth.cap_dt_by_well_flow_growth(
        intervals, ["w"], 0.5, tmp_path / "cap.jsonl"
    )
    for interval in intervals:
        caps = [
            c
            for c in interval.constraints
            if isinstance(c, well_flow_growth.WellFlowGrowthCap)
        ]
        assert len(caps) == 1


def test_runner_caps_every_interval_only_when_asked(tmp_path) -> None:
    """A geothermal run asked for the cap must carry it in every interval of its
    schedule, and one not asked must be unchanged; a failure means the option has no
    effect, or acts on runs that did not ask for it."""
    from solver_experiments.runner import cap_dt_by_growth

    def model_with_schedule():
        time_manager = pp.TimeManager(schedule=[0.0, 10.0, 20.0], dt_init=1.0)
        return SimpleNamespace(time_manager=time_manager)

    uncapped = model_with_schedule()
    before = [len(i.constraints) for i in uncapped.time_manager.schedule.intervals]
    cap_dt_by_growth(uncapped, SolverSpec(), tmp_path)
    after = [len(i.constraints) for i in uncapped.time_manager.schedule.intervals]
    assert after == before

    capped = model_with_schedule()
    solver = SolverSpec(growth_dt_fraction=0.5, growth_wells=("production_well",))
    cap_dt_by_growth(capped, solver, tmp_path)
    for interval in capped.time_manager.schedule.intervals:
        (cap,) = [
            c
            for c in interval.constraints
            if isinstance(c, well_flow_growth.WellFlowGrowthCap)
        ]
        assert cap.names == ["production_well"] and cap.fraction == 0.5


def test_growth_rate_uses_the_step_taken_at_an_interval_start(
    monkeypatch, tmp_path
) -> None:
    """When a step ends on an interval start, the scheduler hands the constraints the
    next interval's starting dt; the rate must still come from the step just taken.
    A failure means λ, and with it the cap, is off by the ratio of the two."""
    fluxes = iter([{"w": 1.0}, {"w": 2.0}])
    monkeypatch.setattr(well_flow_growth, "wellhead_fluxes", lambda m, n: next(fluxes))
    intervals = [
        pp.time_stepper.TimeInterval.create(
            t_start=t_start, dt_start=dt_start, dt_min=1e-3, dt_max=1e3
        )
        for t_start, dt_start in ((0.0, 10.0), (35.0, 5.0))
    ]
    time_manager = pp.TimeManager(schedule=pp.time_stepper.Schedule(intervals, 100.0))
    scheduler = pp.time_stepper.TimeScheduler(
        time_manager=time_manager, schedule=time_manager.schedule
    )
    log = tmp_path / "growth_cap.jsonl"
    well_flow_growth.cap_dt_by_well_flow_growth(intervals, ["w"], 0.5, log)
    context = {
        "model": SimpleNamespace(time_manager=time_manager),
        "nonlinear_solver_status": _newton_status(True, 2),
    }
    for end, dt in ((10.0, 10.0), (35.0, 25.0)):
        time_manager.time, time_manager.dt = end, dt
        scheduler.compute_next_time_step(
            time_manager=time_manager, success=True, context=dict(context)
        )
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["dt"] == 25.0
    assert last["cap"] == pytest.approx(0.5 / 0.02)
