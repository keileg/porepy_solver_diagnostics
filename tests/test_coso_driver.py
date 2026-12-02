"""Tests of the Coso driver's changes to a runscript's model.

The driver runs the runscripts unmodified and changes only what a variant names, so a
failure here most likely means a variant differs from the script in more than it says.

"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import porepy as pp
import pytest
from porepy.numerics.solvers.newton_solver import NewtonSolver

from solver_experiments.case import CaseSpec, SolverSpec, build_model

COSO_CASE = Path(__file__).parents[1] / "cases" / "coso"


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(COSO_CASE))
    import driver

    return driver


def test_meshing_overrides_replace_only_the_named_arguments(driver) -> None:
    script_arguments = {"cell_size_boundary": 318.0, "cell_size_fracture": 76.0}
    model = SimpleNamespace(params={"meshing_arguments": script_arguments})
    driver._override_meshing_arguments(model, {"cell_size_boundary": 1000.0})
    assert model.params["meshing_arguments"] == {
        "cell_size_boundary": 1000.0,
        "cell_size_fracture": 76.0,
    }
    assert script_arguments["cell_size_boundary"] == 318.0


@pytest.fixture(scope="module")
def well_model(tmp_path_factory):
    """A prepared model with wells: the geothermal example as the harness builds it."""
    directory = tmp_path_factory.mktemp("well_model")
    # gmsh writes the well mesh to the working directory.
    with contextlib.chdir(directory):
        model = build_model(CaseSpec(), SolverSpec(), folder_name="viz")
        model.prepare_simulation()
    return model


def _sign_pattern(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Nonzero values of alternating sign, shaped as the given arrays."""
    return [np.where(np.arange(a.size) % 2 == 0, 1.0, -1.0) for a in arrays]


def test_held_well_fluxes_replace_the_stored_ones(driver, well_model) -> None:
    """Holding must replace what every upwind discretisation of the wells reads; a
    failure means a held direction would not reach the discretisation."""
    fluxes = driver._WellUpwindFluxes(well_model)
    stored = fluxes.current()
    pattern = _sign_pattern(stored)
    fluxes.hold(pattern)
    try:
        assert all(np.array_equal(a, b) for a, b in zip(fluxes.current(), pattern))
        for key in well_model.darcy_flux_storage_keywords():
            for grid_data, held in zip(fluxes._data, pattern):
                assert np.array_equal(
                    grid_data[driver.pp.PARAMETERS][key]["darcy_flux"], held
                )
        reversed_pattern = [-f for f in pattern]
        assert fluxes.contradicted(pattern, reversed_pattern) == sum(
            f.size for f in pattern
        )
    finally:
        fluxes.hold(stored)


class _FakeFluxModel:
    """Stands in for a model: storing the fluxes copies the 'physical' ones."""

    def __init__(self, physical: list[np.ndarray]) -> None:
        self.physical = physical
        self.stored = [f.copy() for f in physical]
        self.time_manager = SimpleNamespace(time=10.0, dt=1.0)

    def update_flux_values(self) -> None:
        self.stored = [f.copy() for f in self.physical]

    def before_time_step(self) -> None:
        self.update_flux_values()

    def after_nonlinear_iteration(self, *args, **kwargs) -> None:
        self.update_flux_values()

    def after_nonlinear_convergence(self) -> None:
        pass

    def before_nonlinear_iteration(self) -> None:
        pass


@pytest.fixture
def fake_fluxes(driver, monkeypatch):
    """Make the hooks handle the stored fluxes of a :class:`_FakeFluxModel`."""
    contradicted = driver._WellUpwindFluxes.contradicted

    class FakeFluxes:
        def __init__(self, model) -> None:
            self.model = model

        def current(self):
            return [f.copy() for f in self.model.stored]

        def hold(self, fluxes):
            self.model.stored = [f.copy() for f in fluxes]

    FakeFluxes.contradicted = staticmethod(contradicted)
    monkeypatch.setattr(driver, "_WellUpwindFluxes", FakeFluxes)


def test_freeze_holds_the_fluxes_after_the_given_iteration(
    driver, fake_fluxes, tmp_path
) -> None:
    """Each attempt must upwind as usual up to the given iteration and in that
    iteration's directions after it, whatever the iterates do."""
    model = _FakeFluxModel([np.array([1.0, 1.0])])
    log = tmp_path / "frozen.jsonl"
    driver._freeze_well_upwind(model, after=1, path=log)
    model.before_time_step()
    model.physical = [np.array([1.0, -1.0])]
    model.after_nonlinear_iteration()
    model.physical = [np.array([-1.0, -1.0])]
    model.after_nonlinear_iteration()
    assert np.array_equal(model.stored[0], [1.0, -1.0])
    # The next attempt starts from its own state, not the previous attempt's held one.
    model.before_time_step()
    assert np.array_equal(model.stored[0], [-1.0, -1.0])
    model.physical = [np.array([2.0, 2.0])]
    model.after_nonlinear_iteration()
    assert np.array_equal(model.stored[0], [2.0, 2.0])
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["iteration"], e["contradicted"]) for e in entries] == [(2, 1)]


def test_recorded_upwind_is_held_in_the_attempts_it_is_asked_for(
    driver, fake_fluxes, tmp_path
) -> None:
    """A converged attempt's fluxes must be recorded under its start time, and an
    oracle run must upwind in them from the first assembly of an attempt with that
    start, and only there. A failure means the oracle tests other directions than
    those of the recorded solution."""
    recording = _FakeFluxModel([np.array([-1.0, 1.0])])
    record = tmp_path / "well_upwind.jsonl"
    driver._record_well_upwind(recording, record)
    recording.after_nonlinear_convergence()
    assert json.loads(record.read_text()) == {
        "start": 9.0,
        "dt": 1.0,
        "fluxes": [[-1.0, 1.0]],
    }
    model = _FakeFluxModel([np.array([1.0, 1.0])])
    log = tmp_path / "oracle.jsonl"
    with pytest.raises(ValueError):
        driver._hold_recorded_well_upwind(model, record, [5.0], log)
    driver._hold_recorded_well_upwind(model, record, [9.0], log)
    model.before_time_step()
    assert np.array_equal(model.stored[0], [-1.0, 1.0])
    model.physical = [np.array([1.0, -1.0])]
    model.after_nonlinear_iteration()
    assert np.array_equal(model.stored[0], [-1.0, 1.0])
    model.time_manager.time = 12.0
    model.before_time_step()
    assert np.array_equal(model.stored[0], [1.0, -1.0])
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["iteration"], e["contradicted"]) for e in entries] == [(0, 1), (1, 2)]


@pytest.fixture
def fresh_well_model(tmp_path, monkeypatch):
    """A prepared model with wells, for a test that changes its state."""
    monkeypatch.chdir(tmp_path)
    model = build_model(CaseSpec(), SolverSpec(), folder_name="viz")
    model.prepare_simulation()
    return model


def test_well_subsystem_is_a_square_block_on_the_well_grids(
    driver, fresh_well_model
) -> None:
    """The subsystem must pair as many equations as unknowns, all on the wells,
    their junctions and their interfaces; a failure means a subsystem solve would
    be ill-posed or update unknowns outside the wells."""
    mdg = fresh_well_model.mdg
    subsystem = driver._well_subsystem(fresh_well_model)
    matrix, rhs = subsystem.linear_system(fresh_well_model)
    assert matrix.shape == (subsystem.columns.size, subsystem.columns.size)
    assert rhs.size == subsystem.columns.size
    reservoir = [sd for sd in mdg.subdomains() if sd.dim >= 2]
    reservoir_interfaces = [
        intf
        for intf in mdg.interfaces()
        if all(sd in reservoir for sd in mdg.interface_to_subdomain_pair(intf))
    ]
    assert not any(
        variable.domain in reservoir + reservoir_interfaces
        for variable in subsystem.variables
    )


def test_well_subsystem_solve_converges_and_holds_the_rest(
    driver, fresh_well_model
) -> None:
    """From well temperatures moved off a solution, the subsystem solve must converge
    and leave every other unknown as it was. A failure points at the mapping of the
    subsystem increment into the global one."""
    model = fresh_well_model
    system = model.equation_system
    subsystem = driver._well_subsystem(model)
    well_temperatures = [
        v for v in subsystem.variables if v.name == "temperature" and v.domain.dim == 1
    ]
    shifted = system.get_variable_values(well_temperatures, iterate_index=0) + 10.0
    system.set_variable_values(shifted, well_temperatures, iterate_index=0)
    model.update_derived_quantities()
    others = np.setdiff1d(np.arange(system.num_dofs()), subsystem.columns)
    before = system.get_variable_values(iterate_index=0)[others]
    converged, entries = driver._solve_well_subsystem(NewtonSolver(), model, subsystem)
    assert converged
    assert entries[0]["increment"] > 1.0
    assert np.array_equal(system.get_variable_values(iterate_index=0)[others], before)


def test_wells_are_solved_first_only_before_the_chosen_attempts_first_iteration(
    driver, monkeypatch, tmp_path
) -> None:
    """The well solve must precede the first iteration of an attempt with a chosen
    start, retries included, and no other iteration; a failure means the global
    Newton runs from another state than intended."""
    solves = []
    monkeypatch.setattr(driver, "_well_subsystem", lambda model: "subsystem")
    monkeypatch.setattr(
        driver,
        "_solve_well_subsystem",
        lambda solver, model, subsystem: solves.append(model.time_manager.time)
        or (True, []),
    )
    model = _FakeFluxModel([np.array([1.0])])
    log = tmp_path / "wells_first.jsonl"
    driver._solve_wells_first(None, model, [9.0], log)
    for end_time in (10.0, 10.0, 11.0):
        model.time_manager.time = end_time
        model.before_time_step()
        model.before_nonlinear_iteration()
        model.before_nonlinear_iteration()
    assert solves == [10.0, 10.0]
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["start"], e["converged"]) for e in entries] == [(9.0, True)] * 2


def test_growth_rate_estimate_inverts_implicit_euler(driver) -> None:
    """Fluxes stepped by implicit Euler at known rates must give those rates back, and
    the cap must put the fastest growing flux at the given λ dt; a failure means the
    cap acts on another rate than the dynamics'."""
    dt = 20.0
    rates = {"grows": 0.02, "decays": -0.01}
    previous = {"grows": 3.0, "decays": -2.0}
    current = {name: q / (1.0 - rates[name] * dt) for name, q in previous.items()}
    estimated = driver._implied_growth_rates(previous, current, dt)
    assert estimated == pytest.approx(rates)
    assert driver._growth_rate_cap(estimated, 0.5) == pytest.approx(0.5 / 0.02)
    assert driver._growth_rate_cap({"decays": -0.01}, 0.5) == np.inf


@pytest.mark.parametrize(
    "previous, current",
    [(None, {"w": 1.0}), ({"w": 0.0}, {"w": 1.0}), ({"w": -1.0}, {"w": 2.0})],
    ids=["first step", "from zero", "reversal"],
)
def test_no_growth_rate_without_a_flux_of_one_sign(driver, previous, current) -> None:
    """A first step, a flux starting from zero and a reversal imply no rate, so they
    must not cap dt."""
    rates = driver._implied_growth_rates(previous, current, 10.0)
    assert rates == {}
    assert driver._growth_rate_cap(rates, 0.5) == np.inf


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


def test_growth_cap_bounds_the_schedulers_next_dt(
    driver, monkeypatch, tmp_path
) -> None:
    """Installed in a time stepper, the cap must bound the dt PorePy's scheduler picks
    after an accepted step, below what the iteration count asks for, and leave a retry
    to the iteration-count control; a failure means the cap never reaches the steps it
    is meant for, or that a failed attempt corrupts its estimate."""
    pp = driver.pp
    fluxes = iter([{"w": 1.0}, {"w": 2.0}, {"w": 3.0}])
    monkeypatch.setattr(driver, "_wellhead_fluxes", lambda model, names: next(fluxes))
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
    driver._cap_dt_by_well_flow_growth(
        SimpleNamespace(scheduler=scheduler), ["w"], 0.5, log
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


def test_wellhead_fluxes_find_every_named_well(driver, well_model) -> None:
    """Each named well must give the Darcy flux of its face on the domain boundary,
    and an unknown name must be refused rather than leave dt uncapped."""
    names = list(well_model.well_names)
    fluxes = driver._wellhead_fluxes(well_model, names)
    assert sorted(fluxes) == sorted(names)
    with pytest.raises(ValueError, match="no-such-well"):
        driver._wellhead_fluxes(well_model, [*names, "no-such-well"])
