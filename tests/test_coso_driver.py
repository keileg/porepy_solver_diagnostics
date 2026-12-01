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
import pytest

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
