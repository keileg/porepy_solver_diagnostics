"""Tests for saving a run's state and restarting from it.

A failure here means a restarted study would not start from the state the original run
had at that time, so any difference between it and a full run would be an artefact.
"""

from __future__ import annotations

import numpy as np
import porepy as pp
import pytest
from porepy.applications.initialization.model_state_storage import ModelStateStorage

import json

from solver_experiments.restart import (
    SaveStateAt,
    load_saved_state,
    start_first_step_from,
)


class _Model(
    pp.applications.md_grids.model_geometries.SquareDomainOrthogonalFractures,
    pp.MassAndEnergyBalance,
):
    pass


def _model(folder, end_time: float = 4.0) -> _Model:
    return _Model(
        {
            "fracture_indices": [1],
            "meshing_arguments": {"cell_size": 0.25},
            "folder_name": str(folder),
            "time_manager": pp.TimeManager(
                schedule=[0.0, end_time], dt_init=1.0, constant_dt=True
            ),
        }
    )


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """A model run to t = 2 with its state saved there, and the saved file."""
    directory = tmp_path_factory.mktemp("run")
    model = _model(directory / "viz", end_time=2.0)
    pp.run_time_dependent_model(model)
    saver = SaveStateAt(2.0, directory, case_id="case")
    saver.simulation_should_stop(model)
    return model, directory / "state_2s.npz"


def test_restart_restores_every_value_and_the_clock(saved, tmp_path) -> None:
    original, path = saved
    restarted = _model(tmp_path / "viz")
    restarted.prepare_simulation()
    load_saved_state(restarted, path, case_id="case")
    storage = ModelStateStorage(path)
    expected = storage.capture_state(original)
    actual = storage.capture_state(restarted)
    for key, values in expected.items():
        if pp.REFERENCE_SOLUTIONS not in key:
            assert np.array_equal(actual[key], values), key
    assert restarted.time_manager.time == original.time_manager.time
    assert restarted.time_manager.time_index == original.time_manager.time_index


def test_a_state_of_another_case_is_refused(saved, tmp_path) -> None:
    _, path = saved
    restarted = _model(tmp_path / "viz")
    restarted.prepare_simulation()
    with pytest.raises(ValueError, match="saved for case"):
        load_saved_state(restarted, path, case_id="another case")


def _shifted_state(model, directory, case_id: str, shift: float):
    """A state file whose solutions are the model's, shifted by a known amount."""
    storage = ModelStateStorage(directory / "state_9s.npz")
    arrays = {
        key: value + shift if pp.TIME_STEP_SOLUTIONS in key else value
        for key, value in storage.capture_state(model).items()
    }
    np.savez(storage.path, **arrays)
    storage.path.with_suffix(".json").write_text(json.dumps({"case_id": case_id}))
    return storage.path


def test_first_iterate_is_taken_from_the_state_once(tmp_path) -> None:
    """The first step must start from the saved solution while its time derivative
    still refers to the previous one, and only the first attempt may do so. A failure
    means a flowing-start study poses another problem than the run it is compared
    with."""
    model = _model(tmp_path / "viz")
    model.prepare_simulation()
    equation_system = model.equation_system
    previous = equation_system.get_variable_values(time_step_index=0).copy()
    path = _shifted_state(model, tmp_path, "case", shift=3.0)
    start_first_step_from(model, path, case_id="case", scope="all")
    model.before_time_step()
    assert np.allclose(
        equation_system.get_variable_values(iterate_index=0), previous + 3
    )
    assert np.array_equal(
        equation_system.get_variable_values(time_step_index=0), previous
    )
    model.before_time_step()
    assert np.array_equal(
        equation_system.get_variable_values(iterate_index=0), previous
    )


@pytest.mark.parametrize(
    ("case_id", "scope", "message"),
    [("another case", "all", "saved for case"), ("case", "wells", "no wells")],
)
def test_an_unusable_initial_iterate_is_refused(tmp_path, case_id, scope, message):
    model = _model(tmp_path / "viz")
    model.prepare_simulation()
    path = _shifted_state(model, tmp_path, "case", shift=1.0)
    with pytest.raises(ValueError, match=message):
        start_first_step_from(model, path, case_id=case_id, scope=scope)


def test_a_wells_only_iterate_leaves_the_reservoir_alone(tmp_path, monkeypatch):
    """Only well, junction and well-interface unknowns may take the saved values. A
    failure means a well-local flowing start also changes the reservoir's start."""
    from porepy.numerics.solvers.well_telemetry import find_well_topology

    from solver_experiments.case import CaseSpec, SolverSpec, build_model

    monkeypatch.chdir(tmp_path)  # gmsh writes its mesh files to the working directory
    model = build_model(CaseSpec(), SolverSpec(), folder_name="viz")
    model.prepare_simulation()
    equation_system = model.equation_system
    previous = equation_system.get_variable_values(time_step_index=0).copy()
    path = _shifted_state(model, tmp_path, "case", shift=1.0)
    start_first_step_from(model, path, case_id="case", scope="wells")
    model.initialize_nonlinear_solution()
    changed = equation_system.get_variable_values(iterate_index=0) != previous
    topology = find_well_topology(model)
    well_domains = [*topology.wells, *topology.junctions, *topology.interfaces]
    well_dofs = np.zeros(previous.size, dtype=bool)
    for variable in equation_system.variables:
        if any(variable.domain is domain for domain in well_domains):
            well_dofs[equation_system.dofs_of([variable])] = True
    assert well_dofs.any()
    assert np.array_equal(changed, well_dofs)
