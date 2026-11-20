"""Tests for saving a run's state and restarting from it.

A failure here means a restarted study would not start from the state the original run
had at that time, so any difference between it and a full run would be an artefact.
"""

from __future__ import annotations

import numpy as np
import porepy as pp
import pytest
from porepy.applications.initialization.model_state_storage import ModelStateStorage

from solver_experiments.restart import SaveStateAt, load_saved_state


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
