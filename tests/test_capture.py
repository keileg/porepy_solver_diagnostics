"""Tests for the capture of linear systems inside a run.

A failure here means the offline analysis of captured Jacobians would read rows or
columns as the wrong equation, variable or grid, or analyse systems from the wrong
iterations.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import porepy as pp
import pytest
import scipy.sparse as sps
from porepy.numerics.solvers.linear_solvers.linear_solver import (
    LinearSolverStatusSuccess,
)

from solver_experiments.capture import LinearSystemCapture, assembled_dof_map


class _Identity(pp.solvers.LinearSolverBase):
    """Return the right-hand side, so a solve needs no factorisation."""

    def initialize_with_model(self, model) -> None:
        pass

    def solve_linear_system(self, linear_system):
        return linear_system.rhs.copy(), pp.solvers.LinearSolverStatusSuccess(
            solve_time=0.0
        )


def _system(value: float) -> SimpleNamespace:
    """A stand-in for a linear system: the capture reads only its matrix and rhs."""
    return SimpleNamespace(
        matrix=sps.csr_matrix(value * np.eye(2)), rhs=np.array([value, 2 * value])
    )


def test_only_systems_inside_the_window_are_saved(tmp_path) -> None:
    capture = LinearSystemCapture(_Identity(), tmp_path / "systems", (1.0, 2.0))
    model = SimpleNamespace(
        time_manager=SimpleNamespace(time=0.0, dt=0.5),
        equation_system=SimpleNamespace(),
    )
    # The dof map needs a real equation system; it is tested on its own below.
    capture._save_dof_map = lambda: None  # type: ignore[method-assign]
    capture.initialize_with_model(model)  # type: ignore[arg-type]
    for time, value in [(1.0, 1.0), (1.5, 2.0), (2.0, 3.0), (2.5, 4.0)]:
        model.time_manager.time = time
        capture.solve_linear_system(_system(value))  # type: ignore[arg-type]
    saved = sorted((tmp_path / "systems").glob("system_*.npz"))
    assert [float(np.load(path)["time"]) for path in saved] == [1.5, 2.0]
    first = np.load(saved[0])
    matrix = sps.csr_matrix(
        (first["data"], first["indices"], first["indptr"]), shape=first["shape"]
    )
    assert np.allclose(matrix.toarray(), 2.0 * np.eye(2))
    assert np.allclose(first["solution"], [2.0, 4.0])


@pytest.fixture(scope="module")
def fractured_flow_model(tmp_path_factory):
    """A small mass and energy model with one fracture, so the system has subdomain
    and interface blocks of several dimensions."""

    class Model(
        pp.applications.md_grids.model_geometries.SquareDomainOrthogonalFractures,
        pp.MassAndEnergyBalance,
    ):
        pass

    model = Model(
        {
            "fracture_indices": [1],
            "meshing_arguments": {"cell_size": 0.25},
            "folder_name": str(tmp_path_factory.mktemp("visualization")),
        }
    )
    model.prepare_simulation()
    return model


def test_dof_map_covers_every_row_and_column_once(fractured_flow_model) -> None:
    equation_system = fractured_flow_model.equation_system
    matrix = equation_system.assemble().matrix
    dof_map = json.loads(json.dumps(assembled_dof_map(equation_system)))
    for key, size in (("equations", matrix.shape[0]), ("variables", matrix.shape[1])):
        indices = np.concatenate([entry["indices"] for entry in dof_map[key]])
        assert np.array_equal(np.sort(indices), np.arange(size)), key
    kinds = {entry["grid_kind"] for entry in dof_map["variables"]}
    assert kinds == {"subdomain", "interface"}
