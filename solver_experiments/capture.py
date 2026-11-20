"""Capture of the linear systems a run solves, for offline analysis.

A Jacobian assembled outside the nonlinear loop is not one the loop solves, since the
loop assembles after its own pre-iteration updates. Questions about conditioning at a
failing iterate therefore need the systems as the loop hands them to the linear solver.
:class:`LinearSystemCapture` saves those, together with the map from matrix rows and
columns to equations, variables and grids.

"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import porepy as pp
import scipy.sparse as sps


class LinearSystemCapture(pp.solvers.LinearSolverBase):
    """Save every linear system solved within a window of simulation time, then
    delegate the solve.

    Each system goes to ``system_<n>.npz`` in `directory`: the matrix (CSR arrays), the
    right-hand side, the solution, and the time and time step it belongs to. The row
    and column map is written once, to ``dof_map.json``.

    Parameters:
        delegate: The solver doing the actual work.
        directory: Where the systems are written. Created if missing.
        window: Simulation times `(start, end)`; a system is saved when the time it
            solves for lies in `(start, end]`.

    """

    def __init__(
        self,
        delegate: pp.solvers.LinearSolverBase,
        directory: Path,
        window: tuple[float, float],
    ) -> None:
        self.delegate = delegate
        self.directory = directory
        self.window = window
        self.num_saved = 0
        self._model: pp.PorePyModel | None = None

    def initialize_with_model(self, model: pp.PorePyModel) -> None:
        """Keep the model for its time, and forward the initialisation."""
        self._model = model
        self.delegate.initialize_with_model(model)

    def solve_linear_system(
        self, linear_system: pp.solvers.LinearSystem
    ) -> tuple[np.ndarray, pp.solvers.LinearSolverStatus]:
        """Solve with the wrapped solver, saving the system if it is in the window."""
        solution, status = self.delegate.solve_linear_system(linear_system)
        assert self._model is not None, "initialize_with_model was not called"
        time_manager = self._model.time_manager
        if self.window[0] < time_manager.time <= self.window[1]:
            self._save(linear_system, solution, time_manager.time, time_manager.dt)
        return solution, status

    def _save(
        self,
        linear_system: pp.solvers.LinearSystem,
        solution: np.ndarray,
        time: float,
        dt: float,
    ) -> None:
        if self.num_saved == 0:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._save_dof_map()
        matrix = sps.csr_matrix(linear_system.matrix)
        np.savez_compressed(
            self.directory / f"system_{self.num_saved:04d}.npz",
            data=matrix.data,
            indices=matrix.indices,
            indptr=matrix.indptr,
            shape=np.asarray(matrix.shape),
            rhs=linear_system.rhs,
            solution=solution,
            time=time,
            dt=dt,
        )
        self.num_saved += 1

    def _save_dof_map(self) -> None:
        assert self._model is not None
        dof_map = assembled_dof_map(self._model.equation_system)
        (self.directory / "dof_map.json").write_text(json.dumps(dof_map))


def assembled_dof_map(equation_system: pp.ad.EquationSystem) -> dict:
    """Map the rows and columns of the fully assembled system to their origin.

    Returns:
        ``{"equations": [...], "variables": [...]}``. Each entry names an equation
        (variable), the grid it lives on, given by its id and dimension, and the
        row (column) indices it occupies in the assembled matrix.

    """
    equations = [
        {
            "name": equation.name,
            **_grid_fields(equation.domain),
            "indices": np.asarray(indices).tolist(),
        }
        for equation, indices in equation_system.equation_indexer.indices.items()
    ]
    variables = [
        {
            "name": variable.name,
            **_grid_fields(variable.domain),
            "indices": equation_system.dofs_of([variable]).tolist(),
        }
        for variable in equation_system.variables
    ]
    return {"equations": equations, "variables": variables}


def _grid_fields(grid: pp.GridLike) -> dict:
    """Identify a subdomain or interface by kind, id and dimension."""
    kind = "interface" if isinstance(grid, pp.MortarGrid) else "subdomain"
    return {"grid_kind": kind, "grid_id": int(grid.id), "dim": int(grid.dim)}
