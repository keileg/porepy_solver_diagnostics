"""Saving a run's state at a given time, and restarting a run from it.

The geothermal case spends most of its cost in the years before the wells open, while
the studies concern the opening. A state saved at the opening lets such a study start
there. The state is every value in the grids' data dictionaries
(:class:`ModelStateStorage`), plus the clock, which the arrays do not carry. The state
belongs to the case it was computed for, and is refused for any other.

"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import porepy as pp
from porepy.applications.initialization.model_state_storage import ModelStateStorage
from porepy.numerics.solvers.well_telemetry import find_well_topology

from .metrics import provenance

logger = logging.getLogger(__name__)


class SaveStateAt(pp.models.model_runner.EarlyStopCriterion):
    """Save the model state once the run first reaches a given time; never stop.

    Checked after every time-step attempt. After a failed attempt the model is back at
    its last accepted step, so whatever is saved is an accepted state. The files are
    ``state_<time>s.npz`` (the arrays) and ``state_<time>s.json`` (the clock, the case
    id and the code state), named by the time actually reached.

    Parameters:
        save_time: Simulation time [s] at which to save.
        directory: Where the files are written.
        case_id: Identifier of the case the run computes.

    """

    def __init__(self, save_time: float, directory: Path, case_id: str) -> None:
        self.save_time = save_time
        self.directory = directory
        self.case_id = case_id
        self.saved = False

    def simulation_should_stop(self, model):
        """Save the state if the save time has been reached for the first time."""
        time_manager = model.time_manager
        reached = time_manager.time >= self.save_time or np.isclose(
            time_manager.time, self.save_time, rtol=1e-12, atol=0.0
        )
        if reached and not self.saved:
            stem = self.directory / f"state_{time_manager.time:.0f}s"
            ModelStateStorage(stem.with_suffix(".npz")).save_state(model)
            clock = {
                "time": time_manager.time,
                "dt": time_manager.dt,
                "time_index": time_manager.time_index,
            }
            stem.with_suffix(".json").write_text(
                json.dumps({**clock, "case_id": self.case_id, **provenance()})
            )
            self.saved = True
        return pp.models.model_runner.EarlyStopNotRequested()


def load_saved_state(model, path: Path, case_id: str) -> None:
    """Load a state saved by :class:`SaveStateAt` into a just-prepared model.

    The boundary values of the previous time step differ between the two: a prepared
    model holds some of them, the saved state the ones a model creates at its first
    time step. These are loaded as saved. Every other value must exist in both with the
    same shape; reference values are not compared, since a model allocates them on
    demand.

    Parameters:
        model: The model, prepared for simulation, with no time step taken.
        path: The ``state_<time>s.npz`` file.
        case_id: Identifier of the case the model computes.

    Raises:
        ValueError: If the state belongs to another case, or does not match the model.

    """
    restart = saved_clock(path)
    if restart["case_id"] != case_id:
        raise ValueError(
            f"The state {path} was saved for case {restart['case_id']!r}, "
            f"not {case_id!r}."
        )
    storage = ModelStateStorage(path)
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    _check_matches_model(arrays, storage.capture_state(model))
    storage.apply_state(model, arrays)
    time_manager = model.time_manager
    time_manager.time = restart["time"]
    time_manager.dt = restart["dt"]
    time_manager.time_index = restart["time_index"]
    logger.info(
        "Restarted from %s at t = %s s, dt = %s s.",
        path,
        restart["time"],
        restart["dt"],
    )


def start_first_step_from(model, path: Path, case_id: str, scope: str) -> None:
    """Take the first Newton iterate of the run's first time step from a saved state.

    A model starts every time step from its previous solution. For the first attempt of
    the run's first step, that iterate is then overwritten by the saved state's
    solution: of every variable (`scope` ``"all"``), or only of those on the wells,
    their junctions and the interfaces of both (``"wells"``). The previous solution,
    which the time derivatives refer to, is left alone, so the step poses the same
    problem from another starting point. Retries and later steps start as usual.

    Parameters:
        model: The model, prepared for simulation, before its first time step.
        path: A ``state_<time>s.npz`` saved by :class:`SaveStateAt`.
        case_id: Identifier of the case the model computes.
        scope: ``"all"`` or ``"wells"``.

    Raises:
        ValueError: If the state belongs to another case, the scope is unknown, or the
            model has no wells to restrict to.

    """
    saved = saved_clock(path)
    if saved["case_id"] != case_id:
        raise ValueError(
            f"The state {path} was saved for case {saved['case_id']!r}, "
            f"not {case_id!r}."
        )
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    variables = _variables_in_scope(model, scope)
    values = [_saved_solution(model, arrays, variable) for variable in variables]
    initialize = model.initialize_nonlinear_solution

    def initialize_from_saved_state() -> None:
        initialize()
        for variable, value in zip(variables, values):
            model.equation_system.set_variable_values(
                value, variables=[variable], iterate_index=0
            )
        model.initialize_nonlinear_solution = initialize
        logger.info(
            "First iterate of %d variables (%s) taken from %s.",
            len(variables),
            scope,
            path,
        )

    model.initialize_nonlinear_solution = initialize_from_saved_state


def _variables_in_scope(model, scope: str) -> list:
    variables = list(model.equation_system.variables)
    if scope == "all":
        return variables
    if scope != "wells":
        raise ValueError(f"Unknown scope {scope!r}; use 'all' or 'wells'.")
    topology = find_well_topology(model)
    if topology is None:
        raise ValueError("The model has no wells.")
    domains = [*topology.wells, *topology.junctions, *topology.interfaces]
    return [v for v in variables if any(v.domain is domain for domain in domains)]


def _saved_solution(model, arrays: dict[str, np.ndarray], variable) -> np.ndarray:
    """The saved state's solution (time step index 0) of one variable."""
    if isinstance(variable.domain, pp.MortarGrid):
        kind, grids = "intf", model.mdg.interfaces()
    else:
        kind, grids = "sd", model.mdg.subdomains()
    index = next(i for i, grid in enumerate(grids) if grid is variable.domain)
    key = ModelStateStorage._construct_key(
        kind, index, pp.TIME_STEP_SOLUTIONS, variable.name, 0
    )
    return arrays[key]


def saved_clock(path: Path) -> dict[str, Any]:
    """The clock, case id and code state saved beside a state."""
    return json.loads(path.with_suffix(".json").read_text())


def _check_matches_model(
    saved: dict[str, np.ndarray], prepared: dict[str, np.ndarray]
) -> None:
    def compared(key: str) -> bool:
        grid_type, _, location, _, index = ModelStateStorage._key_to_tuple(key)
        previous_boundary_value = (
            grid_type == "bg" and location == pp.TIME_STEP_SOLUTIONS and index == 1
        )
        return location != pp.REFERENCE_SOLUTIONS and not previous_boundary_value

    differing = {key for key in saved.keys() ^ prepared.keys() if compared(key)}
    if differing:
        raise ValueError(f"The saved state and the model differ by {sorted(differing)}")
    reshaped = [
        key
        for key in saved.keys() & prepared.keys()
        if saved[key].shape != prepared[key].shape
    ]
    if reshaped:
        raise ValueError(f"Saved values of another shape: {sorted(reshaped)}.")
    if not all(np.all(np.isfinite(array)) for array in saved.values()):
        raise ValueError("The saved state has values that are not finite.")
