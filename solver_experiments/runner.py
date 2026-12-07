"""Run one (case, solver configuration) pair and write its metrics.

One run produces three files in its own directory: `metrics.json` (everything the
comparison tool reads), `telemetry.jsonl` (PorePy's own per-iteration records) and
`run.log` (the console output, kept because a crash leaves its traceback only there).

"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import porepy as pp

from .case import (
    ADMISSIBILITY_BOUNDS,
    CaseSpec,
    SolverSpec,
    build_case_linear_solver,
    build_model,
    build_solver,
)
from .instrumentation import AssemblyTimers, count_capped_dofs, instrument_assembly
from .metrics import HARNESS_ROOT, RunMetrics, collect_metrics
from .provenance import repository_state, resumed_from_state
from .restart import SaveStateAt, load_saved_state, start_first_step_from
from .well_flow_growth import cap_dt_by_well_flow_growth

logger = logging.getLogger(__name__)


def run_case(
    case: CaseSpec,
    solver: SolverSpec,
    output_directory: Path,
    restart_from: Path | None = None,
    save_state_at: Sequence[float] = (),
    restart_state: Path | None = None,
    initial_iterate: Path | None = None,
    initial_iterate_scope: str = "all",
) -> RunMetrics:
    """Run one case with one solver configuration and write its metrics.

    Parameters:
        case: The case to run.
        solver: The solver configuration to run it with.
        output_directory: Directory for this run's three output files. Created if
            missing; existing files are overwritten.
        restart_from: Results directory of an earlier run to resume from, so that a
            single hard time step can be studied without paying for everything before
            it. `None` starts from the initial condition.
        save_state_at: Simulation times [s] at which to save the full model state
            into `output_directory` (:class:`~solver_experiments.restart.SaveStateAt`).
        restart_state: A state saved that way, by a run of the same case, to start
            from instead of the initial condition. Unlike `restart_from`, it restores
            every value the model holds, not only the exported variables.
        initial_iterate: A state saved that way, by a run of the same case, whose
            solution is the first Newton iterate of the run's first time step
            (:func:`~solver_experiments.restart.start_first_step_from`). `None`
            starts from the previous solution, as usual.
        initial_iterate_scope: Which variables take the saved solution: ``"all"``, or
            ``"wells"`` for the wells, their junctions and their interfaces.

    Returns:
        The metrics of the run, also written to `metrics.json`.

    """
    telemetry_path = _prepare_output_directory(output_directory)

    timers = AssemblyTimers()
    model = build_model(
        case,
        solver,
        folder_name=str(output_directory / "viz"),
        restart_from=None if restart_from is None else restart_from / "viz",
    )

    t_0 = time.time()
    model.prepare_simulation()
    if restart_state is not None:
        load_saved_state(model, restart_state, case.case_id)
        take_own_opening_step(model, solver)
    if initial_iterate is not None:
        start_first_step_from(
            model, initial_iterate, case.case_id, initial_iterate_scope
        )
    timers.prepare_time = time.time() - t_0
    timers.extra = _model_size(model)

    instrument_assembly(model, timers)
    cap_dt_by_growth(model, solver, output_directory)
    recorder = _build_recorder(solver, telemetry_path, model)
    linear_solver = build_case_linear_solver(solver, output_directory)
    nonlinear_solver = build_solver(model, solver, recorder, linear_solver)
    count_capped_dofs(nonlinear_solver, timers)
    runner = pp.ModelRunner(
        model,
        _runner_params(solver, model),
        time_stepper=_time_stepper(model, solver, recorder),
        nonlinear_solver=nonlinear_solver,
        early_stop_criteria=[
            SaveStateAt(save_time, output_directory, case.case_id)
            for save_time in save_state_at
        ],
    )

    success, failure_reason = True, None
    t_0 = time.time()
    try:
        runner.run()
    except Exception as error:  # noqa: BLE001 - any failure is a data point, not a bug
        success, failure_reason = False, f"{type(error).__name__}: {error}"
        logger.warning("Run %s/%s failed: %s", case.case_id, solver.solver_id, error)
    timers.run_time = time.time() - t_0
    timers.linear_solve_time = sum(linear_solver.record.solve_times)
    timers.extra["simulated_time"] = model.time_manager.time
    timers.extra["end_time"] = model.time_manager.schedule.t_end

    metrics = collect_metrics(
        case_id=case.case_id,
        solver_id=solver.solver_id,
        case=_as_data(case),
        solver=_as_data(solver),
        success=success,
        failure_reason=failure_reason,
        timing=timers.summary(),
        linear_solver=linear_solver.record.summary(),
        telemetry_path=telemetry_path if recorder is not None else None,
        expensive_iterations=model.time_manager.iter_optimal_range[1],
        case_state=repository_state(HARNESS_ROOT),
        resumed_from=_resumed_from(restart_from, restart_state, initial_iterate),
    )
    (output_directory / "metrics.json").write_text(
        json.dumps(metrics.as_dict(), indent=2, sort_keys=True, default=_json_default)
    )
    return metrics


def take_own_opening_step(model, solver: SolverSpec) -> None:
    """Make a run restarted at the well opening take its own first step there.

    The clock of a saved state carries the step its run was about to take, which that
    run's own opening step had already shortened. A run that sets another opening step
    must start with it; otherwise the saved step stands.

    Parameters:
        model: The model, with a saved state just loaded.
        solver: The configuration of the restarted run.

    """
    opening = model.params["well_schedule"]["injection_well"][1].start
    at_opening = np.isclose(model.time_manager.time, opening, rtol=0.0, atol=1e-6)
    if solver.opening_step is not None and at_opening:
        model.time_manager.dt = solver.opening_step


def cap_dt_by_growth(model, solver: SolverSpec, output_directory: Path) -> None:
    """Cap the model's time steps by the growth of the wells' flows, if asked to.

    The cap's log, ``growth_cap.jsonl``, is appended to line by line, so a stale one
    from an earlier run into the same directory is removed first.

    """
    if solver.growth_dt_fraction is None:
        return
    log = output_directory / "growth_cap.jsonl"
    log.unlink(missing_ok=True)
    cap_dt_by_well_flow_growth(
        model.time_manager.schedule.intervals,
        list(solver.growth_wells or ()),
        solver.growth_dt_fraction,
        log,
    )


def _prepare_output_directory(output_directory: Path) -> Path:
    """Create the run's directory and return the path of its telemetry file.

    The telemetry file is opened for appending, so a rerun into a directory that
    already holds one would concatenate the two runs. The metrics are derived from that
    file, and a concatenation reads as a single run of twice the length rather than as
    a mistake, so the stale file is removed here.

    """
    output_directory.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_directory / "telemetry.jsonl"
    telemetry_path.unlink(missing_ok=True)
    return telemetry_path


def _build_recorder(solver: SolverSpec, telemetry_path: Path, model):
    """Build the telemetry recorder, or None if telemetry is switched off."""
    if solver.telemetry_verbosity == 0:
        return None
    return pp.solvers.NonlinearTelemetryRecorder(
        pp.solvers.TelemetryConfig(
            output_path=telemetry_path,
            verbosity=solver.telemetry_verbosity,
            admissibility_bounds=admissibility_bounds_in_model_units(model),
        )
    )


def admissibility_bounds_in_model_units(model) -> dict[str, tuple[float, float]]:
    """:data:`ADMISSIBILITY_BOUNDS` in the units the model stores its values in.

    The telemetry compares the bounds against stored values, which are scaled: under
    the shipped units pressure is stored in units of 1e5 Pa, and a bound left in SI
    would count the wrong cells.

    """
    converted = {}
    for name, (lower, upper) in ADMISSIBILITY_BOUNDS.items():
        variable = model.equation_system.get_variables([name])[0]
        si_units = variable.tags["si_units"]
        converted[name] = (
            model.units.convert_units(lower, si_units),
            model.units.convert_units(upper, si_units),
        )
    return converted


def _time_stepper(model, solver: SolverSpec, recorder):
    """Build the time stepper, so that it too reports to the telemetry recorder."""
    return pp.time_stepper.TimeStepper(
        scheduler=pp.time_stepper.assemble_default_time_scheduler(
            time_manager=model.time_manager
        ),
        max_attempts=solver.max_attempts,
        telemetry=recorder,
    )


def _runner_params(solver: SolverSpec, model) -> dict[str, Any]:
    """Parameters for `ModelRunner` itself, which must not name a nonlinear solver."""
    from .case import build_solver_params

    return build_solver_params(solver, model)


def _model_size(model) -> dict[str, Any]:
    """Record the discrete size of the problem, which sets the cost of every solve."""
    mdg = model.mdg
    return {
        "num_dofs": int(model.equation_system.num_dofs()),
        "num_cells_by_dimension": {
            str(dim): int(sum(sd.num_cells for sd in mdg.subdomains(dim=dim)))
            for dim in range(mdg.dim_max(), -1, -1)
        },
        "num_mortar_cells": int(sum(intf.num_cells for intf in mdg.interfaces())),
    }


def _json_default(value: Any) -> Any:
    """Convert numpy scalars and arrays, which `json` does not handle, to plain data."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable.")


def _as_data(spec: CaseSpec | SolverSpec) -> dict[str, Any]:
    """Return a spec as plain JSON-serialisable data."""
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in vars(spec).items()
    }


def _resumed_from(*sources: Path | None) -> dict | None:
    """The first of the saved runs or states a run started from, as a record."""
    return resumed_from_state(next((s for s in sources if s is not None), None))
