"""Run a Coso runscript unchanged, instrumented through two hooks.

The runscripts build their model, schedule and nonlinear solver inside their own
``__main__`` block, so they cannot be driven through ``CaseSpec``. Instead, each run
executes the script itself, from a snapshot of the Coso repository at a pinned commit,
after two hooks have been installed:

- PorePy's ``initialization_pipeline``, which the script calls first;
- ``pp.ModelRunner``, which the script then uses for the main run.

Each hook instruments the nonlinear solver the script built, the same way
:func:`solver_experiments.run_case` instruments its own:
- per-solve backward error and update norm (:class:`InstrumentedSolver`);
- telemetry;
- capped-dof counts;
- assembly timing, for the main run.

A variant can also swap the linear solver, switch on the temperature and pressure cap,
stop the main run early, stop after meshing, or restart the main run from a saved
state. Nothing else about the script changes,
so a variant differs from the original by exactly the options it names.

Example:
    scripts/campaign_env.sh python cases/coso/driver.py runscript_3 results/coso/rs3

"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import logging
import os
import re
import resource
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import porepy as pp
import scipy.sparse.linalg as spla
import porepy.applications.initialization.initialization as initialization_module
from porepy.applications.initialization.model_state_storage import ModelStateStorage
from porepy.numerics.solvers.well_telemetry import find_well_topology
from porepy.time_stepper.time_step_status import TimeStepperStatusSuccess

from solver_experiments.case import ADMISSIBILITY_BOUNDS
from solver_experiments.instrumentation import (
    AssemblyTimers,
    count_capped_dofs,
    instrument_assembly,
)
from solver_experiments.linear_solvers import (
    InstrumentedSolver,
    backward_error,
    build_linear_solver,
)
from solver_experiments.metrics import collect_metrics, provenance
from solver_experiments.provenance import committed_state, resumed_from_state
from solver_experiments.well_flow_growth import cap_dt_by_well_flow_growth

import stopping

logger = logging.getLogger(__name__)

COSO_REPOSITORY = Path("/workdir/Coso")
COSO_COMMIT = "2f95e65"
"""Head of branch ``october-attempt`` when the case was taken on (2026-11-10)."""

LINEAR_SOLVERS = ("as_given", "pypardiso", "thm_factory", "system_amg")


@dataclass
class Variant:
    """What a run changes relative to the runscript as given.

    Attributes:
        script: Name of the runscript, e.g. ``"runscript_3"`` or
            ``"runscript_4_standalone"``.
        linear_solver: ``"as_given"`` keeps the script's own linear solver;
            ``"pypardiso"`` replaces it by the direct solver; ``"thm_factory"`` and
            ``"system_amg"`` select one of the two PETSc preconditioners the scripts
            use, with the scripts' own PETSc options.
        cap: Whether to cap temperature and pressure to :data:`ADMISSIBILITY_BOUNDS`,
            in the initialisation and the main run alike.
        stop_after: Simulated time [s] after which the main run stops, or None to run
            the script's whole schedule.
        mesh_only: Stop after preparing the model, having recorded its size and
            well-fracture connections.
        steady_state: A ``steady_state.npz`` saved by an earlier run's
            initialisation, to start from instead of time stepping to a steady state.
            The pipeline still validates it against this run's model.
        stop_at_step_cut: Stop after the first accepted time step that needed more
            than one attempt, i.e. after the first cut of dt, in whichever phase it
            happens. Nothing is stored as a steady state.
        solver_options: PETSc options merged into the script's, per solver key (e.g.
            ``{"mechanics_amg": {"ksp_type": "gmres"}}``); for ``"thm_factory"``,
            ``"system_amg"``, and ``"as_given"`` when the script's own solver is a
            ``pp_solvers`` one.
        main_solver_options: As ``solver_options``, merged on top of them in the main
            run only; the initialisation keeps the script's options (and
            ``solver_options``).
        dump_systems_min_dt: Save every linear system solved at a time step of at
            least this size [s], with its solution and index maps, under
            ``systems_{phase}/``; None saves none.
        gmres_restart: GMRES restart length of the outer solve, replacing PETSc's
            default as set by ``pp_solvers``; only for ``"thm_factory"`` and
            ``"system_amg"``. None keeps the script's options.
        replay: Solver variants to also solve each system with, where the time step is
            at least ``replay_min_dt``, before the run's own solver solves it (see
            :class:`_Replay`). Each entry has a ``"label"``, and optionally a
            ``"fixed_stress_scale"`` (a factor on ``pp_solvers``' fixed-stress term)
            and ``"solver_options"`` (merged as ``solver_options`` is). Only for
            ``"thm_factory"`` and ``"system_amg"``. None replays nothing.
        replay_min_dt: Smallest time step [s] whose systems are replayed.
        replay_systems: Number of systems to replay; the run stops after the last.
        wells_to_first_fracture: Names of wells to end at their shallowest fracture
            crossing instead of the script's trimming, so that each meets one fracture
            only (see :func:`_end_wells_at_first_fracture`). Only for ``runscript_3``.
        log_well: Name of a well whose state is written at every Newton iteration, to
            ``well_log.jsonl`` (see :func:`_install_well_log`). None logs nothing.
        max_failed_attempts: Stop once this many time-step attempts have failed in
            total, over both phases. None never stops for that reason.
        steps_after_cut: Stop once this many time steps have been accepted after the
            first accepted step that needed a cut of dt. None never stops for that
            reason.
        initialize_without_wells: Run the initialisation on the model with all wells
            left out, save its steady state for a full model to start from
            (``state_without_wells.npz``, see :func:`_save_state_without_wells`), and
            stop.
        state_without_wells: A ``state_without_wells.npz`` to start the full model
            from, instead of initialising it (see
            :func:`_start_from_state_without_wells`).
        save_state_at: Simulated times [s] of the main run at which to save the full
            model state, for a later run to restart from (see :class:`_SaveStateAt`).
        save_state_every_hours: Also save the state at the first time step reached
            after this much wall-clock time since the last save, so that a reset
            loses at most this much (see :class:`_SaveStateEvery`). Passive: the
            time steps are unchanged. None or 0 saves only at ``save_state_at``.
        restart_from: A ``state_<time>s.npz`` saved by an earlier run's
            ``save_state_at``, to start the main run from at that time, skipping the
            initialisation (see :func:`_resume_time_stepping_at` and
            :func:`_start_from_saved_state`).
        freeze_well_upwind_after: Newton iteration of each main-run attempt after
            which the upwind directions in the wells and their interfaces stop being
            updated (see :func:`_freeze_well_upwind`). None updates them as usual.
        record_well_upwind: Write the wells' upwind fluxes after every converged
            main-run attempt to ``well_upwind.jsonl`` (see
            :func:`_record_well_upwind`), for a later run's ``upwind_oracle``.
        upwind_oracle: A ``well_upwind.jsonl`` written by an earlier run; in the
            attempts starting at ``upwind_oracle_starts``, the wells upwind in the
            directions that run converged to (see :func:`_hold_recorded_well_upwind`).
        upwind_oracle_starts: Start times [s] of the attempts the oracle applies to.
        wells_first_starts: Start times [s] of the main-run attempts whose first
            Newton iteration is preceded by a solve of the wells alone, the reservoir
            held (see :func:`_solve_wells_first`). None solves no attempt so.
        cell_size_multiplier: Replace the script's ``cell_size_multiplier``; above 1 is
            coarser. None keeps the script's value.
        strain_rate: Replace the script's ``BOUNDARY_STRAIN_RATE`` [1/year]. None keeps
            the script's value.
        coso_commit: The commit of the Coso repository (:data:`COSO_REPOSITORY`) that
            the run unpacks, in any form git accepts. None takes :data:`COSO_COMMIT`.
            A commit from a colleague's fork must be fetched into the repository first.
        constants: Module-level numeric constants of the runscript to replace, by the
            script's own name (``{"CELL_SIZE_MULTIPLIER": 4.0}``). Added to those set by
            ``cell_size_multiplier`` and ``strain_rate``. The whole right-hand side is
            replaced, so a time is given in seconds (``2 * pp.HOUR`` becomes
            ``7200.0``). A name the script does not assign, at module level, a complete
            expression on a line of its own is an error.
        script_file: Copy the runscript from this file instead of from the pinned commit
            or the Coso working tree, so that a series of runs uses one frozen version.
        zero_rate_initialization: Set the boundary displacement rate to zero while the
            model is initialised. The main run keeps its rate.
        iteration_target: Replace the main run's time-step rule by
            ``ScaledTargetNonlinearIterations`` aiming at this many Newton iterations
            (see :func:`_use_scaled_iteration_target`). None keeps the script's rule.
        chop_well_temperature: Largest change of temperature, in K, that one Newton
            iteration of the main run may make in a well or junction cell (see
            :func:`_chop_well_temperature`). None leaves the increments as they are.
        meshing_arguments: Meshing arguments [m] replacing the script's of the same
            name (e.g. ``{"cell_size_boundary": 1000.0}``); the others are kept. None
            meshes as the script does.
        growth_dt_fraction: Largest λ dt a main-run step may take, for λ the growth
            rate of the wellhead flux of the wells ``growth_wells`` (see
            :class:`~solver_experiments.well_flow_growth.WellFlowGrowthCap`). None
            caps nothing.
        growth_wells: Names of the wells whose flow growth caps dt.
        newton_residual: ``"row_scaled"`` replaces the main run's global residual
            test by a row-scaled test per equation block (see
            :func:`stopping.use_row_scaled_residual`); None keeps the script's.
        newton_residual_rtol: Reduction each block must reach under ``"row_scaled"``.
        newton_residual_atol: Floor, in solution units, under ``"row_scaled"``.
        newton_increment: ``"predicted"`` replaces the main run's absolute increment
            test by the predicted-increment test (see
            :func:`stopping.use_predicted_increment`); None keeps the script's.

    """

    script: str
    linear_solver: str = "as_given"
    cap: bool = False
    stop_after: float | None = None
    mesh_only: bool = False
    steady_state: Path | None = None
    gmres_restart: int | None = None
    stop_at_step_cut: bool = False
    dump_systems_min_dt: float | None = None
    solver_options: dict[str, dict[str, Any]] | None = None
    main_solver_options: dict[str, dict[str, Any]] | None = None
    replay: list[dict[str, Any]] | None = None
    replay_min_dt: float = 0.0
    replay_systems: int = 3
    wells_to_first_fracture: list[str] | None = None
    log_well: str | None = None
    max_failed_attempts: int | None = None
    steps_after_cut: int | None = None
    initialize_without_wells: bool = False
    state_without_wells: Path | None = None
    save_state_at: list[float] | None = None
    save_state_every_hours: float | None = 1.0
    restart_from: Path | None = None
    freeze_well_upwind_after: int | None = None
    record_well_upwind: bool = False
    upwind_oracle: Path | None = None
    upwind_oracle_starts: list[float] | None = None
    wells_first_starts: list[float] | None = None
    chop_well_temperature: float | None = None
    meshing_arguments: dict[str, float] | None = None
    growth_dt_fraction: float | None = None
    growth_wells: list[str] | None = None
    newton_residual: str | None = None
    newton_residual_rtol: float = 1e-6
    newton_residual_atol: float = 1e-10
    newton_increment: str | None = None
    iteration_target: int | None = None
    cell_size_multiplier: float | None = None
    strain_rate: float | None = None
    zero_rate_initialization: bool = False
    script_file: Path | None = None
    coso_commit: str | None = None
    constants: dict[str, float] | None = None


def _commit(variant: Variant) -> str:
    """The commit of the Coso repository that the variant's run unpacks."""
    return variant.coso_commit or COSO_COMMIT


@dataclass
class RunRecord:
    """Everything a run records besides the per-phase metrics files."""

    variant: dict[str, Any]
    coso_commit: str = COSO_COMMIT
    model_size: dict[str, Any] = field(default_factory=dict)
    wells: list[dict[str, Any]] = field(default_factory=list)
    initialization_time: float | None = None
    main_status: str | None = None
    phases_done: list[str] = field(default_factory=list)
    peak_memory_gb: float | None = None
    stop_rule: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


class _MeshOnlyDone(Exception):
    """Raised to leave the script once the prepared model has been inspected."""


class _StoppedAtStepCut(Exception):
    """Raised to leave the script after the first time step that needed a retry."""


class _StopRuleMet(Exception):
    """Raised when a run's stop rule (failed attempts, steps after a cut) is met."""


class _InitializationOnlyDone(Exception):
    """Raised after the well-free initialisation has saved its state."""


class _ReplayDone(Exception):
    """Raised to leave the script once the last system to replay has been solved."""


class _StopAtStepCut(pp.models.model_runner.EarlyStopCriterion):
    """Stop at the first accepted time step that needed more than one attempt.

    Only the time stepper sees the attempts, so this stands in for its telemetry
    recorder and forwards everything to the real one. Stopping raises instead of
    returning a status, since a success status would make the initialisation store
    the state as its steady state.

    Parameters:
        recorder: The time stepper's telemetry recorder.

    """

    def __init__(self, recorder) -> None:
        self.recorder = recorder
        self.last_status = None

    def __getattr__(self, name: str):
        return getattr(self.recorder, name)

    def record_time_step(self, model, status) -> None:
        self.recorder.record_time_step(model, status)
        self.last_status = status

    def simulation_should_stop(self, model):
        status = self.last_status
        if isinstance(status, TimeStepperStatusSuccess) and len(status.attempts) > 1:
            dts = ", ".join(f"{attempt.dt:.3g}" for attempt in status.attempts)
            now = model.time_manager.time
            raise _StoppedAtStepCut(f"time {now:.4g} reached with dt {dts}")
        return pp.models.model_runner.EarlyStopNotRequested()


def _watched(variant: Variant, recorder, criteria: list) -> tuple[Any, list]:
    """The time stepper's recorder and the early-stop criteria for a variant."""
    if not variant.stop_at_step_cut:
        return recorder, criteria
    watch = _StopAtStepCut(recorder)
    return watch, [*criteria, watch]


def run(variant: Variant, directory: Path) -> RunRecord:
    """Run one variant of a runscript in its own directory.

    Parameters:
        variant: The runscript and what to change about it.
        directory: The run's directory; created, and must not exist already, so that
            no output of an earlier run is mixed into this one.

    Returns:
        The run record, also written to ``run.json``.

    """
    tree = _snapshot_coso(directory, variant)
    record = RunRecord(variant=asdict(variant), coso_commit=_commit(variant))
    record.provenance = provenance(
        _case_state(tree, variant), _resumed_from(variant.restart_from)
    )
    if variant.restart_from is not None:
        _resume_time_stepping_at(tree, _restart_point(variant.restart_from))
    if variant.iteration_target is not None:
        _use_scaled_iteration_target(tree, variant.iteration_target)
    _install_hooks(variant, directory, record)
    try:
        _execute(tree / f"{variant.script}.py", directory)
    except (
        _MeshOnlyDone,
        _StoppedAtStepCut,
        _ReplayDone,
        _StopRuleMet,
        _InitializationOnlyDone,
    ):
        pass
    finally:
        # ru_maxrss is in kilobytes on Linux.
        record.peak_memory_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        (directory / "run.json").write_text(
            json.dumps(asdict(record), indent=2, default=_json_default)
        )
    return record


def _snapshot_coso(directory: Path, variant: Variant) -> Path:
    """Extract the pinned Coso tree into the run's directory and return its path.

    A runscript that the pinned commit does not contain yet (a new, uncommitted one) is
    copied from the repository's working tree.

    The script reads its data relative to its own directory and writes its output next
    to itself, so it runs from this private copy and leaves the repository untouched.

    """
    directory.mkdir(parents=True)
    tree = directory / "coso"
    tree.mkdir()
    archive = subprocess.run(
        ["git", "-C", str(COSO_REPOSITORY), "archive", _commit(variant)],
        check=True,
        capture_output=True,
    )
    subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)
    script = tree / f"{variant.script}.py"
    if variant.script_file is not None:
        shutil.copy(variant.script_file, script)
    elif not script.exists():
        shutil.copy(COSO_REPOSITORY / script.name, tree)
    _set_runscript_constants(script, _runscript_constants(variant))
    return tree


def _case_state(tree: Path, variant: Variant) -> dict[str, Any] | None:
    """The Coso state of a run: the pinned commit, and whether its runscript is it.

    The runscript may come from another file, or have constants rewritten, so the
    record carries its hash as the run used it (the copy in the run's ``coso`` tree).
    Constants the variant declares (cell size, strain rate) do not make it dirty; any
    other difference does.

    """
    name = f"{variant.script}.py"
    declared = {} if variant.script_file is not None else _declared_runscript(variant)
    return committed_state(
        COSO_REPOSITORY, _commit(variant), {name: tree / name}, declared_edits=declared
    )


def _declared_runscript(variant: Variant) -> dict[str, bytes]:
    """The pinned runscript with the variant's constants set, by file name."""
    name = f"{variant.script}.py"
    blob = subprocess.run(
        ["git", "-C", str(COSO_REPOSITORY), "show", f"{_commit(variant)}:{name}"],
        capture_output=True,
    )
    if blob.returncode != 0:
        return {}
    with tempfile.TemporaryDirectory() as scratch:
        script = Path(scratch) / name
        script.write_bytes(blob.stdout)
        _set_runscript_constants(script, _runscript_constants(variant))
        return {name: script.read_bytes()}


def _runscript_constants(variant: Variant) -> dict[str, float | None]:
    return {
        "cell_size_multiplier": variant.cell_size_multiplier,
        "BOUNDARY_STRAIN_RATE": variant.strain_rate,
        **(variant.constants or {}),
    }


def _set_runscript_constants(script: Path, values: dict[str, float | None]) -> None:
    """Rewrite module-level numeric constants of the private copy of a runscript.

    The whole right-hand side of the assignment is replaced by the number, whether it
    is a number or an expression on that one line (``2 * pp.HOUR``); a trailing
    comment is kept. Times are therefore given in seconds.

    Parameters:
        script: The runscript in the run's own snapshot.
        values: Constant name to new value; a None value leaves the constant alone.

    Raises:
        ValueError: If a constant to be changed is not assigned, at module level, a
            complete expression on a line of its own (an assignment continued on the
            next line would otherwise be cut), which would mean the change silently
            did not happen or broke the script.

    """
    text = script.read_text()
    for name, value in values.items():
        if value is None:
            continue
        pattern = re.compile(
            rf"^{name} = (?P<rhs>[^#\n]*?)(?P<tail>[ \t]*(#.*)?)$", re.MULTILINE
        )
        match = pattern.search(text)
        if match is None or not _is_complete_expression(match["rhs"]):
            raise ValueError(
                f"{script.name} has no line '{name} = <expression>' on its own."
            )
        text = text[: match.start("rhs")] + repr(value) + text[match.end("rhs") :]
    script.write_text(text)


def _is_complete_expression(source: str) -> bool:
    """Whether ``source`` is a whole Python expression (not cut off mid-way)."""
    try:
        ast.parse(source.strip(), mode="eval")
    except SyntaxError:
        return False
    return bool(source.strip())


def _execute(script: Path, directory: Path) -> None:
    """Execute the runscript as ``__main__``, as ``python <script>`` would.

    The script imports the Coso modules next to it and reads its data through
    ``sys.path[0]``, so its directory goes first on the path. The working directory is
    the run's, since gmsh writes its mesh files there.

    """
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script)]
    os.chdir(directory)
    runpy.run_path(str(script), run_name="__main__")


def _install_hooks(variant: Variant, directory: Path, record: RunRecord) -> None:
    """Replace the initialisation pipeline and the model runner by instrumented ones."""
    original_pipeline = initialization_module.initialization_pipeline
    # The initialisation's phase while the pipeline runs. The pipeline builds its own
    # model runner, which must then pass through: its solver is instrumented already.
    initialization_phase: list[_Phase] = []

    def instrumented_pipeline(model, *args, nonlinear_solver=None, **kwargs):
        if variant.meshing_arguments:
            _override_meshing_arguments(model, variant.meshing_arguments)
        if variant.zero_rate_initialization:
            kwargs["initialization_params"] = {
                **kwargs.get("initialization_params", {}),
                "boundary_displacement_velocity": 0.0,
            }
        if variant.wells_to_first_fracture:
            _end_wells_at_first_fracture(model, variant.wells_to_first_fracture)
        if variant.cap:
            model.params["variable_bounds"] = dict(ADMISSIBILITY_BOUNDS)
        if variant.log_well is not None:
            _install_well_log(
                model, variant.log_well, directory / "well_log.jsonl", record
            )
        _install_stop_rule(model, variant, record)
        if variant.initialize_without_wells:
            _leave_wells_out(model)
            # This process is the initialisation only, so the state it saves is
            # prepared and validated under the initialisation's parameters too, e.g.
            # boundary types that differ from the main run's.
            model.params.update(kwargs.get("initialization_params") or {})
        if variant.state_without_wells is not None:
            _start_from_state_without_wells(model, variant.state_without_wells)
            record.phases_done.append("initialization")
            return model
        if variant.restart_from is not None:
            _start_from_saved_state(model, variant.restart_from)
            record.phases_done.append("initialization")
            return model
        if variant.steady_state is not None:
            kwargs["storage"] = _private_copy(variant.steady_state, directory)
        if variant.mesh_only:
            model.prepare_simulation()
            record.model_size = _model_size(model)
            record.wells = _well_connections(model)
            raise _MeshOnlyDone
        phase = _Phase("initialization", variant, directory, model)
        nonlinear_solver = phase.instrument(nonlinear_solver)
        timers = AssemblyTimers()
        count_capped_dofs(nonlinear_solver, timers)
        initialization_phase.append(phase)
        success, failure_reason = True, None
        t_0 = time.time()
        try:
            initialized = original_pipeline(
                model, *args, nonlinear_solver=nonlinear_solver, **kwargs
            )
            if variant.initialize_without_wells:
                _save_state_without_wells(initialized, directory)
            return initialized
        except Exception as error:
            success, failure_reason = False, f"{type(error).__name__}: {error}"
            raise
        finally:
            initialization_phase.clear()
            timers.run_time = record.initialization_time = time.time() - t_0
            phase.write_metrics(success, failure_reason, timers)
            record.phases_done.append("initialization")
            if success and variant.initialize_without_wells:
                raise _InitializationOnlyDone

    class InstrumentedModelRunner(pp.ModelRunner):
        """Model runner whose nonlinear solver and time stepper are instrumented."""

        def __init__(
            self,
            model,
            params=None,
            time_stepper=None,
            nonlinear_solver=None,
            early_stop_criteria=None,
        ):
            self._phase: _Phase | None = None
            if initialization_phase:
                recorder, criteria = _watched(
                    variant,
                    initialization_phase[0].recorder,
                    list(early_stop_criteria or []),
                )
                super().__init__(
                    model, params, time_stepper, nonlinear_solver, criteria
                )
                self.time_stepper.telemetry = recorder
                return
            self._phase = _Phase("main", variant, directory, model)
            nonlinear_solver = self._phase.instrument(nonlinear_solver)
            assert time_stepper is not None, "The runscripts pass their own stepper."
            recorder, criteria = _watched(
                variant,
                self._phase.recorder,
                [*(early_stop_criteria or []), *_stop_criteria(variant, directory)],
            )
            time_stepper.telemetry = recorder
            self._timers = AssemblyTimers()
            super().__init__(
                model,
                params=params,
                time_stepper=time_stepper,
                nonlinear_solver=nonlinear_solver,
                early_stop_criteria=criteria,
            )
            record.model_size = _model_size(model)
            record.wells = _well_connections(model)
            if variant.freeze_well_upwind_after is not None:
                _freeze_well_upwind(
                    model,
                    variant.freeze_well_upwind_after,
                    directory / "frozen_upwind.jsonl",
                )
            if variant.record_well_upwind:
                _record_well_upwind(model, directory / "well_upwind.jsonl")
            if variant.upwind_oracle is not None:
                _hold_recorded_well_upwind(
                    model,
                    variant.upwind_oracle,
                    variant.upwind_oracle_starts or [],
                    directory / "oracle_upwind.jsonl",
                )
            if variant.wells_first_starts is not None:
                _solve_wells_first(
                    self.solver,
                    model,
                    variant.wells_first_starts,
                    directory / "wells_first.jsonl",
                )
            if variant.chop_well_temperature is not None:
                _chop_well_temperature(
                    self.solver,
                    model,
                    variant.chop_well_temperature,
                    directory / "chopped_temperature.jsonl",
                )
            if variant.growth_dt_fraction is not None:
                cap_dt_by_well_flow_growth(
                    self.time_stepper.scheduler.schedule.intervals,
                    variant.growth_wells or [],
                    variant.growth_dt_fraction,
                    directory / "growth_cap.jsonl",
                )
            if variant.newton_residual == "row_scaled":
                stopping.use_row_scaled_residual(
                    self.solver,
                    model,
                    variant.newton_residual_rtol,
                    variant.newton_residual_atol,
                )
            if variant.newton_increment == "predicted":
                stopping.use_predicted_increment(self.solver)
            instrument_assembly(model, self._timers)
            count_capped_dofs(self.solver, self._timers)

        def run(self):
            if self._phase is None:
                return super().run()
            t_0 = time.time()
            status = super().run()
            self._timers.run_time = time.time() - t_0
            self._timers.extra["simulated_time"] = self.model.time_manager.time
            self._timers.extra["end_time"] = self.model.time_manager.schedule.t_end
            failure = getattr(status, "reason", None)
            record.main_status = type(status).__name__
            self._phase.write_metrics(
                success=failure is None, failure_reason=failure, timers=self._timers
            )
            record.phases_done.append("main")
            return status

    initialization_module.initialization_pipeline = instrumented_pipeline
    pp.ModelRunner = InstrumentedModelRunner  # type: ignore[misc]


def _override_meshing_arguments(model, overrides: dict[str, float]) -> None:
    """Replace some of the script's meshing arguments, before the model is meshed.

    The script's own dictionary is not changed, so a mistake in the overrides cannot
    leak into anything else that holds it.

    """
    model.params["meshing_arguments"] = {
        **model.params["meshing_arguments"],
        **overrides,
    }


def _class_method(model, name: str):
    """The model's method ``name`` as its class defines it now.

    Hooks set on the model instance must not capture the bound method when they are
    installed: the initialisation pipeline swaps the model's class for a simplified
    one while it time steps, and that class overrides some of these methods.

    """
    return getattr(type(model), name).__get__(model)


def _install_stop_rule(model, variant: Variant, record: RunRecord) -> None:
    """Stop the run by ``max_failed_attempts`` or ``steps_after_cut``.

    Counted through the model's own hooks, which see every attempt: a failed attempt
    ends in ``after_nonlinear_failure``, an accepted step in
    ``after_nonlinear_convergence``. Both phases share the model, so the counts run
    over the initialisation and the main run together.

    """
    if variant.max_failed_attempts is None and variant.steps_after_cut is None:
        return
    counts = {"failed": 0, "failed_in_step": 0, "after_cut": None}

    def stop(reason: str) -> None:
        record.stop_rule = reason
        raise _StopRuleMet(reason)

    def count_failure(*args, **kwargs):
        _class_method(model, "after_nonlinear_failure")(*args, **kwargs)
        counts["failed"] += 1
        counts["failed_in_step"] += 1
        limit = variant.max_failed_attempts
        if limit is not None and counts["failed"] >= limit:
            now = model.time_manager.time
            stop(f"{counts['failed']} failed attempts, t = {now:.4g}")

    def count_step(*args, **kwargs):
        _class_method(model, "after_nonlinear_convergence")(*args, **kwargs)
        if counts["after_cut"] is not None:
            counts["after_cut"] += 1
        elif counts["failed_in_step"] > 0:
            counts["after_cut"] = 0
        counts["failed_in_step"] = 0
        limit = variant.steps_after_cut
        if limit is not None and counts["after_cut"] is not None:
            if counts["after_cut"] >= limit:
                now = model.time_manager.time
                stop(f"{limit} steps after the first cut, t = {now:.4g}")

    model.after_nonlinear_failure = count_failure
    model.after_nonlinear_convergence = count_step


def _install_well_log(model, name: str, path: Path, record: RunRecord) -> None:
    """Write one well's state at the start of each step and after every iteration.

    Per record: the phase, time, dt and iteration; the well's cell depths and
    temperatures, its face Darcy fluxes (the sign gives the upwind direction) with
    the face depths; for each of its 0-d junctions, the temperature, the Darcy flux
    on the well-junction interface and the well flux on the junction-fracture
    interface. Fluxes in model units.

    """
    state = {"iteration": 0}
    log = path.open("a")

    def other(intf, grid):
        primary, secondary = model.mdg.interface_to_subdomain_pair(intf)
        return secondary if primary is grid else primary

    def grids():
        # Looked up again whenever the model is prepared anew (a new md-grid), as the
        # pipeline does for the main run after the initialisation.
        if state.get("mdg") is not model.mdg:
            mdg = model.mdg
            well = next(
                sd
                for sd in mdg.subdomains(dim=1)
                if model.is_well_grid(sd)
                and model.parent_well(sd).tags.get("well_name") == name
            )
            junction_interfaces = [
                intf
                for intf in mdg.subdomain_to_interfaces(well)
                if other(intf, well).dim == 0
            ]
            junctions = [other(intf, well) for intf in junction_interfaces]
            fracture_interfaces = [
                [
                    intf
                    for intf in mdg.subdomain_to_interfaces(junction)
                    if other(intf, junction).dim == model.nd - 1
                ]
                for junction in junctions
            ]
            state.update(
                mdg=mdg,
                well=well,
                junctions=junctions,
                junction_interfaces=junction_interfaces,
                fracture_interfaces=fracture_interfaces,
            )
        return state

    def values(operator) -> list[float]:
        return np.atleast_1d(operator.value(model.equation_system)).tolist()

    def write() -> None:
        g = grids()
        well = g["well"]
        junctions = []
        for junction, intf, fracture_intfs in zip(
            g["junctions"], g["junction_interfaces"], g["fracture_interfaces"]
        ):
            junctions.append(
                {
                    "z": float(junction.cell_centers[2, 0]),
                    "T": values(model.temperature([junction]))[0],
                    "well_junction_darcy_flux": values(
                        model.interface_darcy_flux([intf])
                    ),
                    "junction_fracture_well_flux": values(
                        model.well_flux(fracture_intfs)
                    )
                    if fracture_intfs
                    else [],
                }
            )
        phase = "main" if "initialization" in record.phases_done else "initialization"
        entry = {
            "phase": phase,
            "time": model.time_manager.time,
            "dt": model.time_manager.dt,
            "iteration": state["iteration"],
            "cell_z": well.cell_centers[2].tolist(),
            "cell_T": values(model.temperature([well])),
            "face_z": well.face_centers[2].tolist(),
            "face_darcy_flux": values(model.darcy_flux([well])),
            "junctions": junctions,
        }
        log.write(json.dumps(entry) + "\n")
        log.flush()

    def log_step_start(*args, **kwargs):
        _class_method(model, "before_nonlinear_loop")(*args, **kwargs)
        state["iteration"] = 0
        write()

    def log_iteration(*args, **kwargs):
        _class_method(model, "after_nonlinear_iteration")(*args, **kwargs)
        state["iteration"] += 1
        write()

    model.before_nonlinear_loop = log_step_start
    model.after_nonlinear_iteration = log_iteration


STATE_WITHOUT_WELLS = "state_without_wells.npz"


def _leave_wells_out(model) -> None:
    """Give the model an empty well network: no well, junction or well interface.

    The class is patched, not the instance, since the pipeline prepares the model more
    than once. The matrix and fracture meshes do not depend on the wells (the gmsh
    file is identical whatever the wells), so the state found without wells fits a
    full model's matrix and fractures.

    """
    geometry = next(
        (c for c in type(model).__mro__ if "set_well_network" in c.__dict__), None
    )
    if geometry is None:
        raise ValueError("The model has no well network to leave out.")

    def set_well_network(self) -> None:
        self.well_network = pp.WellNetwork3d(domain=self._domain, wells=[])

    geometry.set_well_network = set_well_network


def _grid_signature(grid) -> tuple:
    """A key identifying a grid by its geometry, the same in two models.

    Grid ids and positions in the md-grid differ between a model with wells and one
    without, so grids are matched by dimension, size and cell-centre centroid.

    """
    centers = np.asarray(grid.cell_centers)
    centroid = (
        tuple(np.round(centers.mean(axis=1), 3).tolist()) if grid.num_cells else ()
    )
    return (type(grid).__name__, int(grid.dim), int(grid.num_cells), centroid)


def _signatures(model) -> dict[str, list[tuple]]:
    """Grid signatures by grid type, in the order :class:`ModelStateStorage` uses.

    An interface's signature includes those of its two subdomains, and a boundary
    grid's that of its parent: the two mortar grids of a fracture intersection line
    have the same geometry and differ only in the fracture on their other side.

    """
    mdg = model.mdg
    subdomain = {sd: _grid_signature(sd) for sd in mdg.subdomains()}
    return {
        "sd": list(subdomain.values()),
        "intf": [
            _grid_signature(intf)
            + tuple(subdomain[sd] for sd in mdg.interface_to_subdomain_pair(intf))
            for intf in mdg.interfaces()
        ],
        "bg": [
            _grid_signature(bg) + (subdomain[bg.parent],) for bg in mdg.boundaries()
        ],
    }


def _save_state_without_wells(model, directory: Path) -> None:
    """Save the initialised well-free state with the signature of every grid."""
    arrays = ModelStateStorage(directory / STATE_WITHOUT_WELLS).capture_state(model)
    signatures = json.dumps(_signatures(model))
    np.savez(
        directory / STATE_WITHOUT_WELLS,
        __signatures__=np.array(signatures),
        **arrays,
    )
    logger.info(f"Saved the well-free state to {directory / STATE_WITHOUT_WELLS}.")


def _match_grids(
    saved: dict[str, list], current: dict[str, list]
) -> dict[tuple[str, int], int]:
    """Position of each saved grid among the current ones, by signature.

    Every saved grid must be found. Grids of the same signature (only empty grids,
    e.g. boundaries of points) are matched in order.

    """
    matches: dict[tuple[str, int], int] = {}
    for grid_type, saved_signatures in saved.items():
        available: dict[tuple, list[int]] = {}
        for position, signature in enumerate(current[grid_type]):
            available.setdefault(tuple(_as_tuple(signature)), []).append(position)
        for position, signature in enumerate(saved_signatures):
            candidates = available.get(tuple(_as_tuple(signature)), [])
            if not candidates:
                raise ValueError(f"No grid in the model matches saved {signature}.")
            if len(candidates) > 1 and signature[2] > 0:
                raise ValueError(f"Several grids in the model match {signature}.")
            matches[(grid_type, position)] = candidates.pop(0)
    return matches


def _as_tuple(value):
    return tuple(_as_tuple(v) for v in value) if isinstance(value, list) else value


def _start_from_state_without_wells(model, path: Path) -> None:
    """Prepare the full model and start it from a well-free initialised state.

    The matrix, fracture and intersection state (variables at all iterate and time
    indices, boundary values, reference values) is copied from the saved state; the
    wells, their junctions and their interfaces keep the model's initial condition.
    The resulting state is made the reference state of the main run (see
    :func:`_set_main_run_reference`). The full model is not validated as a steady
    state: with wells added it is not one.

    """
    saved = dict(np.load(path))
    signatures = json.loads(str(saved.pop("__signatures__")))
    times_to_export = model.params.get("times_to_export", None)
    model.params["times_to_export"] = []
    model.prepare_simulation()
    model.params["times_to_export"] = times_to_export

    matches = _match_grids(signatures, _signatures(model))
    grids = ModelStateStorage._get_mdg_data(model)
    for key, array in saved.items():
        grid_type, position, location, name, index = ModelStateStorage._key_to_tuple(
            key
        )
        _, data = grids[grid_type][matches[(grid_type, position)]]
        stored = data.setdefault(location, {})
        if location == pp.REFERENCE_SOLUTIONS:
            stored[name] = array.copy()
        else:
            stored.setdefault(name, {})[index] = array.copy()
    _set_main_run_reference(model)
    model.update_derived_quantities()
    model.save_data_time_step()
    logger.info(
        f"Started from the well-free state {path}: {len(matches)} grids copied, "
        f"wells at their initial condition."
    )


def _set_main_run_reference(model) -> None:
    """Make the copied initialised state the reference state of the main run.

    The variables' reference values become their current values, the wells' initial
    condition included. The boundary values and their references become those of the
    main run's own boundary conditions, the references evaluated at the first data
    time as the initialisation pipeline does, so that the boundary data enter the
    stress only through their change during the main run.

    The reference stress stays the one the initialisation found and saved. Re-deriving
    it here would evaluate the initialisation's boundary data under the main run's
    boundary types, which is wrong next to the boundary when the two differ, e.g.
    lithostatic tractions in the initialisation and displacement in the main run.

    """
    equation_system = model.equation_system
    equation_system.set_variable_values(
        equation_system.get_variable_values(iterate_index=0), reference=True
    )
    time_manager = model.time_manager
    clock = time_manager.time
    time_manager.time = time_manager.time_init + time_manager.dt_init
    model.update_all_boundary_conditions()
    model.set_boundary_reference_values()
    time_manager.time = clock
    model.update_all_boundary_conditions()


def _restart_point(state: Path) -> dict[str, Any]:
    """Time, dt and time index saved beside a state by :class:`_SaveStateAt`."""
    return json.loads(state.with_suffix(".json").read_text())


def _resumed_from(state: Path | None) -> dict[str, Any] | None:
    """Where a resumed run came from: the saved state, its run and its time."""
    if state is None:
        return None
    return resumed_from_state(state, _restart_point(state)["time"])


def _resume_time_stepping_at(tree: Path, restart: dict[str, Any]) -> None:
    """Make the script's main time stepper start at a saved time, with the saved dt.

    The scheduler starts at the first point of its schedule, whatever the model's
    time, so the schedule is cut at the saved time, as Coso's own restart
    (``RESTART_FROM_CRASH`` in ``run_example_3.py``) does.

    A saved time inside an interval (a save by wall-clock time, see
    :class:`_SaveStateEvery`)
    cuts that interval: it then starts at the saved time and ends where it did, and
    keeps the largest step of the whole interval, which is half its length. Cutting
    the largest step with the interval would change the steps taken after the restart.

    """
    sys.path.insert(0, str(tree))
    time_stepping = importlib.import_module("time_stepping")
    build = time_stepping.time_steppers_coso

    def resumed(schedule, *args, is_transition=None, interval_names=None, **kwargs):
        schedule = np.asarray(schedule, dtype=float)
        first, cut_length = _interval_to_resume(schedule, restart["time"])
        cut = schedule[first:]
        if cut_length is not None:
            cut = np.concatenate([[restart["time"]], cut[1:]])
        divisor = kwargs.get("dt_max_divisor", 2.0)
        dt_start = restart["dt"]
        if cut_length is not None:
            # The builder validates against the cut interval's own, smaller dt_max.
            dt_start = min(dt_start, (cut[1] - cut[0]) / divisor)
        time_stepper, initialization_stepper = build(
            cut,
            *args,
            is_transition=None if is_transition is None else is_transition[first:],
            interval_names=None if interval_names is None else interval_names[first:],
            **{**kwargs, "dt_start_first": dt_start},
        )
        if cut_length is not None:
            first_interval = time_stepper.time_manager.schedule.intervals[0]
            first_interval.dt_start = restart["dt"]
            first_interval.dt_max = cut_length / divisor
            time_stepper.time_manager.dt = restart["dt"]
        time_stepper.time_manager.time_index = restart["time_index"]
        return time_stepper, initialization_stepper

    time_stepping.time_steppers_coso = resumed


def _interval_to_resume(
    schedule: np.ndarray, restart_time: float
) -> tuple[int, float | None]:
    """The interval of ``schedule`` a restart at ``restart_time`` starts in.

    Returns its index, and its full length if the restart time lies inside it (None
    if the time is a schedule point, so that the interval is not cut).
    """
    (points,) = np.nonzero(np.isclose(schedule, restart_time, rtol=1e-12, atol=0.0))
    if points.size == 1:
        return int(points[0]), None
    if points.size == 0 and schedule[0] < restart_time < schedule[-1]:
        first = int(np.searchsorted(schedule, restart_time) - 1)
        return first, float(schedule[first + 1] - schedule[first])
    raise ValueError(f"The restart time {restart_time} s is outside the schedule.")


def _use_scaled_iteration_target(tree: Path, target: int) -> None:
    """Let the main time stepper's intervals follow ``ScaledTargetNonlinearIterations``.

    Only the rule after a converged step changes: the retry factor of each interval's
    own constraint is kept, as are the intervals' step bounds and starting steps.

    """
    sys.path.insert(0, str(tree))
    time_stepping = importlib.import_module("time_stepping")
    build = time_stepping.time_steppers_coso

    def with_scaled_target(*args, **kwargs):
        time_stepper, initialization_stepper = build(*args, **kwargs)
        for interval in time_stepper.time_manager.schedule.intervals:
            (shipped,) = interval.constraints
            interval.constraints = [
                pp.time_stepper.ScaledTargetNonlinearIterations(
                    target_iterations=target, retry_factor=shipped.retry_factor
                )
            ]
        return time_stepper, initialization_stepper

    time_stepping.time_steppers_coso = with_scaled_target


def _start_from_saved_state(model, path: Path) -> None:
    """Prepare the model and load a state saved by :class:`_SaveStateAt`.

    The saved state holds the reference values set at the start of the original main
    run, so the reference state is that run's, not the restart's. The restored state
    is exported, as the initialisation pipeline exports its initial state.

    """
    restart = _restart_point(path)
    if not np.isclose(model.time_manager.time, restart["time"], rtol=1e-12, atol=0):
        raise ValueError(
            f"The main time stepper starts at {model.time_manager.time} s, not at the "
            f"restart time {restart['time']} s; the script builds it otherwise than "
            "with time_steppers_coso."
        )
    times_to_export = model.params.get("times_to_export", None)
    model.params["times_to_export"] = []
    model.prepare_simulation()
    model.params["times_to_export"] = times_to_export
    _load_state_after_time_steps(model, path)
    _restore_well_ramp_caches(model)
    model.save_data_time_step()
    logger.info(
        f"Restarted from {path} at t = {restart['time']} s, dt = {restart['dt']} s."
    )


def _load_state_after_time_steps(model, path: Path) -> None:
    """Load a state saved after time steps into a model that has just been prepared.

    The boundary values of the previous time step (index 1) differ between the two:
    a prepared model holds some of them, the saved state the ones a model creates at
    its first time step. These are loaded as saved and not compared. All other values
    must be the same in both, with the same shapes, as the storage requires for
    :meth:`ModelStateStorage.load_state`; reference values are not compared, since a
    model allocates them on demand.

    """
    storage = ModelStateStorage(path)
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    prepared = storage.capture_state(model)

    def compared(key: str) -> bool:
        grid_type, _, location, _, index = ModelStateStorage._key_to_tuple(key)
        previous_boundary_value = (
            grid_type == "bg" and location == pp.TIME_STEP_SOLUTIONS and index == 1
        )
        return location != pp.REFERENCE_SOLUTIONS and not previous_boundary_value

    differing = {key for key in arrays.keys() ^ prepared.keys() if compared(key)}
    if differing:
        raise ValueError(f"The saved state and the model differ by {sorted(differing)}")
    reshaped = [
        key
        for key in arrays.keys() & prepared.keys()
        if arrays[key].shape != prepared[key].shape
    ]
    if reshaped:
        raise ValueError(f"Saved values of another shape: {sorted(reshaped)}.")
    if not all(np.all(np.isfinite(array)) for array in arrays.values()):
        raise ValueError("The saved state has values that are not finite.")
    storage.apply_state(model, arrays)


def _restore_well_ramp_caches(model) -> None:
    """Recompute the wellhead flux and pressure the well ramps start from.

    The script's boundary conditions ramp each well's wellhead flux or pressure from a
    value cached on the model object, refreshed from the converged state after every
    time step outside a ramp (``after_nonlinear_convergence`` in Coso's
    ``boundary_conditions.py``, mirrored here). The saved state does not hold these
    caches; without them the ramps start from hydrostatic pressure and zero flux.
    Recomputing them from the restored state gives the values the original run had,
    since a restart time is a schedule point: either outside every ramp, so the
    caches were refreshed there, or a ramp's end, after which the caches are refreshed
    before they are used.

    """
    if float(model.params.get("well_transition_duration", 0.0)) <= 0.0:
        return
    model._cached_well_top_flux = {}
    model._cached_well_top_pressure = {}
    upwards = np.array([0.0, 0.0, 1.0])
    for sd in model.mdg.subdomains(dim=1):
        if not model.is_well_grid(sd):
            continue
        well = model.parent_well(sd)
        if not (model.is_production_well(well) or model.is_injection_well(well)):
            continue
        face = model._top_face_index(sd)
        if face is None:
            continue
        name = well.tags["well_name"]
        flux = model.darcy_flux([sd]).value(model.equation_system)[face]
        model._cached_well_top_flux[name] = float(
            flux * (sd.face_normals[:, face] @ upwards)
        )
        pressure = model.pressure_trace([sd]).value(model.equation_system)[face]
        model._cached_well_top_pressure[name] = float(pressure)
    logger.info(
        f"Restored the well ramp caches: flux {model._cached_well_top_flux}, "
        f"pressure {model._cached_well_top_pressure}."
    )


def _chop_well_temperature(nonlinear_solver, model, limit: float, path: Path) -> None:
    """Limit how far one Newton iteration moves the temperature in the wells.

    Appleyard-style chopping: each well or junction cell whose temperature increment
    exceeds ``limit`` (in K) in magnitude has it shortened to ``limit``, keeping its
    sign; every other entry of the increment is left as it is. The chop is applied
    before the variable bounds, and counts as capping, so an attempt is not accepted
    on a chopped iteration. Each iteration writes to ``path`` how many cells were
    chopped and the largest temperature change Newton asked for.

    """
    topology = find_well_topology(model)
    if topology is None:
        raise ValueError("The model has no wells whose temperatures could be chopped.")
    equation_system = model.equation_system
    limit_in_model_units = model.units.convert_units(limit, "K")
    temperatures = equation_system.get_variables(
        ["temperature"], topology.wells + topology.junctions
    )
    cap_increment_to_bounds = nonlinear_solver.cap_increment_to_bounds

    def positions_in_increment() -> np.ndarray:
        # The increment follows the global dof order, restricted to active dofs.
        active_dofs = np.sort(
            equation_system.dofs_of(nonlinear_solver.get_active_variables(model))
        )
        return np.searchsorted(active_dofs, equation_system.dofs_of(temperatures))

    def chopped_then_capped(model, increment: np.ndarray) -> np.ndarray:
        positions = positions_in_increment()
        requested = increment[positions]
        chopped = increment.copy()
        chopped[positions] = np.clip(
            requested, -limit_in_model_units, limit_in_model_units
        )
        with path.open("a") as file:
            entry = {
                "time": model.time_manager.time,
                "dt": model.time_manager.dt,
                "chopped": int(
                    np.count_nonzero(np.abs(requested) > limit_in_model_units)
                ),
                "largest": float(np.abs(requested).max(initial=0.0))
                / limit_in_model_units
                * limit,
            }
            file.write(json.dumps(entry) + "\n")
        return cap_increment_to_bounds(model, chopped)

    nonlinear_solver.cap_increment_to_bounds = chopped_then_capped


class _WellUpwindFluxes:
    """The stored fluxes the upwind discretisations of the wells take their signs from.

    The model stores them (``update_flux_values``) at the start of each time-step
    attempt and after every Newton iteration, in the data of every grid, once per
    storage keyword. Those of the well grids and of the interfaces of the wells and
    their junctions are handled here, one array per grid, in a fixed order.

    """

    def __init__(self, model) -> None:
        topology = find_well_topology(model)
        if topology is None:
            raise ValueError("The model has no wells whose upwinding could be held.")
        self._data = [model.mdg.subdomain_data(sd) for sd in topology.wells] + [
            model.mdg.interface_data(intf) for intf in topology.interfaces
        ]
        self._keys = model.darcy_flux_storage_keywords()

    def current(self) -> list[np.ndarray]:
        """A copy of the stored fluxes, one array per grid."""
        # Every keyword stores the same fluxes, so the first one stands for all.
        return [
            grid_data[pp.PARAMETERS][self._keys[0]]["darcy_flux"].copy()
            for grid_data in self._data
        ]

    def hold(self, fluxes: list[np.ndarray]) -> None:
        """Replace the stored fluxes, under every keyword, by the given ones."""
        for grid_data, grid_fluxes in zip(self._data, fluxes, strict=True):
            for key in self._keys:
                grid_data[pp.PARAMETERS][key]["darcy_flux"] = grid_fluxes.copy()

    @staticmethod
    def contradicted(current: list[np.ndarray], held: list[np.ndarray]) -> int:
        """How many of the held fluxes have another sign than the current ones."""
        return sum(
            int(np.count_nonzero(np.sign(c) != np.sign(h)))
            for c, h in zip(current, held, strict=True)
        )


def _count_newton_iterations(model, state: dict[str, int]) -> None:
    """Keep count of the attempts and of the Newton iterations of each.

    ``state["attempt"]`` goes up by one as each attempt starts, in ``before_time_step``,
    which also stores the fluxes the attempt's first assembly upwinds with.
    ``state["iteration"]`` is 0 from there until the first iteration has updated the
    model, and k while the model updates after iteration k.

    """
    state.update(attempt=0, iteration=0)
    before_time_step = model.before_time_step
    after_nonlinear_iteration = model.after_nonlinear_iteration

    def counted_before_time_step() -> None:
        state["attempt"] += 1
        state["iteration"] = 0
        before_time_step()

    def counted_after_nonlinear_iteration(*args, **kwargs) -> None:
        state["iteration"] += 1
        after_nonlinear_iteration(*args, **kwargs)

    model.before_time_step = counted_before_time_step
    model.after_nonlinear_iteration = counted_after_nonlinear_iteration


def _append_json_line(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a") as file:
        file.write(json.dumps(entry) + "\n")


def _freeze_well_upwind(model, after: int, path: Path) -> None:
    """Stop updating the upwind directions in the wells after a Newton iteration.

    Each attempt starts from the directions of its own initial state.
    From iteration ``after`` of an attempt on, the stored fluxes of the wells and of
    their interfaces (:class:`_WellUpwindFluxes`) are held at their values after that
    iteration, so all later iterations of the attempt upwind in the same directions.
    Every other grid upwinds as usual. Each held update writes to ``path`` how many of
    the held directions the current fluxes contradict; a converged attempt that
    contradicts none is a solution with consistent directions.

    """
    fluxes = _WellUpwindFluxes(model)
    state: dict[str, int] = {}
    _count_newton_iterations(model, state)
    held_in: dict[int, list[np.ndarray]] = {}
    update_flux_values = model.update_flux_values

    def held_update_flux_values() -> None:
        update_flux_values()
        if state["iteration"] < after:
            return
        current = fluxes.current()
        if state["attempt"] not in held_in:
            held_in.clear()
            held_in[state["attempt"]] = current
            return
        held = held_in[state["attempt"]]
        fluxes.hold(held)
        _append_json_line(
            path,
            {
                "time": model.time_manager.time,
                "dt": model.time_manager.dt,
                "iteration": state["iteration"],
                "contradicted": fluxes.contradicted(current, held),
                "held": sum(f.size for f in held),
            },
        )

    model.update_flux_values = held_update_flux_values


def _attempt_start(model) -> float:
    """Start time [s] of the attempt in progress; the clock is already at its end."""
    return model.time_manager.time - model.time_manager.dt


def _record_well_upwind(model, path: Path) -> None:
    """After every converged attempt, write the wells' upwind fluxes to ``path``.

    One line per attempt: its start time and dt, and the stored fluxes of the wells
    and their interfaces (:class:`_WellUpwindFluxes`) of the converged state.

    """
    fluxes = _WellUpwindFluxes(model)
    after_nonlinear_convergence = model.after_nonlinear_convergence

    def recorded_after_nonlinear_convergence() -> None:
        after_nonlinear_convergence()
        _append_json_line(
            path,
            {
                "start": _attempt_start(model),
                "dt": model.time_manager.dt,
                "fluxes": [f.tolist() for f in fluxes.current()],
            },
        )

    model.after_nonlinear_convergence = recorded_after_nonlinear_convergence


def _hold_recorded_well_upwind(
    model, record: Path, starts: list[float], path: Path
) -> None:
    """Upwind the wells in the directions of a recorded converged solution.

    In every attempt starting at one of ``starts``, from its first assembly on, the
    stored fluxes of the wells and their interfaces are those an earlier run recorded
    (:func:`_record_well_upwind`) for the first attempt it accepted from the same start
    time. Where that run's attempt at that start failed, this is its accepted retry.
    Each flux update in such an attempt writes to ``path`` how many of the held
    directions the current fluxes contradict.

    """
    entries = [json.loads(line) for line in record.read_text().splitlines()]

    def recorded_at(start: float) -> list[np.ndarray]:
        for entry in entries:
            if np.isclose(entry["start"], start, rtol=0.0, atol=1e-6):
                return [np.asarray(f) for f in entry["fluxes"]]
        raise ValueError(f"{record} has no converged attempt starting at {start} s.")

    held_from = {start: recorded_at(start) for start in starts}
    fluxes = _WellUpwindFluxes(model)
    state: dict[str, int] = {}
    _count_newton_iterations(model, state)
    update_flux_values = model.update_flux_values

    def held_update_flux_values() -> None:
        update_flux_values()
        start = _attempt_start(model)
        held = next(
            (
                fluxes_of_start
                for held_start, fluxes_of_start in held_from.items()
                if np.isclose(held_start, start, rtol=0.0, atol=1e-6)
            ),
            None,
        )
        if held is None:
            return
        current = fluxes.current()
        fluxes.hold(held)
        _append_json_line(
            path,
            {
                "start": start,
                "dt": model.time_manager.dt,
                "iteration": state["iteration"],
                "contradicted": fluxes.contradicted(current, held),
                "held": sum(f.size for f in held),
            },
        )

    model.update_flux_values = held_update_flux_values


WELL_SUBSYSTEM_MAX_ITERATIONS = 30
"""Newton iterations a well subsystem solve may take."""
WELL_SUBSYSTEM_INCREMENT_TOLERANCE = 1e-8
"""Largest increment entry, in model units, at which a well subsystem solve has
converged; the main run's increment tolerance."""
WELL_SUBSYSTEM_RESIDUAL_REDUCTION = 1e-8
"""Reduction of the largest residual entry at which a well subsystem solve has
converged. Needed besides the increment: at near-zero flow, upwind directions can
flip back and forth and keep the increments from vanishing."""


@dataclass
class _WellSubsystem:
    """The rows and columns of the wells, their junctions and the interfaces of both."""

    equations: dict[str, list]
    """Each equation, restricted to the subsystem's grids it is defined on."""
    variables: list[pp.ad.Variable]
    columns: np.ndarray
    """The unknowns' dofs, in the global order; the Jacobian's columns."""

    def linear_system(self, model) -> tuple[Any, np.ndarray]:
        """The subsystem's Jacobian and right-hand side at the current iterate.

        The rows are assembled for all unknowns and the columns picked from them:
        PorePy cannot evaluate a variable restricted to some of its grids.

        """
        rows = model.equation_system.assemble(equations=self.equations)
        return rows.matrix[:, self.columns], rows.rhs


def _well_subsystem(model) -> _WellSubsystem:
    """The well subsystem of a model: everything on its well-topology grids."""
    topology = find_well_topology(model)
    if topology is None:
        raise ValueError("The model has no wells.")
    grids = [*topology.wells, *topology.junctions, *topology.interfaces]
    system = model.equation_system
    equations = {}
    for name, equation in system.equations.items():
        domains = [domain for domain in equation.domains if domain in grids]
        if domains:
            equations[name] = domains
    variables = system.get_variables(grids=grids)
    return _WellSubsystem(equations, variables, np.sort(system.dofs_of(variables)))


def _solve_well_subsystem(
    nonlinear_solver, model, subsystem: _WellSubsystem
) -> tuple[bool, list[dict[str, Any]]]:
    """Solve the well subsystem by Newton's method, every other unknown held.

    The subsystem's Jacobian is solved directly; it has a few hundred unknowns at
    most. Each increment is capped as the main iterations are and applied through
    the model's ``after_nonlinear_iteration``, so derived quantities and upwind
    directions follow as in a full iteration. The solve has converged at an iterate
    whose largest residual entry is at most :data:`WELL_SUBSYSTEM_RESIDUAL_REDUCTION`
    times the initial one, or which the last increment changed by at most
    :data:`WELL_SUBSYSTEM_INCREMENT_TOLERANCE`. It stops there, after
    :data:`WELL_SUBSYSTEM_MAX_ITERATIONS`, or at a non-finite increment, leaving the
    model at its last iterate.

    Returns:
        Whether the solve converged, and one entry per iteration: the largest
        residual entry at the iterate it started from, the largest increment entry,
        the number of capped entries and of well upwind directions it reversed.

    """
    system = model.equation_system
    active_variables = nonlinear_solver.get_active_variables(model)
    # Increments follow the global dof order, restricted to the active dofs; so do
    # the subsystem's columns.
    active_dofs = np.sort(system.dofs_of(active_variables))
    positions = np.searchsorted(active_dofs, subsystem.columns)
    fluxes = _WellUpwindFluxes(model)
    entries: list[dict[str, Any]] = []
    initial_residual: float | None = None
    for iteration in range(WELL_SUBSYSTEM_MAX_ITERATIONS + 1):
        matrix, rhs = subsystem.linear_system(model)
        residual = float(np.max(np.abs(rhs), initial=0.0))
        if initial_residual is None:
            initial_residual = residual
        if residual <= WELL_SUBSYSTEM_RESIDUAL_REDUCTION * initial_residual or (
            entries and entries[-1]["increment"] <= WELL_SUBSYSTEM_INCREMENT_TOLERANCE
        ):
            return True, entries
        if iteration == WELL_SUBSYSTEM_MAX_ITERATIONS:
            break
        solution = spla.spsolve(matrix.tocsc(), rhs)
        if not np.all(np.isfinite(solution)):
            break
        increment = np.zeros(active_dofs.size)
        increment[positions] = solution
        capped = nonlinear_solver.cap_increment_to_bounds(model, increment)
        directions = fluxes.current()
        model.after_nonlinear_iteration(
            nonlinear_increment=capped, updated_variables=active_variables
        )
        entries.append(
            {
                "residual": residual,
                "increment": float(np.max(np.abs(capped), initial=0.0)),
                "capped": int(np.count_nonzero(capped != increment)),
                "reversed": fluxes.contradicted(fluxes.current(), directions),
            }
        )
    return False, entries


def _solve_wells_first(
    nonlinear_solver, model, starts: list[float], path: Path
) -> None:
    """Solve the wells alone before the first Newton iteration of chosen attempts.

    In every attempt starting at one of ``starts``, the well subsystem is solved with
    the reservoir held at the attempt's initial iterate
    (:func:`_solve_well_subsystem`) just before the first full iteration assembles;
    the attempt then goes on from where that solve stopped. Each such solve writes
    to ``path`` the attempt's start and dt, whether it converged, and its iterations.

    """
    subsystem = _well_subsystem(model)
    state = {"first_iteration": False}
    before_time_step = model.before_time_step
    before_nonlinear_iteration = model.before_nonlinear_iteration

    def flagged_before_time_step() -> None:
        state["first_iteration"] = True
        before_time_step()

    def preceded_before_nonlinear_iteration() -> None:
        before_nonlinear_iteration()
        if not state["first_iteration"]:
            return
        state["first_iteration"] = False
        start = _attempt_start(model)
        if not any(np.isclose(s, start, rtol=0.0, atol=1e-6) for s in starts):
            return
        converged, entries = _solve_well_subsystem(nonlinear_solver, model, subsystem)
        _append_json_line(
            path,
            {
                "start": start,
                "dt": model.time_manager.dt,
                "converged": converged,
                "iterations": entries,
            },
        )

    model.before_time_step = flagged_before_time_step
    model.before_nonlinear_iteration = preceded_before_nonlinear_iteration


def _end_wells_at_first_fracture(model, names: list[str]) -> None:
    """End the named wells exactly at their shallowest fracture crossing.

    ``runscript_3``'s geometry trims each well below its deepest crossing, so a well
    crossing several fractures connects them. Ending it at the first crossing leaves it
    touching one fracture only, as in the other runscripts. The geometry class is
    patched, not the model instance: the pipeline prepares the model more than once.

    """
    geometry = next(
        (c for c in type(model).__mro__ if c.__name__ == "TrimmedWellsFaultGeometry"),
        None,
    )
    if geometry is None:
        raise ValueError("Only runscript_3's geometry can end wells at a fracture.")
    trimmed = geometry.set_well_network

    def set_well_network(self) -> None:
        trimmed(self)
        wells = []
        for well in self.well_network.wells:
            if well.tags.get("well_name") in names:
                top, bottom = well.pts[:, 0], well.pts[:, -1]
                crossings = [
                    self._segment_fracture_intersection(top, bottom, fracture.pts)
                    for fracture in self._fractures
                ]
                first = min(t for t in crossings if t is not None)
                pts = np.column_stack([top, top + first * (bottom - top)])
                well = pp.Well(pts, tags=dict(well.tags))
            wells.append(well)
        self.well_network = pp.WellNetwork3d(domain=self._domain, wells=wells)

    geometry.set_well_network = set_well_network


def _private_copy(steady_state: Path, directory: Path) -> ModelStateStorage:
    """Storage for a copy of a saved steady state, private to this run.

    The pipeline deletes a stored state that does not match the model or fails its
    validation, so the original must not be handed to it.

    """
    if not steady_state.is_file():
        raise FileNotFoundError(f"No saved steady state at {steady_state}.")
    copy = directory / "steady_state.npz"
    shutil.copyfile(steady_state, copy)
    return ModelStateStorage(copy)


class _Phase:
    """Instrumentation of one nonlinear solver, the initialisation's or the main one."""

    def __init__(self, name: str, variant: Variant, directory: Path, model) -> None:
        self.name = name
        self.variant = variant
        self.directory = directory
        self.telemetry_path = directory / f"telemetry_{name}.jsonl"
        self.recorder = pp.solvers.NonlinearTelemetryRecorder(
            pp.solvers.TelemetryConfig(
                output_path=self.telemetry_path,
                verbosity=1,
                admissibility_bounds=_bounds_in_model_units(model),
            )
        )
        self.linear_solver: InstrumentedSolver | None = None

    def instrument(self, nonlinear_solver):
        """Swap the linear solver if asked, and wrap it; attach the recorder."""
        delegate = _linear_solver(self.variant, nonlinear_solver, self.name)
        self.linear_solver = InstrumentedSolver(delegate)
        nonlinear_solver.linear_solver = self.linear_solver
        if self.variant.dump_systems_min_dt is not None:
            nonlinear_solver.linear_solver = _SystemDump(
                self.linear_solver,
                self.directory / f"systems_{self.name}",
                self.variant.dump_systems_min_dt,
            )
        if self.variant.replay is not None:
            nonlinear_solver.linear_solver = _Replay(
                nonlinear_solver.linear_solver,
                [
                    _ReplayVariant.build(self.variant, entry)
                    for entry in self.variant.replay
                ],
                self.directory / f"replay_{self.name}.jsonl",
                self.variant.replay_min_dt,
                self.variant.replay_systems,
            )
        nonlinear_solver.telemetry = self.recorder
        return nonlinear_solver

    def write_metrics(
        self, success: bool, failure_reason: str | None, timers: AssemblyTimers | None
    ) -> None:
        """Write this phase's metrics, derived from its telemetry and solve record."""
        assert self.linear_solver is not None
        if timers is not None:
            timers.linear_solve_time = sum(self.linear_solver.record.solve_times)
        metrics = collect_metrics(
            case_id=self.variant.script,
            solver_id=self.directory.name,
            case={"script": self.variant.script, "coso_commit": _commit(self.variant)},
            solver=asdict(self.variant),
            success=success,
            failure_reason=failure_reason,
            timing={} if timers is None else timers.summary(),
            linear_solver=self.linear_solver.record.summary(),
            telemetry_path=self.telemetry_path,
            expensive_iterations=15,
            case_state=_case_state(self.directory / "coso", self.variant),
            resumed_from=_resumed_from(self.variant.restart_from),
        )
        path = self.directory / f"metrics_{self.name}.json"
        path.write_text(
            json.dumps(
                metrics.as_dict(), indent=2, sort_keys=True, default=_json_default
            )
        )


class _SystemDump(pp.solvers.LinearSolverBase):
    """Save the linear systems of a run with their solutions, for offline analysis.

    Each system goes to ``system_NNN.npz`` (matrix, right-hand side, solution, Krylov
    iterations, status, time and dt). The row and column indices of every equation and
    variable on every grid go to ``blocks.npz`` once, keyed ``row|name|dim|id`` and
    ``col|name|dim|id``.

    Parameters:
        delegate: The solver doing the actual work.
        directory: Where to save; created.
        min_dt: Only systems solved at a time step of at least this size are saved.

    """

    def __init__(self, delegate, directory: Path, min_dt: float) -> None:
        self.delegate = delegate
        self.directory = directory
        self.min_dt = min_dt
        self.model = None
        self.count = 0

    def initialize_with_model(self, model) -> None:
        self.model = model
        self.delegate.initialize_with_model(model)

    def solve_linear_system(self, linear_system):
        matrix = linear_system.matrix
        solution, status = self.delegate.solve_linear_system(linear_system)
        dt = self.model.time_manager.dt
        if dt >= self.min_dt:
            self._save(linear_system, matrix, solution, status, dt)
        return solution, status

    def _save(self, linear_system, matrix, solution, status, dt) -> None:
        if self.count == 0:
            self.directory.mkdir()
            np.savez(self.directory / "blocks.npz", **_block_indices(linear_system))
        matrix = matrix.tocsr()
        np.savez(
            self.directory / f"system_{self.count:03d}.npz",
            data=matrix.data,
            indices=matrix.indices,
            indptr=matrix.indptr,
            shape=np.array(matrix.shape),
            rhs=linear_system.rhs,
            solution=solution,
            krylov_iterations=getattr(status, "num_krylov_iters", -1),
            status=type(status).__name__,
            time=self.model.time_manager.time,
            dt=dt,
        )
        self.count += 1


def _block_indices(linear_system) -> dict[str, np.ndarray]:
    """Rows of each equation and columns of each variable, per grid."""
    blocks = {}
    for kind, indexer in (
        ("row", linear_system.equation_indexer),
        ("col", linear_system.variable_indexer),
    ):
        for name, per_grid in indexer.group_by_name().items():
            for grid, indices in per_grid.items():
                blocks[f"{kind}|{name}|{grid.dim}|{grid.id}"] = np.asarray(indices)
    return blocks


@dataclass
class _ReplayVariant:
    """A solver to replay systems with, and the fixed-stress scale it solves under."""

    label: str
    solver: pp.solvers.LinearSolverBase
    fixed_stress_scale: float = 1.0

    @classmethod
    def build(cls, variant: Variant, entry: dict[str, Any]) -> _ReplayVariant:
        if variant.linear_solver not in ("thm_factory", "system_amg"):
            raise ValueError("Replay needs a PETSc solver.")
        changes = _option_changes(variant)
        for key, values in entry.get("solver_options", {}).items():
            changes[key] = {**changes.get(key, {}), **values}
        return cls(
            label=entry["label"],
            solver=_petsc_solver(variant.linear_solver, changes),
            fixed_stress_scale=float(entry.get("fixed_stress_scale", 1.0)),
        )


class _Replay(pp.solvers.LinearSolverBase):
    """Solve some of a run's linear systems with other solver variants as well.

    Each system solved at a time step of at least ``min_dt`` is first solved by every
    variant, each on its own copy, and then by the run's own solver, whose solution the
    run continues with; the trajectory is that of the run's own solver. The variants
    therefore see exactly the systems the run solves, with the model in the state it
    assembled them in. Each solve's outcome is logged and appended to ``path`` as a
    JSON line, together with the size of the fixed-stress term against the pressure
    diagonal. The run stops after ``num_systems`` systems.

    """

    def __init__(
        self,
        delegate,
        variants: list[_ReplayVariant],
        path: Path,
        min_dt: float,
        num_systems: int,
    ) -> None:
        self.delegate = delegate
        self.variants = variants
        self.path = path
        self.min_dt = min_dt
        self.num_systems = num_systems
        self.model = None
        self.replayed = 0

    def initialize_with_model(self, model) -> None:
        self.model = model
        self.delegate.initialize_with_model(model)
        for variant in self.variants:
            variant.solver.initialize_with_model(model)

    def solve_linear_system(self, linear_system):
        if self.model.time_manager.dt < self.min_dt:
            return self.delegate.solve_linear_system(linear_system)
        reference = linear_system.matrix.copy()
        rhs = linear_system.rhs.copy()
        self._write(
            {"fixed_stress": _fixed_stress_against_pressure(self.model, linear_system)}
        )
        for variant in self.variants:
            copy = pp.solvers.LinearSystem(
                reference.copy(),
                rhs.copy(),
                linear_system.equation_indexer,
                linear_system.variable_indexer,
            )
            with _fixed_stress_scaled(variant.fixed_stress_scale):
                outcome = variant.solver.solve_linear_system(copy)
            self._record(variant.label, reference, rhs, *outcome)
        solution, status = self.delegate.solve_linear_system(linear_system)
        self._record("run", reference, rhs, solution, status)
        self.replayed += 1
        if self.replayed == self.num_systems:
            raise _ReplayDone()
        return solution, status

    def _record(self, label, matrix, rhs, solution, status) -> None:
        finite = bool(np.all(np.isfinite(solution)))
        residual = np.linalg.norm(rhs - matrix @ solution) if finite else np.inf
        entry = {
            "system": self.replayed,
            "label": label,
            "time": self.model.time_manager.time,
            "dt": self.model.time_manager.dt,
            "status": type(status).__name__,
            "krylov_iterations": getattr(status, "num_krylov_iters", None),
            "solve_time": getattr(status, "solve_time", None),
            "relative_residual": residual / np.linalg.norm(rhs),
            "backward_error": backward_error(matrix, rhs, solution)
            if finite
            else np.inf,
            "update_inf": float(np.max(np.abs(solution))) if finite else np.inf,
        }
        logger.info("Replay %s", json.dumps(entry, default=_json_default))
        self._write(entry)

    def _write(self, entry: dict[str, Any]) -> None:
        with self.path.open("a") as file:
            file.write(json.dumps(entry, default=_json_default) + "\n")


@contextmanager
def _fixed_stress_scaled(factor: float) -> Iterator[None]:
    """Scale ``pp_solvers``' fixed-stress term, matrix and fractures alike, by a factor.

    The term is assembled when the preconditioner is built, inside the solve, through
    the two module-level functions replaced here.

    """
    import pp_solvers.fixed_stress as fixed_stress

    names = (
        "get_fixed_stress_stabilization_porous_media",
        "get_fixed_stress_stabilization_fractures",
    )
    originals = {name: getattr(fixed_stress, name) for name in names}
    for name, original in originals.items():
        setattr(
            fixed_stress,
            name,
            lambda model, original=original: factor * original(model),
        )
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(fixed_stress, name, original)


def _fixed_stress_against_pressure(model, linear_system) -> dict[str, Any]:
    """Size of the fixed-stress term relative to the mass balance's pressure diagonal.

    Per subdomain dimension (matrix and fractures): the quantiles of the ratio, cell by
    cell, and the fraction of cells where the term vanishes or is negative.

    """
    import pp_solvers.fixed_stress as fixed_stress

    blocks = _block_indices(linear_system)
    terms = {
        model.nd: fixed_stress.get_fixed_stress_stabilization_porous_media,
        model.nd - 1: fixed_stress.get_fixed_stress_stabilization_fractures,
    }
    report = {}
    for dim, term in terms.items():
        grids = model.mdg.subdomains(dim=dim)
        rows = np.concatenate(
            [blocks[f"row|mass_balance_equation|{dim}|{sd.id}"] for sd in grids]
        )
        columns = np.concatenate(
            [blocks[f"col|pressure|{dim}|{sd.id}"] for sd in grids]
        )
        diagonal = np.abs(linear_system.matrix[rows][:, columns].diagonal())
        stabilisation = term(model).diagonal()
        ratio = np.abs(stabilisation) / np.maximum(diagonal, 1e-300)
        report[str(dim)] = {
            "ratio_quantiles_0_10_50_90_100": np.quantile(ratio, [0, 0.1, 0.5, 0.9, 1]),
            "zero_fraction": float(np.mean(stabilisation == 0)),
            "negative_fraction": float(np.mean(stabilisation < 0)),
        }
    return report


def _linear_solver(
    variant: Variant, nonlinear_solver, phase: str = "main"
) -> pp.solvers.LinearSolverBase:
    """The linear solver a variant asks for in a phase (``"initialization"`` or
    ``"main"``); the script's own for ``"as_given"``."""
    choice = variant.linear_solver
    changes = _option_changes(variant, phase)
    if choice == "as_given":
        solver = nonlinear_solver.linear_solver
        if changes:
            # The script's own pp_solvers solver reads its options at every solve, so
            # merging the changes in leaves everything else the script set untouched.
            if not hasattr(solver, "solver_options"):
                raise ValueError(
                    "PETSc options need a PETSc solver, but the script's own is "
                    f"{type(solver).__name__}."
                )
            options = dict(solver.solver_options)
            for key, values in changes.items():
                options[key] = {**options.get(key, {}), **values}
            solver.solver_options = options
        return solver
    if changes and choice not in ("thm_factory", "system_amg"):
        raise ValueError(f"PETSc options need a PETSc solver, not {choice!r}.")
    if choice == "pypardiso":
        return build_linear_solver("pypardiso", False, {}).delegate
    if choice in ("thm_factory", "system_amg"):
        return _petsc_solver(choice, changes)
    raise ValueError(
        f"Unknown linear solver {choice!r}, expected one of {LINEAR_SOLVERS}."
    )


def _petsc_solver(choice: str, changes: dict[str, dict[str, Any]]):
    """One of the scripts' two PETSc solvers, with their options changed as given."""
    # Imported from the script's own tree, so that the factory and the PETSc options
    # are the ones the script uses.
    import pp_solvers
    from nl_params import thm_factory_system_amg
    from solver_configurations import linear_solver_params

    factory = (
        thm_factory_system_amg if choice == "system_amg" else pp_solvers.thm_factory
    )
    options = dict(linear_solver_params)
    for key, values in changes.items():
        options[key] = {**options.get(key, {}), **values}
    return pp_solvers.IterativeLinearSolver(
        configuration_factory=factory, solver_options=options
    )


def _option_changes(variant: Variant, phase: str = "main") -> dict[str, dict[str, Any]]:
    """The PETSc options a variant changes in a phase, per solver key."""
    changes = {
        key: dict(values) for key, values in (variant.solver_options or {}).items()
    }
    if phase == "main":
        for key, values in (variant.main_solver_options or {}).items():
            changes[key] = {**changes.get(key, {}), **values}
    if variant.gmres_restart is not None:
        changes.setdefault("gmres", {})["ksp_gmres_restart"] = variant.gmres_restart
    return changes


class _StopAfter(pp.models.model_runner.EarlyStopCriterion):
    """Stop the main run once the simulated time has passed a given time."""

    def __init__(self, stop_time: float) -> None:
        self.stop_time = stop_time

    def simulation_should_stop(self, model):
        if model.time_manager.time >= self.stop_time:
            return pp.models.model_runner.ModelRunnerStatusSuccess()
        return pp.models.model_runner.EarlyStopNotRequested()


class _SaveStateAt(pp.models.model_runner.EarlyStopCriterion):
    """Save the model state once the main run first reaches a given time; never stop.

    Checked after every time-step attempt. After a failed attempt the model is back at
    its last accepted step, so whatever is saved is an accepted state. The saved
    files, in the run directory, are ``state_<time>s.npz`` (every value in the grids'
    data dictionaries, :class:`ModelStateStorage`) and ``state_<time>s.json`` (time,
    dt and time index, which the arrays do not carry), with the time actually
    reached.

    """

    def __init__(self, save_time: float, directory: Path) -> None:
        self.save_time = save_time
        self.directory = directory
        self.saved = False

    def simulation_should_stop(self, model):
        time_manager = model.time_manager
        # A time given in days need not convert exactly to the schedule point meant.
        reached = time_manager.time >= self.save_time or np.isclose(
            time_manager.time, self.save_time, rtol=1e-12, atol=0.0
        )
        if reached and not self.saved:
            _save_state(model, self.directory, requested_time=self.save_time)
            self.saved = True
        return pp.models.model_runner.EarlyStopNotRequested()


def _save_state(model, directory: Path, requested_time: float | None) -> Path:
    """Write ``state_<time>s.npz`` and its ``.json`` for the model's current time.

    The ``.json`` has ``requested_time`` only for a save asked for by schedule point.
    Both files are written under other names and then renamed, the ``.json`` last: a
    reset in the middle of a save leaves no file that looks like a complete state, and
    a resume looks for the ``.json``. Leftovers of a save that a reset cut short are
    removed first.

    Returns the path of the ``.npz``.
    """
    time_manager = model.time_manager
    stem = directory / f"state_{time_manager.time:.0f}s"
    partial = directory / f"partial_{stem.name}"
    for leftover in directory.glob("partial_state_*"):
        leftover.unlink()
    ModelStateStorage(partial.with_suffix(".npz")).save_state(model)
    saved = {
        "time": time_manager.time,
        "dt": time_manager.dt,
        "time_index": time_manager.time_index,
    }
    if requested_time is not None:
        saved["requested_time"] = requested_time
    partial.with_suffix(".json").write_text(json.dumps(saved))
    for suffix in (".npz", ".json"):
        os.replace(partial.with_suffix(suffix), stem.with_suffix(suffix))
    return stem.with_suffix(".npz")


class _SaveStateEvery(pp.models.model_runner.EarlyStopCriterion):
    """Save the model state whenever a wall-clock interval has passed; never stop.

    A reset of the machine then costs at most this interval of work. Like
    :class:`_SaveStateAt` it is checked after every time-step attempt and saves
    whatever accepted step the model is at, so the time steps are not changed.

    Only the latest such save is kept, so that the disk use stays bounded. A state that
    exists already, at the same time, is left alone: that is a scheduled save, which
    must stay.

    """

    def __init__(
        self, interval_seconds: float, directory: Path, clock=time.monotonic
    ) -> None:
        self.interval_seconds = interval_seconds
        self.directory = directory
        self.clock = clock
        self.last_save = clock()
        self.previous: Path | None = None

    def simulation_should_stop(self, model):
        if self.clock() - self.last_save >= self.interval_seconds:
            self.last_save = self.clock()
            if not self._already_saved(model.time_manager.time):
                saved = _save_state(model, self.directory, requested_time=None)
                self._delete_previous()
                self.previous = saved
        return pp.models.model_runner.EarlyStopNotRequested()

    def _already_saved(self, time_reached: float) -> bool:
        stem = self.directory / f"state_{time_reached:.0f}s"
        return stem.with_suffix(".json").exists()

    def _delete_previous(self) -> None:
        if self.previous is not None:
            self.previous.unlink(missing_ok=True)
            self.previous.with_suffix(".json").unlink(missing_ok=True)


def _stop_criteria(variant: Variant, directory: Path) -> list:
    criteria: list = [
        _SaveStateAt(save_time, directory) for save_time in variant.save_state_at or []
    ]
    if variant.save_state_every_hours:
        criteria.append(
            _SaveStateEvery(variant.save_state_every_hours * 3600.0, directory)
        )
    if variant.stop_after is not None:
        criteria.append(_StopAfter(variant.stop_after))
    return criteria


def _bounds_in_model_units(model) -> dict[str, tuple[float, float]]:
    """:data:`ADMISSIBILITY_BOUNDS` in model units, from the units the script passes.

    The model is not prepared yet when the initialisation starts, so the conversion
    uses the units in its parameters rather than its variables' tags.

    """
    units = model.params["units"]
    si_units = {"pressure": "Pa", "temperature": "K"}
    return {
        name: (
            units.convert_units(lower, si_units[name]),
            units.convert_units(upper, si_units[name]),
        )
        for name, (lower, upper) in ADMISSIBILITY_BOUNDS.items()
    }


def _model_size(model) -> dict[str, Any]:
    """Cells per dimension, mortar cells and dofs of the prepared model."""
    mdg = model.mdg
    return {
        "num_dofs": int(model.equation_system.num_dofs()),
        "num_cells_by_dimension": {
            str(dim): int(sum(sd.num_cells for sd in mdg.subdomains(dim=dim)))
            for dim in range(mdg.dim_max(), -1, -1)
        },
        "num_subdomains_by_dimension": {
            str(dim): len(mdg.subdomains(dim=dim))
            for dim in range(mdg.dim_max(), -1, -1)
        },
        "num_mortar_cells": int(sum(intf.num_cells for intf in mdg.interfaces())),
    }


def _well_connections(model) -> list[dict[str, Any]]:
    """For each well grid: its depth range and the subdomains it is coupled to.

    A well that extends below its deepest coupling to a fracture has a dangling end;
    comparing ``z_min`` with the deepest coupling's depth shows whether it has one.

    """
    mdg = model.mdg
    wells = []
    for sd in mdg.subdomains(dim=1):
        if not model.is_well_grid(sd):
            continue
        couplings = []
        for intf in mdg.subdomain_to_interfaces(sd):
            primary, secondary = mdg.interface_to_subdomain_pair(intf)
            other = secondary if primary is sd else primary
            couplings.append(
                {
                    "other_dim": int(other.dim),
                    "other_is_well": bool(model.is_well_grid(other))
                    if other.dim == 1
                    else False,
                    "mortar_cells": int(intf.num_cells),
                    "z_min": float(intf.cell_centers[2].min()),
                    "z_max": float(intf.cell_centers[2].max()),
                }
            )
        wells.append(
            {
                "well_name": model.parent_well(sd).tags.get("well_name"),
                "num_cells": int(sd.num_cells),
                "z_min": float(sd.nodes[2].min()),
                "z_max": float(sd.nodes[2].max()),
                "couplings": couplings,
            }
        )
    return wells


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable.")


def _parse_arguments() -> tuple[Variant, Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "script",
        choices=[
            "runscript_1",
            "runscript_2",
            "runscript_3",
            "runscript_4",
            "runscript_4_standalone",
        ],
    )
    parser.add_argument(
        "--coso-commit",
        help="Commit of the Coso repository to unpack (default: the case's pin).",
    )
    parser.add_argument(
        "--set",
        dest="constants",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Replace a module-level numeric constant of the runscript, by its own "
        "name (repeatable), e.g. --set CELL_SIZE_MULTIPLIER=4. The whole one-line "
        "right-hand side is replaced, so times are in seconds: "
        "--set TRANSITION_DURATION=1800.",
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--linear-solver", choices=LINEAR_SOLVERS, default="as_given")
    parser.add_argument("--cap", action="store_true")
    parser.add_argument("--stop-after-days", type=float)
    parser.add_argument("--mesh-only", action="store_true")
    parser.add_argument("--steady-state", type=Path)
    parser.add_argument("--gmres-restart", type=int)
    parser.add_argument("--stop-at-step-cut", action="store_true")
    parser.add_argument("--dump-systems-min-dt", type=float)
    parser.add_argument("--solver-options", type=json.loads)
    parser.add_argument(
        "--main-solver-options",
        type=json.loads,
        help="PETSc options as --solver-options, for the main run only.",
    )
    parser.add_argument("--replay", type=json.loads)
    parser.add_argument("--replay-min-dt", type=float, default=0.0)
    parser.add_argument("--replay-systems", type=int, default=3)
    parser.add_argument("--wells-to-first-fracture", action="append")
    parser.add_argument("--log-well")
    parser.add_argument("--max-failed-attempts", type=int)
    parser.add_argument("--steps-after-cut", type=int)
    parser.add_argument("--initialize-without-wells", action="store_true")
    parser.add_argument("--state-without-wells", type=Path)
    parser.add_argument("--save-state-at-days", type=float, nargs="+")
    parser.add_argument(
        "--save-state-every-hours",
        type=float,
        default=Variant.save_state_every_hours,
        help="Also save the state after this much wall-clock time since the last save "
        "(default %(default)s h; 0 saves only at --save-state-at-days).",
    )
    parser.add_argument("--restart-from", type=Path)
    parser.add_argument("--freeze-well-upwind-after", type=int)
    parser.add_argument("--record-well-upwind", action="store_true")
    parser.add_argument("--upwind-oracle", type=Path)
    parser.add_argument(
        "--upwind-oracle-starts",
        type=float,
        nargs="+",
        help="Start times of the attempts the oracle applies to, in s.",
    )
    parser.add_argument(
        "--wells-first-starts",
        type=float,
        nargs="+",
        help="Start times of the attempts to solve the wells alone first, in s.",
    )
    parser.add_argument("--iteration-target", type=int)
    parser.add_argument("--cell-size-multiplier", type=float)
    parser.add_argument("--strain-rate", type=float)
    parser.add_argument("--zero-rate-initialization", action="store_true")
    parser.add_argument("--script-file", type=Path)
    parser.add_argument("--chop-well-temperature", type=float)
    parser.add_argument(
        "--meshing-arguments",
        type=json.loads,
        help="JSON object of meshing arguments, in m.",
    )
    parser.add_argument(
        "--growth-dt-fraction",
        type=float,
        help="Largest lambda*dt of a step, lambda the growth rate of --growth-wells.",
    )
    parser.add_argument("--growth-wells", nargs="+")
    parser.add_argument(
        "--newton-residual",
        choices=["row_scaled"],
        help="Main-run residual test: row-scaled, per equation block.",
    )
    parser.add_argument("--newton-residual-rtol", type=float, default=1e-6)
    parser.add_argument("--newton-residual-atol", type=float, default=1e-10)
    parser.add_argument(
        "--newton-increment",
        choices=["predicted"],
        help="Main-run increment test: stop on the predicted remaining change.",
    )
    arguments = parser.parse_args()
    if arguments.growth_dt_fraction is not None and not arguments.growth_wells:
        parser.error("--growth-dt-fraction needs --growth-wells.")
    constants: dict[str, float] = {}
    for assignment in arguments.constants:
        name, separator, value = assignment.partition("=")
        try:
            if not separator or not name.isidentifier():
                raise ValueError
            # An integer constant (a count) must stay one when it is written back.
            constants[name] = (
                int(value) if value.lstrip("+-").isdigit() else float(value)
            )
        except ValueError:
            parser.error(f"--set expects NAME=<number>, got '{assignment}'.")
    variant = Variant(
        script=arguments.script,
        linear_solver=arguments.linear_solver,
        cap=arguments.cap,
        stop_after=None
        if arguments.stop_after_days is None
        else arguments.stop_after_days * pp.DAY,
        mesh_only=arguments.mesh_only,
        steady_state=None
        if arguments.steady_state is None
        else arguments.steady_state.resolve(),
        gmres_restart=arguments.gmres_restart,
        stop_at_step_cut=arguments.stop_at_step_cut,
        dump_systems_min_dt=arguments.dump_systems_min_dt,
        solver_options=arguments.solver_options,
        main_solver_options=arguments.main_solver_options,
        replay=arguments.replay,
        replay_min_dt=arguments.replay_min_dt,
        replay_systems=arguments.replay_systems,
        wells_to_first_fracture=arguments.wells_to_first_fracture,
        log_well=arguments.log_well,
        max_failed_attempts=arguments.max_failed_attempts,
        steps_after_cut=arguments.steps_after_cut,
        initialize_without_wells=arguments.initialize_without_wells,
        state_without_wells=None
        if arguments.state_without_wells is None
        else arguments.state_without_wells.resolve(),
        save_state_at=None
        if arguments.save_state_at_days is None
        else [days * pp.DAY for days in arguments.save_state_at_days],
        save_state_every_hours=arguments.save_state_every_hours,
        restart_from=None
        if arguments.restart_from is None
        else arguments.restart_from.resolve(),
        freeze_well_upwind_after=arguments.freeze_well_upwind_after,
        record_well_upwind=arguments.record_well_upwind,
        upwind_oracle=None
        if arguments.upwind_oracle is None
        else arguments.upwind_oracle.resolve(),
        upwind_oracle_starts=arguments.upwind_oracle_starts,
        wells_first_starts=arguments.wells_first_starts,
        chop_well_temperature=arguments.chop_well_temperature,
        meshing_arguments=None
        if arguments.meshing_arguments is None
        else {
            name: float(value) for name, value in arguments.meshing_arguments.items()
        },
        growth_dt_fraction=arguments.growth_dt_fraction,
        growth_wells=arguments.growth_wells,
        newton_residual=arguments.newton_residual,
        newton_residual_rtol=arguments.newton_residual_rtol,
        newton_residual_atol=arguments.newton_residual_atol,
        newton_increment=arguments.newton_increment,
        iteration_target=arguments.iteration_target,
        cell_size_multiplier=arguments.cell_size_multiplier,
        strain_rate=arguments.strain_rate,
        zero_rate_initialization=arguments.zero_rate_initialization,
        script_file=arguments.script_file,
        coso_commit=arguments.coso_commit,
        constants=constants or None,
    )
    return variant, arguments.directory.resolve()


if __name__ == "__main__":
    variant, directory = _parse_arguments()
    run(variant, directory)
