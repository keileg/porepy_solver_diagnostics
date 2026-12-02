"""Run one case, given as command-line overrides of the shipped configuration.

Example:
    python scripts/run_case.py --injection-temperature 280 --schedule-length 3

"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from solver_experiments import CaseSpec, SolverSpec, run_case

RESULTS = Path(__file__).resolve().parents[1] / "results"


def parse_arguments() -> argparse.Namespace:
    """Define the case and solver overrides available from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--injection-temperature", type=float)
    parser.add_argument("--injection-pressure-scale", type=float)
    parser.add_argument("--lithostatic-multipliers", type=float, nargs=3)
    parser.add_argument("--dilation-angle", type=float)
    parser.add_argument("--friction-coefficient", type=float)
    parser.add_argument("--cell-size", type=float)
    parser.add_argument("--cell-size-fracture", type=float)
    parser.add_argument("--cell-size-well", type=float)
    parser.add_argument("--schedule-length", type=int)
    parser.add_argument("--end-time-fraction", type=float)
    parser.add_argument("--injection-ramp-steps", type=int)
    parser.add_argument("--well-drive-scale", type=float)
    parser.add_argument("--thermal-gradient", type=float, help="In K/m.")
    parser.add_argument("--fluid-thermal-expansion", type=float, help="In 1/K.")
    parser.add_argument(
        "--injection-duration", type=float, help="From the well opening, in seconds."
    )
    parser.add_argument("--linear-backend")
    parser.add_argument("--row-equilibration", action="store_true")
    parser.add_argument("--nonlinear-solver")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--dt-min", type=float)
    parser.add_argument("--opening-step", type=float)
    parser.add_argument(
        "--growth-dt-fraction",
        type=float,
        help="Largest lambda*dt of a step, lambda the growth rate of --growth-wells.",
    )
    parser.add_argument("--growth-wells", nargs="+")
    parser.add_argument("--capture-window", type=float, nargs=2)
    parser.add_argument("--telemetry-verbosity", type=int)
    parser.add_argument("--divergence-atol", type=float)
    parser.add_argument("--increment-atol", type=float)
    parser.add_argument("--darcy-flux-discretization")
    parser.add_argument("--differentiable-darcy", action="store_true")
    parser.add_argument("--cap-to-bounds", action="store_true")
    parser.add_argument(
        "--restart-from",
        type=Path,
        help="Results directory of an earlier run to resume from, instead of starting "
        "from the initial condition.",
    )
    parser.add_argument(
        "--save-state-at",
        type=float,
        nargs="+",
        default=(),
        help="Simulation times [s] at which to save the full model state.",
    )
    parser.add_argument(
        "--restart-state",
        type=Path,
        help="A state_<time>s.npz saved by --save-state-at in a run of the same case, "
        "to start from.",
    )
    parser.add_argument(
        "--initial-iterate",
        type=Path,
        help="A state_<time>s.npz of the same case whose solution starts the Newton "
        "iteration of the first time step.",
    )
    parser.add_argument(
        "--initial-iterate-scope",
        choices=("all", "wells"),
        default="all",
        help="Take the saved solution for all variables, or for the wells only.",
    )
    parser.add_argument("--results", type=Path, default=RESULTS)
    return parser.parse_args()


def build_specs(arguments: argparse.Namespace) -> tuple[CaseSpec, SolverSpec]:
    """Build the case and solver specs from the given overrides."""
    # Identity, not equality: a zero is a value, though `0.0 == False`.
    given = {
        name: value
        for name, value in vars(arguments).items()
        if value is not None and value is not False
    }
    for run_option in (
        "restart_from",
        "save_state_at",
        "restart_state",
        "initial_iterate",
        "initial_iterate_scope",
    ):
        given.pop(run_option, None)
    case_fields = set(CaseSpec.__dataclass_fields__)
    solver_fields = set(SolverSpec.__dataclass_fields__)
    case_arguments = {
        name: tuple(value) if name == "lithostatic_multipliers" else value
        for name, value in given.items()
        if name in case_fields
    }
    solver_arguments = {
        name: tuple(value) if name in ("capture_window", "growth_wells") else value
        for name, value in given.items()
        if name in solver_fields
    }
    return CaseSpec(**case_arguments), SolverSpec(**solver_arguments)


def main() -> None:
    """Run one case and print its outcome."""
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    arguments = parse_arguments()
    case, solver = build_specs(arguments)
    # One level per id: joined, the two exceed the file-name limit of 255 bytes once a
    # handful of parameters differ from the shipped ones.
    solver_name = solver.solver_id
    if arguments.restart_from is not None or arguments.restart_state is not None:
        solver_name += "__restarted"
    if arguments.initial_iterate is not None:
        solver_name += f"__initial_iterate_{arguments.initial_iterate_scope}"
    directory = arguments.results / case.case_id / solver_name
    metrics = run_case(
        case,
        solver,
        directory,
        restart_from=arguments.restart_from,
        save_state_at=arguments.save_state_at,
        restart_state=arguments.restart_state,
        initial_iterate=arguments.initial_iterate,
        initial_iterate_scope=arguments.initial_iterate_scope,
    )
    print(
        f"{case.case_id} / {solver.solver_id}: "
        f"{'success' if metrics.success else 'FAILED'} "
        f"in {metrics.timing['run_time']:.0f} s "
        f"({metrics.time_steps.get('num_accepted', 0)} steps, "
        f"{metrics.iterations.get('total', 0)} iterations)"
    )
    if not metrics.success:
        print(f"  reason: {metrics.failure_reason}")


if __name__ == "__main__":
    main()
