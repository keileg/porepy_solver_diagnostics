"""Regenerate the captured linear systems of the three L1 runs that were deleted.

Usage: regenerate_systems.py dive|inc-100m|inc-10m [--results DIR] [--print]

The systems are written again by restarting the run from its saved opening state
(``state_236520000s.npz``, kept) with the run's settings and the capture window
(236520000, 236574000] s, the first 15 h after the opening. The restart reproduces
the original run bit for bit, so the systems are the original ones (checked against
the originals before they were deleted: all 83 arrays-identical). The run takes about 40 minutes, single
thread, about 1 GB of memory.

  dive       isotropic stress, friction 1.0, first step 15 h, telemetry verbosity 2
             (the 15 h dive; 65 systems, 1.9 GB)
  inc-100m   the same with increment tolerance 1e-5 (the 9 first-iteration systems that
             were kept are among the 71 of the window, 2 GB)
  inc-10m    as inc-100m with 10 m well cells (the 9 kept among 78, 2.3 GB)

The new run directory (printed) holds ``linear_systems/`` and the restarted run's
``telemetry.jsonl``; give it to the scripts of this directory as the run output
directory. ``--print`` shows the command and does not run it.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2]
OPENING_STATE = "state_236520000s.npz"
CAPTURE_WINDOW = ("236520000", "236574000")
COMMON = [
    "--lithostatic-multipliers", "1", "1", "1",
    "--friction-coefficient", "1.0",
    "--linear-backend", "superlu",
    "--nonlinear-solver", "newton",
    "--dt-min", "1.0",
    "--darcy-flux-discretization", "tpfa",
    "--differentiable-darcy",
    "--cap-to-bounds",
    "--opening-step", "54000",
]  # fmt: skip
SETS = {
    "dive": {
        "state_glob": "l1/saved_states/*/" + OPENING_STATE,
        "options": ["--telemetry-verbosity", "2"],
    },
    "inc-100m": {
        "state_glob": "l1/lithostatic_multipliers=(1.0, 1.0, 1.0)_friction_coefficient=1.0"
        "__linear_backend=superlu_nonlinear_solver=newton_dt_min=1.0_increment_atol=1e-05_"
        "darcy_flux_discretization=tpfa_differentiable_darcy=True_cap_to_bounds=True_"
        "opening_step=54000.0/" + OPENING_STATE,
        "options": ["--increment-atol", "1e-5"],
    },
    "inc-10m": {
        "state_glob": "l1/lithostatic_multipliers=(1.0, 1.0, 1.0)_friction_coefficient=1.0"
        "_cell_size_well=10.0/*/" + OPENING_STATE,
        "options": ["--increment-atol", "1e-5", "--cell-size-well", "10.0"],
    },
}


def saved_state(results: Path, name: str) -> Path:
    """The kept opening state of the run ``name``; exactly one must match."""
    found = sorted(results.glob(SETS[name]["state_glob"]))
    if len(found) != 1:
        sys.exit(f"expected one {OPENING_STATE} for {name} under {results}: {found}")
    return found[0]


def command(results: Path, name: str, output: Path) -> list[str]:
    return [
        str(HARNESS / "scripts" / "campaign_env.sh"),
        "python3", str(HARNESS / "scripts" / "run_case.py"),
        *COMMON,
        *SETS[name]["options"],
        "--capture-window", *CAPTURE_WINDOW,
        "--restart-state", str(saved_state(results, name)),
        "--results", str(output),
    ]  # fmt: skip


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", choices=sorted(SETS))
    parser.add_argument("--results", type=Path, default=HARNESS / "results")
    parser.add_argument("--print", action="store_true", dest="only_print")
    options = parser.parse_args(arguments)
    output = options.results / "regenerated" / options.name
    cmd = command(options.results, options.name, output)
    print(shlex.join(cmd))
    if options.only_print:
        return 0
    finished = subprocess.run(cmd)
    if finished.returncode == 0:
        for directory in output.glob("*/*"):
            print(f"run output directory: {directory}")
    return finished.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
