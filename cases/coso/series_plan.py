"""Write the supervisor plan for the Coso grid-and-strain-rate series.

Usage:
    python cases/coso/series_plan.py [--folder results/coso/series]

For each grid, from the coarsest, one well-free initialisation (boundary rate zero),
then the main runs at each of that grid's strain rates. Runs share the initial state of
their grid. Every run saves its state at the shut-in and production-ramp starts of both
years, so that the supervisor can resume a crashed run instead of starting it again.

"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPOSITORY = Path("/workdir/solver_experiments")
COSO = Path("/workdir/Coso")
POREPY_WORKTREE = "/workdir/porepy-coso-dt"
DAY = 24 * 3600
X_EXTENT = 5722.9
"""Extent [m] of the domain in x, so that a rate in cm/year can be given as a strain."""
LOW_RATE = 1.0e-6
"""Strain rate [1/year] of the script. Over `X_EXTENT` it is 5.7 mm/year."""
HIGH_RATE = 0.02 / X_EXTENT
"""Strain rate [1/year] that is 2 cm/year of boundary displacement."""
SAVE_STATE_DAYS = [2 - 2 / 24, 362, 365 - 2 / 24, 727, 730 - 2 / 24]
"""Production-ramp starts (2 h before the end of each shut-in) and shut-in starts."""

# (cell size multiplier, strain rates, wall-time budget [h] for one two-year run)
GRIDS = [
    (4.0, [("1e-6", LOW_RATE), ("2cm", HIGH_RATE)], 10),
    (2.83, [("1e-6", LOW_RATE), ("2cm", HIGH_RATE)], 14),
    (2.0, [("1e-6", LOW_RATE)], 20),
    (1.41, [("1e-6", LOW_RATE)], 30),
]
COMMON = [
    "--linear-solver",
    "thm_factory",
    "--gmres-restart",
    "400",
    "--cap",
    "--iteration-target",
    "6",
]


def driver_command(*options: str) -> list[str]:
    return [
        "scripts/campaign_env.sh",
        "python",
        "cases/coso/driver.py",
        "runscript_4",
        "{run_dir}",
        *COMMON,
        *options,
    ]


def make_plan(folder: Path, frozen_script: Path) -> dict:
    jobs = []
    for multiplier, rates, budget_hours in GRIDS:
        grid = ["--cell-size-multiplier", str(multiplier), "--script-file"]
        grid.append(str(frozen_script))
        init_dir = f"{folder}/m{multiplier}_init"
        initial_state = f"{{run_dir_of:init_m{multiplier}}}/state_without_wells.npz"
        jobs.append(
            {
                "name": f"init_m{multiplier}",
                "cmd": driver_command(
                    *grid, "--initialize-without-wells", "--zero-rate-initialization"
                ),
                "run_dir": init_dir,
                "log": "{run_dir}.log",
                "expect_files": ["state_without_wells.npz"],
                "budget_seconds": 6 * 3600,
            }
        )
        for label, rate in rates:
            save = ["--save-state-at-days", *[repr(d) for d in SAVE_STATE_DAYS]]
            main = [*grid, "--strain-rate", repr(rate), *save]
            jobs.append(
                {
                    "name": f"m{multiplier}_rate{label}",
                    "cmd": driver_command(
                        "--state-without-wells", initial_state, *main
                    ),
                    "retry_cmd": driver_command(
                        "--restart-from", "{checkpoint}", *main
                    ),
                    "checkpoint_glob": "{run_dir}/state_*s.npz",
                    "run_dir": f"{folder}/m{multiplier}_rate{label}",
                    "log": "{run_dir}.log",
                    "depends": [f"init_m{multiplier}"],
                    "expect_json": {
                        "file": "run.json",
                        "key": "main_status",
                        "value": "ModelRunnerStatusSuccess",
                    },
                    "budget_seconds": budget_hours * 3600,
                }
            )
    return {
        "wait_for_pattern": "cases/coso/driver.py",
        "min_available_gb": 5,
        "jobs": [
            {
                "cwd": str(REPOSITORY),
                "env": {"POREPY_WORKTREE": POREPY_WORKTREE},
                "stall_seconds": 2700,
                **job,
            }
            for job in jobs
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default="results/coso/series")
    folder = Path(parser.parse_args().folder)
    (REPOSITORY / folder).mkdir(parents=True, exist_ok=True)
    frozen_script = REPOSITORY / folder / "runscript_4.py"
    shutil.copy(COSO / "runscript_4.py", frozen_script)
    plan = make_plan(folder, frozen_script)
    (REPOSITORY / folder / "plan.json").write_text(json.dumps(plan, indent=2))
    for job in plan["jobs"]:
        print(job["name"], " ".join(job["cmd"][3:]))


if __name__ == "__main__":
    main()
