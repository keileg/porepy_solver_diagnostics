"""Write a supervisor plan for main runs of the slip-tendency investigation.

Usage: python make_plan.py [--multiplier M] [--budget-h H] <plan name> <init run dir> <script file> <job name> <rate> [...]

Every job starts from the initialised well-free state of <init run dir>, runs two
years on grid multiplier 4 with the series' solver settings, saves its state at the
production-ramp and shut-in starts, and is retried once from its latest saved state.
The plan does not wait for other driver processes (several coarse runs fit in memory),
only for 5 GB of free memory.
"""

import json
import sys
from pathlib import Path

HERE = Path("/workdir/solver_experiments/results/coso/slip_investigation")
SAVE_DAYS = [str(d) for d in [2 - 2 / 24, 362, 365 - 2 / 24, 727, 730 - 2 / 24]]
args = sys.argv[1:]
multiplier, budget_h = "4.0", 10.0
while args[0].startswith("--"):
    flag, value, args = args[0], args[1], args[2:]
    if flag == "--multiplier":
        multiplier = value
    elif flag == "--budget-h":
        budget_h = float(value)
    else:
        raise ValueError(flag)
COMMON = [
    "--linear-solver",
    "thm_factory",
    "--gmres-restart",
    "400",
    "--cap",
    "--iteration-target",
    "6",
    "--cell-size-multiplier",
    multiplier,
]

plan_name, init_dir, script = args[0], args[1], args[2]
pairs = list(zip(args[3::2], args[4::2]))
folder = HERE / plan_name
folder.mkdir(parents=True, exist_ok=True)


def cmd(*options):
    return [
        "scripts/campaign_env.sh",
        "python",
        "cases/coso/driver.py",
        "runscript_4",
        "{run_dir}",
        *COMMON,
        "--script-file",
        script,
        *options,
    ]


jobs = []
for name, rate in pairs:
    tail = ["--strain-rate", rate, "--save-state-at-days", *SAVE_DAYS]
    jobs.append(
        {
            "name": name,
            "cwd": "/workdir/solver_experiments",
            "env": {"POREPY_WORKTREE": "/workdir/porepy-coso-dt"},
            "run_dir": str((folder / name).relative_to("/workdir/solver_experiments")),
            "log": "{run_dir}.log",
            "cmd": cmd(
                "--state-without-wells", f"{init_dir}/state_without_wells.npz", *tail
            ),
            "retry_cmd": cmd("--restart-from", "{checkpoint}", *tail),
            "checkpoint_glob": "{run_dir}/state_*s.npz",
            "expect_json": {
                "file": "run.json",
                "key": "main_status",
                "value": "ModelRunnerStatusSuccess",
            },
            "budget_seconds": budget_h * 3600,
            "stall_seconds": 2700,
        }
    )
plan = {
    "wait_for_pattern": "no-such-process-pattern-xyz",
    "min_available_gb": 5.0,
    "poll_seconds": 30.0,
    "jobs": jobs,
}
(folder / "plan.json").write_text(json.dumps(plan, indent=1))
print(folder / "plan.json")
