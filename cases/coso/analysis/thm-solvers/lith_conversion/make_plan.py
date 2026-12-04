"""Write the supervisor plan for the converted runscript_3/runscript_4 (lithostatic init).

Usage: python make_plan.py

For each script (a frozen copy of the converted Coso script, in this folder) and grid
multiplier: a well-free initialisation under lithostatic tractions, then the two-year
main run from it with the series' solver settings (thm_factory, GMRES restart 400, cap,
iteration target 6, strain rate 1e-6/yr), saving its state at the production-ramp and
shut-in starts, retried once from its latest saved state. One plan (folder
``<script>_<grid>``) per chain, so that the four chains run in parallel under their own
supervisors; together they stay well below 15 GB at multipliers 4 and 2.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/workdir/solver_experiments")
SAVE_DAYS = [str(d) for d in [2 - 2 / 24, 362, 365 - 2 / 24, 727, 730 - 2 / 24]]
RUNS = [("rs3", "runscript_3"), ("rs4", "runscript_4")]
MULTIPLIERS = {"4.0": (3, 10), "2.0": (6, 20)}  # init and main budgets [h]


def command(script, label, multiplier, *options):
    return [
        "scripts/campaign_env.sh",
        "python",
        "cases/coso/driver.py",
        script,
        "{run_dir}",
        "--linear-solver",
        "thm_factory",
        "--gmres-restart",
        "400",
        "--cap",
        "--iteration-target",
        "6",
        "--cell-size-multiplier",
        multiplier,
        "--script-file",
        str(HERE / f"{script}.py"),
        *options,
    ]


def job(folder, name, budget_h, **fields):
    return {
        "name": name,
        "cwd": str(ROOT),
        "env": {"POREPY_WORKTREE": "/workdir/porepy-coso-dt"},
        "run_dir": str((folder / name).relative_to(ROOT)),
        "log": "{run_dir}.log",
        "budget_seconds": budget_h * 3600,
        "stall_seconds": 2700,
        **fields,
    }


for label, script in RUNS:
    for multiplier, (init_h, main_h) in MULTIPLIERS.items():
        folder = HERE / f"{label}_m{multiplier[0]}"
        folder.mkdir(exist_ok=True)
        tail = ["--strain-rate", "1e-6", "--save-state-at-days", *SAVE_DAYS]
        jobs = [
            job(
                folder,
                "init",
                init_h,
                cmd=command(
                    script,
                    label,
                    multiplier,
                    "--initialize-without-wells",
                    "--zero-rate-initialization",
                ),
                expect_files=["state_without_wells.npz"],
            ),
            job(
                folder,
                "main",
                main_h,
                depends=["init"],
                cmd=command(
                    script,
                    label,
                    multiplier,
                    "--state-without-wells",
                    "{run_dir_of:init}/state_without_wells.npz",
                    *tail,
                ),
                retry_cmd=command(
                    script, label, multiplier, "--restart-from", "{checkpoint}", *tail
                ),
                checkpoint_glob="{run_dir}/state_*s.npz",
                expect_json={
                    "file": "run.json",
                    "key": "main_status",
                    "value": "ModelRunnerStatusSuccess",
                },
            ),
        ]
        plan = {
            "wait_for_pattern": "no-such-process-pattern-xyz",
            "min_available_gb": 5.0,
            "poll_seconds": 30.0,
            "jobs": jobs,
        }
        (folder / "plan.json").write_text(json.dumps(plan, indent=1))
        print(folder / "plan.json")
