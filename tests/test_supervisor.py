"""Drills for the job supervisor: every way a job can end must lead to the next job.

A failure here most likely means that, on an unattended weekend, a crashed, hung or
killed job would stop the queue instead of letting the following jobs run.

"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SUPERVISOR = Path(__file__).parents[1] / "scripts" / "supervisor.py"
MARKER = "supervisor-test-marker-9f3a"


def bash(script: str) -> list[str]:
    return ["bash", "-c", script]


def job(tmp_path: Path, name: str, script: str, **options) -> dict:
    return {
        "name": name,
        "cmd": bash(script),
        "run_dir": str(tmp_path / "runs" / name),
        "log": str(tmp_path / "runs" / f"{name}.log"),
        **options,
    }


def plan_with(jobs: list[dict], **settings) -> dict:
    return {
        "poll_seconds": 0.2,
        "min_available_gb": 0,
        "wait_for_pattern": MARKER,
        "jobs": jobs,
        **settings,
    }


def run_supervisor(tmp_path: Path, jobs: list[dict], **settings) -> dict:
    (tmp_path / "plan.json").write_text(json.dumps(plan_with(jobs, **settings)))
    subprocess.run(
        [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")], timeout=120
    )
    return json.loads((tmp_path / "state.json").read_text())


def test_every_kind_of_failure_still_lets_the_last_job_run(tmp_path):
    """Crash, hang, overrun, bad result and failed dependency, then a good job."""
    flaky = tmp_path / "flaky_marker"
    jobs = [
        job(tmp_path, "ok", "echo fine"),
        job(tmp_path, "flaky", f"test -f {flaky} || {{ touch {flaky}; exit 1; }}"),
        job(tmp_path, "hang", "echo start; sleep 60", stall_seconds=1.0),
        job(
            tmp_path,
            "overrun",
            "while true; do echo tick; sleep 0.2; done",
            budget_seconds=1.0,
        ),
        job(tmp_path, "init", "exit 3"),
        job(tmp_path, "dependent", "echo never", depends=["init"]),
        job(
            tmp_path,
            "bad_result",
            'mkdir -p {run_dir}; echo \'{"status": "oops"}\' > {run_dir}/run.json',
            expect_json={"file": "run.json", "key": "status", "value": "good"},
        ),
        job(tmp_path, "last", "echo the end"),
    ]
    state = run_supervisor(tmp_path, jobs)
    status = {name: s["status"] for name, s in state.items()}
    assert status == {
        "ok": "done",
        "flaky": "done",
        "hang": "failed",
        "overrun": "failed",
        "init": "failed",
        "dependent": "skipped",
        "bad_result": "failed",
        "last": "done",
    }
    assert state["flaky"]["attempts"] == 2
    assert state["hang"]["attempts"] == 2, "a stalled job is retried once"
    assert state["overrun"]["attempts"] == 1, "a job over budget is not retried"
    assert "no log activity" in state["hang"]["reason"]
    assert "wall-time budget" in state["overrun"]["reason"]


def test_a_crashed_job_resumes_from_its_latest_checkpoint(tmp_path):
    first = (
        "mkdir -p {run_dir}; for t in 10 20; do touch {run_dir}/state_${t}s.npz; "
        "echo {} > {run_dir}/state_${t}s.json; done; exit 1"
    )
    jobs = [
        job(
            tmp_path,
            "resumable",
            first,
            retry_cmd=bash("echo resumed from {checkpoint} > " + str(tmp_path / "out")),
            checkpoint_glob="{run_dir}/state_*s.npz",
        )
    ]
    state = run_supervisor(tmp_path, jobs)
    assert state["resumable"]["status"] == "done"
    assert "state_20s.npz" in (tmp_path / "out").read_text()


def test_a_job_waits_for_a_running_simulation_to_end(tmp_path):
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3)", MARKER]
    )
    started = time.time()
    state = run_supervisor(
        tmp_path, [job(tmp_path, "later", f"date +%s.%N > {tmp_path / 'start'}")]
    )
    other.wait()
    assert state["later"]["status"] == "done"
    assert float((tmp_path / "start").read_text()) >= started + 2.5


def test_a_second_supervisor_exits_while_the_first_holds_the_lock(tmp_path):
    jobs = [job(tmp_path, "slow", "sleep 3")]
    (tmp_path / "plan.json").write_text(json.dumps(plan_with(jobs)))
    command = [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")]
    first = subprocess.Popen(command)
    time.sleep(1.0)
    second = subprocess.run(command, timeout=20)
    assert second.returncode == 0
    assert first.poll() is None, "the first supervisor must not be disturbed"
    first.wait(timeout=60)


def test_a_new_supervisor_adopts_a_job_that_outlived_the_old_one(tmp_path):
    """Kill the supervisor hard mid-job: the job must run once and be counted done."""
    runs = tmp_path / "runs.txt"
    jobs = [
        job(tmp_path, "long", f"echo started >> {runs}; sleep 4"),
        job(tmp_path, "after", f"echo after >> {runs}"),
    ]
    (tmp_path / "plan.json").write_text(json.dumps(plan_with(jobs)))
    command = [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")]
    old = subprocess.Popen(command)
    time.sleep(1.5)
    os.kill(old.pid, signal.SIGKILL)
    old.wait()
    subprocess.run(command, timeout=60)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["long"]["status"] == "done"
    assert state["after"]["status"] == "done"
    assert runs.read_text().split() == ["started", "after"]


def test_a_shell_that_only_mentions_the_simulation_does_not_block_the_queue(tmp_path):
    """A `bash -c` naming the pattern (as a log check would) is not a simulation."""
    shell = subprocess.Popen(["bash", "-c", f"sleep 30 # {MARKER}"])
    try:
        state = run_supervisor(tmp_path, [job(tmp_path, "free", "echo go")])
    finally:
        shell.kill()
    assert state["free"]["status"] == "done"


def test_after_a_machine_restart_the_interrupted_job_is_retried(tmp_path):
    """State says running, but the process is gone, as after a reboot."""
    jobs = [job(tmp_path, "interrupted", "echo again"), job(tmp_path, "next", "echo n")]
    (tmp_path / "plan.json").write_text(json.dumps(plan_with(jobs)))
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "interrupted": {
                    "status": "running",
                    "attempts": 1,
                    "run_dirs": [jobs[0]["run_dir"]],
                    "exit_codes": [],
                    "reason": None,
                    "pid": 2**22 - 3,
                    "command": ["gone"],
                    "log": jobs[0]["log"],
                    "started": time.time(),
                }
            }
        )
    )
    subprocess.run(
        [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")], timeout=60
    )
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["interrupted"]["status"] == "done"
    assert state["interrupted"]["attempts"] == 2
    assert state["next"]["status"] == "done"
