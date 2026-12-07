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


def state_cut_off_by_a_reset(
    spec: dict, pid: int, boot_id: str = "another-boot"
) -> dict:
    """The state file of a job that was running when the machine was reset."""
    return {
        "status": "running",
        "attempts": 1,
        "run_dirs": [spec["run_dir"]],
        "exit_codes": [],
        "reason": None,
        "boot_id": boot_id,
        "pid": pid,
        "command": ["gone"],
        "log": spec["log"],
        "started": time.time(),
    }


def test_a_reset_is_not_a_crash_and_does_not_adopt_the_old_process_id(tmp_path):
    """After a reset the old pid may belong to anything; the job must run again.

    The old attempt is not counted, so a job that then fails once still gets its
    retry. It resumes from the latest save, in a new directory, and says so.
    """
    marker = tmp_path / "failed_once"
    spec = job(
        tmp_path,
        "cut",
        f"touch {marker}; exit 1",
        retry_cmd=bash(f"echo resumed from {{checkpoint}} > {tmp_path / 'out'}"),
        checkpoint_glob="{run_dir}/state_*s.npz",
    )
    first_dir = Path(spec["run_dir"])
    first_dir.mkdir(parents=True)
    (first_dir / "state_100s.npz").write_text("x")
    (first_dir / "state_100s.json").write_text("{}")
    bystander = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (tmp_path / "plan.json").write_text(json.dumps(plan_with([spec])))
        (tmp_path / "state.json").write_text(
            json.dumps({"cut": state_cut_off_by_a_reset(spec, bystander.pid)})
        )
        subprocess.run(
            [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")], timeout=60
        )
        assert bystander.poll() is None, "an unrelated process must be left alone"
    finally:
        bystander.kill()
    state = json.loads((tmp_path / "state.json").read_text())["cut"]
    assert state["status"] == "done"
    assert state["attempts"] == 1, "the interrupted attempt must not be counted"
    assert len(state["run_dirs"]) == 2
    assert state["interruptions"][0]["boot_id"] == "another-boot"
    assert state["resumed_from"] == {
        state["run_dirs"][1]: str(first_dir / "state_100s.npz")
    }
    assert "state_100s.npz" in (tmp_path / "out").read_text()
    assert not marker.exists(), "the resume must use the retry command, not a fresh run"


def test_a_job_cut_off_by_a_reset_still_gets_its_own_retry_after_a_real_crash(tmp_path):
    marker = tmp_path / "failed_once"
    script = f"if [ -e {marker} ]; then exit 0; fi; touch {marker}; exit 1"
    spec = job(tmp_path, "cut", script)
    (tmp_path / "plan.json").write_text(json.dumps(plan_with([spec])))
    (tmp_path / "state.json").write_text(
        json.dumps({"cut": state_cut_off_by_a_reset(spec, pid=2**22 - 3)})
    )
    subprocess.run(
        [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")], timeout=60
    )
    state = json.loads((tmp_path / "state.json").read_text())["cut"]
    assert state["status"] == "done"
    assert state["attempts"] == 2
    assert state["run_dirs"][-1].endswith("_a3"), "directories are never reused"


def test_the_boot_id_of_each_attempt_is_recorded(tmp_path):
    state = run_supervisor(tmp_path, [job(tmp_path, "ok", "true")])
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert state["ok"]["boot_id"] == boot_id


FAKE_WRAPPER = """#!/usr/bin/env bash
# Stands in for run_leased.sh: records its call, exits with the next code of CODES if
# any is left (a refusal, say), else runs the command after "--".
echo "$@" >> {calls}
n=$(wc -l < {calls})
code=$(sed -n "${{n}}p" {codes} 2>/dev/null)
if [ -n "$code" ]; then exit "$code"; fi
while [ "$1" != "--" ]; do shift; done
shift
exec "$@"
"""


def leased_run(
    tmp_path: Path, jobs: list[dict], codes: list[int]
) -> tuple[dict, list[str]]:
    """Run ``jobs`` through a fake wrapper answering its nth call with ``codes[n]``."""
    calls, code_file = tmp_path / "calls", tmp_path / "codes"
    code_file.write_text("".join(f"{code}\n" for code in codes))
    wrapper = tmp_path / "run_leased.sh"
    wrapper.write_text(FAKE_WRAPPER.format(calls=calls, codes=code_file))
    wrapper.chmod(0o755)
    state = run_supervisor(
        tmp_path, jobs, lease_wrapper=str(wrapper), refusal_poll_seconds=0.1
    )
    return state, calls.read_text().splitlines() if calls.exists() else []


def test_a_refused_launch_waits_and_is_not_an_attempt(tmp_path):
    """Refusals (75) must not use up the attempts, or a busy host would fail a job."""
    state, calls = leased_run(
        tmp_path, [job(tmp_path, "waits", "echo fine")], codes=[75, 75, 75]
    )
    assert state["waits"]["status"] == "done"
    assert state["waits"]["attempts"] == 1
    assert len(calls) == 4
    assert len(state["waits"]["run_dirs"]) == 1


@pytest.mark.parametrize("code, calls_made", [(64, 1), (78, 1)])
def test_a_call_the_host_cannot_accept_fails_the_job_without_a_retry(
    tmp_path, code, calls_made
):
    state, calls = leased_run(
        tmp_path, [job(tmp_path, "stuck", "echo fine")], codes=[code, code]
    )
    assert state["stuck"]["status"] == "failed"
    assert state["stuck"]["attempts"] == 0
    assert len(calls) == calls_made


def test_the_wrapper_failing_now_and_then_is_tried_again(tmp_path):
    state, calls = leased_run(
        tmp_path, [job(tmp_path, "flaky", "echo fine")], codes=[70, 70]
    )
    assert state["flaky"]["status"] == "done"
    assert state["flaky"]["attempts"] == 1
    assert len(calls) == 3


def test_a_wrapper_that_keeps_failing_fails_the_job(tmp_path):
    state, calls = leased_run(
        tmp_path, [job(tmp_path, "broken", "echo fine")], codes=[70, 70, 70, 70]
    )
    assert state["broken"]["status"] == "failed"
    assert len(calls) == 3


def test_every_attempt_of_a_job_has_the_same_run_name_and_its_own_data_path(tmp_path):
    """A retry must be taken for the continuation of the run, not for a new run."""
    marker = tmp_path / "crashed_once"
    script = f"[ -e {marker} ] && exit 0; touch {marker}; exit 3"
    options = {"case": "coso", "grid_multiplier": 4.0, "expected_peak_gb": 9.0}
    state, calls = leased_run(
        tmp_path,
        [job(tmp_path, "My-Job.1", script, **options)],
        codes=[],
    )
    assert state["My-Job.1"]["status"] == "done"
    first, second = calls
    assert first.split()[:2] == second.split()[:2] == ["--run", "my-job_1"]
    assert "--case coso --grid-multiplier 4.0 --expected-peak-gb 9.0 --" in first
    assert first.split()[3] != second.split()[3], "each attempt has its own directory"


def test_a_refusal_leaves_no_trace_in_the_job_s_exit_codes(tmp_path):
    """A day of refusals must not grow the state file by an entry a minute."""
    state, _ = leased_run(
        tmp_path, [job(tmp_path, "waits", "exit 0")], codes=[75, 75, 75]
    )
    assert state["waits"]["exit_codes"] == [0]


def test_two_jobs_with_one_run_name_are_refused_when_the_plan_is_read(tmp_path):
    jobs = [job(tmp_path, "Slip.A", "echo a"), job(tmp_path, "slip_a", "echo b")]
    (tmp_path / "plan.json").write_text(
        json.dumps(plan_with(jobs, lease_wrapper="/bin/true"))
    )
    finished = subprocess.run(
        [sys.executable, str(SUPERVISOR), str(tmp_path / "plan.json")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode != 0
    assert "share one lease" in finished.stderr
