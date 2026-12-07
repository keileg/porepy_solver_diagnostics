"""Run a plan of jobs one at a time, and keep going when one of them fails or hangs.

The plan is a JSON file (see ``make_series_plan.py`` for one). The supervisor

- waits until no other process matching ``wait_for_pattern`` runs, and until enough
  memory is available, before it starts a job. With ``lease_wrapper`` set (the
  ``run_leased.sh`` of the host protocol) that waiting is the lease's: every launch,
  retry and restart goes through the wrapper, under the job's own run name, and a
  launch it refuses (exit 75) is tried again after ``refusal_poll_seconds`` without
  counting as an attempt;
- runs the jobs in order, one at a time, each in its own process group;
- kills a job whose log has not changed for ``stall_seconds``, or which has run longer
  than ``budget_seconds``;
- retries a crashed or stalled job once, from its latest saved state if it has one;
- skips the jobs that depend on a job that failed, and carries on with the rest;
- records every decision in an alerts file, and its state in a heartbeat file and a
  state file, so that a supervisor started again continues where the last one stopped:
  a job that was running is adopted if its process is still alive, and counted as
  crashed if not;
- records the kernel's boot id with each attempt. A job that was running under another
  boot id was cut off by a reset, not by a fault of its own: it is marked interrupted,
  its old process id is never adopted (the number may belong to something else now),
  and it runs again from its latest saved state without counting as an attempt.

Run it through ``resume_supervisor.sh``, which can be run again at any time: a second
supervisor on the same plan exits at once, since the first holds the lock.

"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "wait_for_pattern": "cases/coso/driver.py",
    "min_available_gb": 5.0,
    "memory_wait_seconds": 1800.0,
    "poll_seconds": 30.0,
    "lease_wrapper": None,
    "refusal_poll_seconds": 60.0,
}
JOB_DEFAULTS: dict[str, Any] = {
    "depends": [],
    "env": {},
    "budget_seconds": 12 * 3600.0,
    "stall_seconds": 2700.0,
    "expect_files": [],
    "expect_json": None,
    "retry_cmd": None,
    "checkpoint_glob": None,
    "case": None,
    "grid_multiplier": None,
    "expected_peak_gb": None,
}
MAX_ATTEMPTS = 2
REFUSED = "refused by the lease wrapper"
EXIT_REFUSED = 75
"""The lease wrapper started nothing: wait and try again (contract, section 2)."""
EXIT_USAGE = 64
EXIT_WRAPPER_FAILED = 70
EXIT_CONFIGURATION = 78
WRAPPER_CODES = (EXIT_REFUSED, EXIT_USAGE, EXIT_WRAPPER_FAILED, EXIT_CONFIGURATION)
"""Codes the wrapper keeps for itself; a run exiting with one is reported as 1."""
MAX_WRAPPER_FAILURES = 3
REFUSAL_ALERT_SECONDS = (3600.0, 6 * 3600.0)
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
KILL_GRACE_SECONDS = 20.0


def current_boot_id() -> str:
    """The kernel's id of this boot, the same in every container on the machine."""
    return BOOT_ID_PATH.read_text().strip()


def run_name(job_name: str) -> str:
    """The job's name as a run name: only ``a-z``, ``0-9``, ``-`` and ``_`` remain."""
    return re.sub(r"[^a-z0-9_-]", "_", job_name.lower())


def fill(
    text: str,
    run_dir: str,
    checkpoint: Path | None,
    state: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Insert the run directory, the checkpoint and other jobs' run directories.

    ``{run_dir_of:<job>}`` becomes the directory of the latest attempt of that job, so
    that a job can read the output of one it depends on even if that was retried.
    Plain replacement rather than ``str.format``, since commands may hold braces.
    """
    text = text.replace("{run_dir}", run_dir).replace("{checkpoint}", str(checkpoint))
    for name in re.findall(r"\{run_dir_of:([^}]+)\}", text):
        text = text.replace(f"{{run_dir_of:{name}}}", state[name]["run_dirs"][-1])
    return text


class Supervisor:
    """Runs the jobs of one plan.

    Parameters:
        plan: The parsed plan file.
        plan_path: Where the plan lives; its directory holds the state, heartbeat,
            alerts and lock files.

    """

    def __init__(self, plan: dict[str, Any], plan_path: Path) -> None:
        self.settings = {**DEFAULTS, **{k: v for k, v in plan.items() if k != "jobs"}}
        self.jobs = [{**JOB_DEFAULTS, **job} for job in plan["jobs"]]
        self._check_run_names_are_unique()
        folder = plan_path.parent
        self.state_path = folder / "state.json"
        self.heartbeat_path = folder / "heartbeat.json"
        self.alerts_path = folder / "alerts.log"
        self.lock_path = folder / "supervisor.lock"
        self.state = self._load_state()
        self.stop_requested = False
        self.child: subprocess.Popen | None = None

    def _check_run_names_are_unique(self) -> None:
        """Jobs must not share a run name: they would share one lease and registry."""
        if self.settings["lease_wrapper"] is None:
            return
        owner: dict[str, str] = {}
        for job in self.jobs:
            name = run_name(job["name"])
            if name in owner:
                raise ValueError(
                    f"jobs {owner[name]!r} and {job['name']!r} have the run name "
                    f"{name!r}: they would share one lease"
                )
            owner[name] = job["name"]

    # State and records -------------------------------------------------------------
    def _load_state(self) -> dict[str, dict[str, Any]]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {}

    def _save_state(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2))
        os.replace(temporary, self.state_path)

    def _job_state(self, job: dict[str, Any]) -> dict[str, Any]:
        return self.state.setdefault(
            job["name"],
            {
                "status": "pending",
                "attempts": 0,
                "run_dirs": [],
                "exit_codes": [],
                "reason": None,
            },
        )

    def alert(self, level: str, job: str, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {level} {job}: {message}"
        print(line, flush=True)
        with self.alerts_path.open("a") as handle:
            handle.write(line + "\n")

    def heartbeat(self, current: str | None, activity_age: float | None) -> None:
        payload = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "supervisor_pid": os.getpid(),
            "current_job": current,
            "child_pid": None if self.child is None else self.child.pid,
            "seconds_since_log_activity": activity_age,
            "jobs": {name: s["status"] for name, s in self.state.items()},
        }
        temporary = self.heartbeat_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        os.replace(temporary, self.heartbeat_path)

    # Main loop ---------------------------------------------------------------------
    def run(self) -> int:
        """Run all jobs; returns the number of jobs that did not finish successfully."""
        signal.signal(signal.SIGTERM, self._request_stop)
        signal.signal(signal.SIGINT, self._request_stop)
        self.alert("INFO", "supervisor", f"started, pid {os.getpid()}")
        for job in self.jobs:
            if self.stop_requested:
                break
            state = self._job_state(job)
            if state["status"] in ("done", "failed", "skipped"):
                continue
            if not self._dependencies_done(job, state):
                continue
            try:
                self._run_job(job, state)
            except Exception as error:  # One job's trouble must not end the queue.
                state.update(status="failed", reason=f"supervisor error: {error!r}")
                self._save_state()
                self._kill_child("supervisor error")
                self.child = None
                self.alert("ERROR", job["name"], f"failed: {state['reason']}")
        unfinished = [n for n, s in self.state.items() if s["status"] != "done"]
        self.heartbeat(None, None)
        self.alert(
            "INFO" if not unfinished else "WARN",
            "supervisor",
            "stopped on request"
            if self.stop_requested
            else f"queue finished, not done: {unfinished or 'none'}",
        )
        return len(unfinished)

    def _request_stop(self, *_: object) -> None:
        self.stop_requested = True
        self._kill_child("supervisor asked to stop")

    def _dependencies_done(self, job: dict[str, Any], state: dict[str, Any]) -> bool:
        for dependency in job["depends"]:
            if self.state.get(dependency, {}).get("status") != "done":
                state["status"] = "skipped"
                state["reason"] = f"dependency {dependency} is not done"
                self._save_state()
                self.alert("WARN", job["name"], f"skipped: {state['reason']}")
                return False
        return True

    def _run_job(self, job: dict[str, Any], state: dict[str, Any]) -> None:
        if state["status"] == "running" and self._cut_off_by_reset(state):
            self._mark_interrupted(job, state)
        elif state["status"] == "running" and self._adopt(job, state):
            return
        elif state["status"] == "running":
            self._finish_attempt(job, state, None, "crashed: process gone")
        while state["attempts"] < MAX_ATTEMPTS and state["status"] != "failed":
            if self.stop_requested:
                return
            if self.settings["lease_wrapper"] is None and not self._wait_until_free(
                job
            ):
                return
            reason = self._attempt(job, state)
            if reason is None:
                return
            if reason == REFUSED:
                if not self._wait_after_refusal(job, state):
                    return
                continue
            if "budget" in reason:
                break
        if state["status"] != "done":
            state["status"] = "failed"
            self._save_state()
            self.alert("ERROR", job["name"], f"failed: {state['reason']}")

    @staticmethod
    def _cut_off_by_reset(state: dict[str, Any]) -> bool:
        """Whether the attempt in ``state`` ran under another boot than this one.

        State written before boot ids were recorded has none, and is treated as
        running under this boot.
        """
        recorded = state.get("boot_id")
        return recorded is not None and recorded != current_boot_id()

    def _mark_interrupted(self, job: dict[str, Any], state: dict[str, Any]) -> None:
        """Take back the attempt a reset cut off, so that it is not counted."""
        state["attempts"] = max(0, state["attempts"] - 1)
        state["exit_codes"].append(None)
        state["interruptions"] = state.get("interruptions", []) + [
            {"run_dir": state["run_dirs"][-1], "boot_id": state["boot_id"]}
        ]
        state.update(status="pending", reason="interrupted by a reset")
        self._save_state()
        self.alert(
            "WARN",
            job["name"],
            f"attempt in {state['run_dirs'][-1]} was cut off by a reset: "
            "not counted, resuming from the latest save",
        )

    # One attempt -------------------------------------------------------------------
    def _attempt(self, job: dict[str, Any], state: dict[str, Any]) -> str | None:
        """Run the job once. Returns None on success, else the reason for failure."""
        state["attempts"] += 1
        attempt = state["attempts"]
        base = job["run_dir"]
        # An interrupted attempt keeps its directory, so directories outnumber attempts.
        directory_number = len(state["run_dirs"]) + 1
        run_dir = base if directory_number == 1 else f"{base}_a{directory_number}"
        checkpoint = self._latest_checkpoint(job, state)
        template = job["cmd"]
        if state["run_dirs"] and job["retry_cmd"] and checkpoint is not None:
            template = job["retry_cmd"]
        command = self._leased(
            job,
            run_dir,
            [fill(part, run_dir, checkpoint, self.state) for part in template],
        )
        log_path = Path(fill(job["log"], run_dir, checkpoint))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        state["run_dirs"].append(run_dir)
        self.child = subprocess.Popen(
            command,
            cwd=job.get("cwd"),
            env={**os.environ, **job["env"]},
            stdout=log_path.open("ab"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state.update(
            status="running",
            boot_id=current_boot_id(),
            pid=self.child.pid,
            started=time.time(),
            log=str(log_path),
            command=command,
        )
        self._save_state()
        how = "from " + str(checkpoint) if template is job["retry_cmd"] else "fresh"
        if template is job["retry_cmd"]:
            state.setdefault("resumed_from", {})[run_dir] = str(checkpoint)
        self.alert(
            "INFO", job["name"], f"attempt {attempt} started ({how}) in {run_dir}"
        )
        exit_code, reason = self._watch(job, state, self.child.poll, self.child.wait)
        self.child = None
        return self._finish_attempt(job, state, exit_code, reason)

    def _leased(
        self, job: dict[str, Any], run_dir: str, command: list[str]
    ) -> list[str]:
        """The command run through the lease wrapper, if the plan names one.

        The wrapper sets the campaign environment itself, so a leading
        ``campaign_env.sh`` is dropped. Every attempt of a job has the same run name,
        so that the wrapper recognises a retry as the continuation of the run.
        """
        wrapper = self.settings["lease_wrapper"]
        if wrapper is None:
            return command
        if Path(command[0]).name == "campaign_env.sh":
            command = command[1:]
        options = ["--run", run_name(job["name"]), "--data-path", run_dir]
        for flag, key in (
            ("--case", "case"),
            ("--grid-multiplier", "grid_multiplier"),
            ("--expected-peak-gb", "expected_peak_gb"),
        ):
            if job[key] is not None:
                options += [flag, str(job[key])]
        return [wrapper, *options, "--", *command]

    def _adopt(self, job: dict[str, Any], state: dict[str, Any]) -> bool:
        """Continue to watch a job whose process outlived the previous supervisor."""
        pid = state.get("pid")
        if not pid or not self._group_alive(pid):
            return False
        self.alert("INFO", job["name"], f"adopted running process {pid}")

        def poll() -> int | None:
            return None if self._group_alive(pid) else 0

        exit_code, reason = self._watch(job, state, poll, None)
        self._finish_attempt(job, state, exit_code, reason)
        return True

    @staticmethod
    def _group_alive(pgid: int) -> bool:
        """Whether any live process belongs to the process group ``pgid``."""
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text().split(")")[-1].split()
            except OSError:
                continue
            if fields[0] != "Z" and int(fields[2]) == pgid:
                return True
        return False

    def _watch(self, job, state, poll, wait) -> tuple[int | None, str | None]:
        """Wait for the process, killing it on a stall or when over budget."""
        log_path = Path(state["log"])
        while poll() is None:
            time.sleep(self.settings["poll_seconds"])
            age = self._seconds_since_activity(log_path)
            self.heartbeat(job["name"], age)
            if time.time() - state["started"] > job["budget_seconds"]:
                self._kill_pid(state["pid"], "over its wall-time budget")
                return None, "killed: over its wall-time budget"
            if age is not None and age > job["stall_seconds"]:
                self._kill_pid(state["pid"], f"no log activity for {age:.0f} s")
                return None, f"killed: no log activity for {age:.0f} s"
            if self.stop_requested:
                return None, "supervisor stopped"
        code = wait() if wait is not None else None
        return code, None

    @staticmethod
    def _seconds_since_activity(log_path: Path) -> float | None:
        try:
            return time.time() - log_path.stat().st_mtime
        except OSError:
            return None

    def _finish_attempt(self, job, state, exit_code, reason) -> str | None:
        """Judge an ended attempt. Returns None if the job is done."""
        state["exit_codes"].append(exit_code)
        if self.settings["lease_wrapper"] is not None and exit_code in WRAPPER_CODES:
            return self._finish_unstarted(job, state, exit_code)
        for key in ("refused_since", "refusal_alerts", "wrapper_failures"):
            state.pop(key, None)
        if reason is None and exit_code not in (0, None):
            reason = f"exit code {exit_code}"
        if reason is None:
            reason = self._unmet_expectation(job, state)
        if reason is None:
            state.update(status="done", reason=None)
            self._save_state()
            self.alert("INFO", job["name"], f"done in {state['run_dirs'][-1]}")
            return None
        state.update(status="pending", reason=reason)
        self._save_state()
        self.alert("WARN", job["name"], f"attempt {state['attempts']} ended: {reason}")
        return reason

    def _finish_unstarted(self, job, state, exit_code: int) -> str:
        """Handle a launch the wrapper did not start; it is not an attempt of the job.

        Refused (75): wait and try again. Usage (64) and configuration (78): trying
        again cannot help, the job fails. The wrapper's own failure (70) is tried
        again a few times in a row.
        """
        state["attempts"] -= 1
        run_dir = state["run_dirs"].pop()
        state.get("resumed_from", {}).pop(run_dir, None)
        if exit_code == EXIT_REFUSED:
            state["exit_codes"].pop()
            state.update(status="pending", reason=REFUSED)
            self._save_state()
            return REFUSED
        failures = state["wrapper_failures"] = state.get("wrapper_failures", 0) + 1
        if exit_code == EXIT_WRAPPER_FAILED and failures < MAX_WRAPPER_FAILURES:
            state.update(status="pending", reason="the lease wrapper failed (70)")
            self._save_state()
            self.alert("WARN", job["name"], f"{state['reason']}, trying again")
            return state["reason"]
        reason = {
            EXIT_USAGE: "the lease wrapper was called wrongly (64): see the log",
            EXIT_CONFIGURATION: "the host is not set up for leases (78): tell Eirik",
            EXIT_WRAPPER_FAILED: f"the lease wrapper failed {failures} times (70)",
        }[exit_code]
        state.update(status="failed", reason=reason)
        self._save_state()
        return reason

    def _wait_after_refusal(self, job: dict[str, Any], state: dict[str, Any]) -> bool:
        """Wait before launching again after a refusal. False if asked to stop."""
        first = "refused_since" not in state
        since = state.setdefault("refused_since", time.time())
        waited = time.time() - since
        announced = state.get("refusal_alerts", 0)
        if first:
            self.alert("INFO", job["name"], "launch refused: waiting for the lease")
        elif announced < len(REFUSAL_ALERT_SECONDS) and (
            waited >= REFUSAL_ALERT_SECONDS[announced]
        ):
            state["refusal_alerts"] = announced + 1
            self.alert("WARN", job["name"], f"refused for {waited / 3600:.1f} h")
        self._save_state()
        self.heartbeat(f"refused: {job['name']}", None)
        time.sleep(self.settings["refusal_poll_seconds"])
        return not self.stop_requested

    def _unmet_expectation(self, job, state) -> str | None:
        run_dir = Path(state["run_dirs"][-1])
        for name in job["expect_files"]:
            if not (run_dir / name).exists():
                return f"expected file {name} is missing"
        spec = job["expect_json"]
        if spec is not None:
            try:
                value = json.loads((run_dir / spec["file"]).read_text()).get(
                    spec["key"]
                )
            except (OSError, ValueError):
                return f"cannot read {spec['file']}"
            if value != spec["value"]:
                return (
                    f"{spec['file']}: {spec['key']} is {value!r}, not {spec['value']!r}"
                )
        return None

    def _latest_checkpoint(self, job, state) -> Path | None:
        pattern = job["checkpoint_glob"]
        if pattern is None:
            return None
        candidates: list[tuple[float, Path]] = []
        for run_dir in state["run_dirs"]:
            pattern_here = os.path.join(
                job.get("cwd") or ".", fill(pattern, run_dir, None)
            )
            for found in glob.glob(pattern_here):
                path = Path(found)
                match = re.search(r"state_(\d+)s\.npz$", path.name)
                if match and path.with_suffix(".json").exists():
                    candidates.append((float(match.group(1)), path))
        return max(candidates)[1] if candidates else None

    # Waiting and killing -------------------------------------------------------------
    def _wait_until_free(self, job: dict[str, Any]) -> bool:
        """Wait for other simulations to end and for memory. False if asked to stop."""
        pattern = self.settings["wait_for_pattern"]
        started = time.time()
        announced = False
        while not self.stop_requested:
            others = self._other_processes(pattern)
            if not others:
                break
            if not announced:
                self.alert("INFO", job["name"], f"waiting for process(es) {others}")
                announced = True
            self.heartbeat(f"waiting for {others}", None)
            time.sleep(self.settings["poll_seconds"])
        while not self.stop_requested:
            available = self._available_gb()
            if available >= self.settings["min_available_gb"]:
                return True
            if time.time() - started > self.settings["memory_wait_seconds"]:
                self.alert(
                    "WARN", job["name"], f"starting with only {available:.1f} GB"
                )
                return True
            time.sleep(self.settings["poll_seconds"])
        return False

    @staticmethod
    def _other_processes(pattern: str) -> list[int]:
        """Processes running a program that has ``pattern`` among its arguments.

        Shells are ignored: a shell whose command line merely mentions the pattern
        (a ``bash -c`` that greps for it, say) is not a simulation.
        """
        own = os.getpid()
        found = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) == own:
                continue
            try:
                arguments = (entry / "cmdline").read_bytes().decode().split("\0")
                status = (entry / "stat").read_text().split(")")[-1].split()[0]
            except OSError:
                continue
            program = os.path.basename(arguments[0])
            is_shell = program in ("bash", "sh", "zsh", "dash")
            names_pattern = any(a.endswith(pattern) for a in arguments[1:])
            if names_pattern and not is_shell and status != "Z":
                if "supervisor.py" not in " ".join(arguments):
                    found.append(int(entry.name))
        return found

    @staticmethod
    def _available_gb() -> float:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
        return float("inf")

    def _kill_child(self, why: str) -> None:
        if self.child is not None:
            self._kill_pid(self.child.pid, why)

    def _kill_pid(self, pid: int, why: str) -> None:
        self.alert("WARN", "supervisor", f"killing process group of {pid}: {why}")
        for sig, grace in ((signal.SIGTERM, KILL_GRACE_SECONDS), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                return
            deadline = time.time() + grace
            while time.time() < deadline:
                if self.child is not None and self.child.pid == pid:
                    self.child.poll()
                if not self._group_alive(pid):
                    return
                time.sleep(0.2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    plan_path = parser.parse_args().plan.resolve()
    plan = json.loads(plan_path.read_text())
    supervisor = Supervisor(plan, plan_path)
    lock = supervisor.lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another supervisor holds the lock on this plan", file=sys.stderr)
        return 0
    return min(supervisor.run(), 255)


if __name__ == "__main__":
    sys.exit(main())
