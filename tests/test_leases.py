"""Tests of the memory leases, against temporary host directories.

The leases decide whether agents' runs may start without exhausting the host, and
other projects' launchers read the same files. A failure here means a launch that
should be refused starts (memory exhaustion), a refusal that should not happen, or a
lease another project cannot read.

"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import START, Clock
from solver_experiments import leases
from solver_experiments.leases import (
    ConfigurationError,
    Host,
    Refused,
    UsageError,
    acquire,
)


def set_available(host: Host, gb: float) -> None:
    host.meminfo.write_text(f"MemAvailable: {int(gb * 1024**2)} kB\n")


def place_lease(host: Host, name: str, **fields) -> Path:
    """Write a lease file as another launcher would."""
    lease = {
        "protocol": 1,
        "project": "thm",
        "container": "other-container",
        "run": "x",
        "memory_gb": 1,
        "boot_id": "boot-1",
        "heartbeat": leases.format_time(host.now()),
        **fields,
    }
    host.leases.mkdir(exist_ok=True)
    path = host.leases / name
    path.write_text(json.dumps(lease))
    return path


def test_a_lease_is_written_with_the_core_fields(host: Host):
    lease = acquire(host, "thm", "wells", "run_1", 3.0, {"case": "rs1"})

    stored = json.loads(lease.path.read_text())
    assert lease.path.name == "thm.wells.run_1.json"
    assert {k: stored[k] for k in leases.CORE_FIELDS} == {
        "protocol": 1,
        "project": "thm",
        "container": "wells",
        "run": "run_1",
        "memory_gb": 3.0,
        "boot_id": "boot-1",
    }
    assert stored["heartbeat"] == leases.format_time(START)
    assert stored["case"] == "rs1"


def test_release_removes_the_lease(host: Host):
    lease = acquire(host, "thm", "wells", "r", 1.0)

    lease.release()

    assert leases.lease_files(host) == []


def test_the_project_limit_refuses_with_its_margin(host: Host):
    acquire(host, "thm", "wells", "a", 5.0)
    acquire(host, "thm", "solvers", "b", 5.0)  # 10 + 1 GB margin <= 12

    with pytest.raises(Refused, match="project thm"):
        acquire(host, "thm", "wells", "c", 1.5)  # 11.5 + 1 > 12


def test_another_projects_leases_count_against_the_host_total(host: Host):
    place_lease(host, "other.c.r.json", project="other", container="c", memory_gb=18)

    with pytest.raises(Refused, match="host: leases of all projects"):
        acquire(
            host, "thm", "wells", "a", 5.5
        )  # within thm's 12, but 18 + 5.5 + 1 > 24
    acquire(host, "thm", "wells", "a", 4.0)


def test_available_memory_must_cover_the_peak_and_margin(host: Host):
    set_available(host, 5.0)

    with pytest.raises(Refused, match="available"):
        acquire(host, "thm", "wells", "a", 3.5)  # needs 3.5 + 2
    acquire(host, "thm", "wells", "a", 3.0)


def test_a_project_without_limits_may_not_launch(host: Host):
    with pytest.raises(ConfigurationError):
        acquire(host, "stranger", "c", "r", 1.0)


def test_a_missing_host_is_a_configuration_error(tmp_path: Path, host: Host):
    missing = Host(tmp_path / "nowhere", host.meminfo, host.boot_id_file, host.now)

    with pytest.raises(ConfigurationError):
        acquire(missing, "thm", "wells", "r", 1.0)


@pytest.mark.parametrize(
    "project, container, run, peak",
    [
        ("thm", "wells.x", "r", 1.0),
        ("thm", "wells", "Run", 1.0),
        ("thm", "wells", "r", 0),
        ("thm", "wells", "r", -1.0),
    ],
)
def test_invalid_names_and_peaks_are_usage_errors(
    host: Host, project, container, run, peak
):
    with pytest.raises(UsageError):
        acquire(host, project, container, run, peak)


def test_a_run_name_held_by_a_live_lease_is_refused(host: Host):
    acquire(host, "thm", "wells", "r", 1.0)

    with pytest.raises(Refused, match="still alive"):
        acquire(host, "thm", "wells", "r", 1.0)


def test_two_concurrent_launches_cannot_both_fit(host: Host):
    """Two launchers race for room for one: the lock lets exactly one through."""
    outcomes: list[str] = []
    barrier = threading.Barrier(2)

    def launch(name: str) -> None:
        barrier.wait()
        try:
            acquire(host, "thm", "wells", name, 5.6)  # two would need 11.2 + 1 > 12
            outcomes.append("started")
        except Refused:
            outcomes.append("refused")

    threads = [threading.Thread(target=launch, args=(n,)) for n in ("a", "b")]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert sorted(outcomes) == ["refused", "started"]


def test_a_stale_heartbeat_is_removed_and_logged(host: Host, clock: Clock):
    place_lease(host, "thm.c.old.json", run="old", memory_gb=11)
    clock.advance(minutes=16)

    acquire(host, "thm", "wells", "new", 5.0)  # fits only if the old lease is gone

    log = (host.leases / "removed.log").read_text()
    assert "thm.c.old.json heartbeat thm.wells" in log
    assert not (host.leases / "thm.c.old.json").exists()


def test_a_fresh_heartbeat_is_kept(host: Host, clock: Clock):
    place_lease(host, "thm.c.live.json", run="live", memory_gb=11)
    clock.advance(minutes=14)

    with pytest.raises(Refused):
        acquire(host, "thm", "wells", "new", 5.0)


def test_a_lease_from_another_boot_is_removed(host: Host):
    place_lease(host, "thm.c.old.json", run="old", memory_gb=11, boot_id="boot-0")

    acquire(host, "thm", "wells", "new", 5.0)

    assert "boot_id" in (host.leases / "removed.log").read_text()


def test_a_newer_protocol_lease_is_counted_by_its_core_fields(host: Host):
    place_lease(
        host, "thm.c.new.json", run="new", memory_gb=11, protocol=2, extra={"a": 1}
    )

    with pytest.raises(Refused, match="project thm"):
        acquire(host, "thm", "wells", "r", 5.0)


def test_a_newer_protocol_lease_expires_by_the_same_rules(host: Host, clock: Clock):
    place_lease(host, "thm.c.new.json", run="new", memory_gb=11, protocol=2)
    clock.advance(minutes=16)

    acquire(host, "thm", "wells", "r", 5.0)


def test_a_lease_without_its_core_blocks_until_it_is_old(host: Host):
    path = host.leases / "other.c.broken.json"
    host.leases.mkdir()
    path.write_text(json.dumps({"protocol": 1, "project": "other"}))

    with pytest.raises(Refused, match="malformed"):
        acquire(host, "thm", "wells", "r", 1.0)

    old = (START - timedelta(minutes=16)).timestamp()
    os.utime(path, (old, old))
    acquire(host, "thm", "wells", "r", 1.0)
    assert "malformed" in (host.leases / "removed.log").read_text()


def test_a_lease_that_is_not_json_is_malformed_too(host: Host):
    host.leases.mkdir()
    (host.leases / "other.c.junk.json").write_text("{not json")

    with pytest.raises(Refused, match="malformed"):
        acquire(host, "thm", "wells", "r", 1.0)


def test_the_heartbeat_is_renewed_and_rewrites_a_removed_lease(
    host: Host, clock: Clock
):
    lease = acquire(host, "thm", "wells", "r", 2.0)
    clock.advance(minutes=1)
    lease.heartbeat()
    assert json.loads(lease.path.read_text())["heartbeat"] == leases.format_time(
        START + timedelta(minutes=1)
    )

    lease.path.unlink()  # removed by another launcher during a long pause
    lease.heartbeat()

    assert json.loads(lease.path.read_text())["memory_gb"] == 2.0


def test_temporary_files_are_not_leases(host: Host):
    lease = acquire(host, "thm", "wells", "r", 1.0)
    (host.leases / ".thm.wells.partial.tmp").write_text("junk")

    assert leases.lease_files(host) == [lease.path]


# The run command: real processes, the real clock, the real /proc.

SCRIPT = Path(leases.__file__)


@pytest.fixture
def live_host(host: Host) -> Host:
    """The same host directory with the real clock, boot id and available memory."""
    return Host(host.directory)


def lease_names(host: Host) -> list[str]:
    return [path.name for path in leases.lease_files(host)]


def wrapper(host: Host, *arguments: str, **options) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "--project=thm",
            "--container=wells",
            f"--host-directory={host.directory}",
            *arguments,
        ],
        **options,
    )


def has_ended(pid: int) -> bool:
    """Whether the process is gone or a zombie that nobody has collected yet."""
    try:
        status = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return True
    return status.rsplit(")", 1)[1].split()[0] == "Z"


def wait_for(condition, seconds: float = 10.0) -> None:
    deadline = time.time() + seconds
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.05)


def test_the_run_holds_a_lease_and_passes_its_status_through(live_host: Host):
    code, child_code = leases.run_with_lease(
        live_host,
        "thm",
        "wells",
        "r",
        0.5,
        [sys.executable, "-c", f"import sys; sys.exit({3})"],
    )

    assert (code, child_code) == (3, 3)
    assert lease_names(live_host) == []


def test_the_lease_exists_while_the_run_goes(live_host: Host, tmp_path: Path):
    marker = tmp_path / "marker"
    process = wrapper(
        live_host,
        "--run=r",
        "--expected-peak-gb=0.5",
        "--",
        "sh",
        "-c",
        f"touch {marker}; sleep 5",
    )
    wait_for(marker.exists)

    assert lease_names(live_host) == ["thm.wells.r.json"]
    process.terminate()
    process.wait(timeout=10)
    assert lease_names(live_host) == []


@pytest.mark.parametrize(
    "child_code, wrapper_code", [(0, 0), (1, 1), (7, 7), (75, 1), (64, 1), (78, 1)]
)
def test_reserved_exit_codes_of_the_run_are_reported_as_one(
    live_host: Host, child_code: int, wrapper_code: int
):
    code, own = leases.run_with_lease(
        live_host, "thm", "wells", "r", 0.5, ["sh", "-c", f"exit {child_code}"]
    )

    assert (code, own) == (wrapper_code, child_code)


def test_a_run_killed_by_a_signal_gives_128_plus_the_signal(live_host: Host):
    code, _ = leases.run_with_lease(
        live_host, "thm", "wells", "r", 0.5, ["sh", "-c", "kill -9 $$"]
    )

    assert code == 128 + 9


def test_the_heartbeat_goes_on_while_the_run_writes_nothing(live_host: Host):
    beats = set()
    done = threading.Event()

    def watch() -> None:
        while not done.is_set():
            for path in leases.lease_files(live_host):
                lease = leases.read_lease(path)
                if lease is not None:
                    beats.add(lease["heartbeat"])
            time.sleep(0.1)

    watcher = threading.Thread(target=watch)
    watcher.start()
    leases.run_with_lease(
        live_host,
        "thm",
        "wells",
        "r",
        0.5,
        ["sleep", "3.5"],
        heartbeat_seconds=0.5,
    )
    done.set()
    watcher.join()

    assert len(beats) >= 3


def test_sigterm_to_the_wrapper_reaches_the_run_and_frees_the_lease(
    live_host: Host, tmp_path: Path
):
    marker, note = tmp_path / "marker", tmp_path / "note"
    process = wrapper(
        live_host,
        "--run=r",
        "--expected-peak-gb=0.5",
        "--",
        "sh",
        "-c",
        f"trap 'echo got > {note}; exit 5' TERM; touch {marker}; "
        "while true; do sleep 0.1; done",
    )
    wait_for(marker.exists)

    process.send_signal(signal.SIGTERM)

    assert process.wait(timeout=10) == 5
    assert note.read_text().strip() == "got"
    assert lease_names(live_host) == []


def test_a_run_dies_with_its_wrapper_and_the_lease_is_left_to_expire(
    live_host: Host, tmp_path: Path
):
    pid_file = tmp_path / "pid"
    process = wrapper(
        live_host,
        "--run=r",
        "--expected-peak-gb=0.5",
        "--",
        "sh",
        "-c",
        f"echo $$ > {pid_file}; exec sleep 60",
    )
    wait_for(lambda: pid_file.exists() and pid_file.read_text().strip())
    child = int(pid_file.read_text())

    process.kill()
    process.wait()

    wait_for(lambda: has_ended(child))
    assert lease_names(live_host) == ["thm.wells.r.json"]


def test_a_run_that_cannot_start_leaves_no_lease(live_host: Host):
    process = wrapper(
        live_host,
        "--run=r",
        "--expected-peak-gb=0.5",
        "--",
        "/nonexistent/program",
        stderr=subprocess.PIPE,
    )

    assert process.wait(timeout=10) == leases.EXIT_WRAPPER_FAILED
    assert lease_names(live_host) == []


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (["--run=r", "--expected-peak-gb=0.5"], leases.EXIT_USAGE),
        (["--run=r", "--", "true"], leases.EXIT_USAGE),
        (["--run=R", "--expected-peak-gb=0.5", "--", "true"], leases.EXIT_USAGE),
        (["--run=r", "--expected-peak-gb=99", "--", "true"], leases.EXIT_REFUSED),
    ],
)
def test_the_command_line_maps_failures_to_exit_codes(
    live_host: Host, arguments, expected
):
    process = wrapper(live_host, *arguments, stderr=subprocess.PIPE)

    assert process.wait(timeout=10) == expected
    assert process.stderr.read()


def test_a_host_without_limits_is_a_configuration_exit(tmp_path: Path):
    (tmp_path / "empty").mkdir()
    process = wrapper(
        Host(tmp_path / "empty"),
        "--run=r",
        "--expected-peak-gb=0.5",
        "--",
        "true",
        stderr=subprocess.PIPE,
    )

    assert process.wait(timeout=10) == leases.EXIT_CONFIGURATION


def test_a_refused_launch_starts_nothing(live_host: Host, tmp_path: Path):
    marker = tmp_path / "ran"
    process = wrapper(
        live_host,
        "--run=r",
        "--expected-peak-gb=99",
        "--",
        "touch",
        str(marker),
        stderr=subprocess.PIPE,
    )

    assert process.wait(timeout=10) == leases.EXIT_REFUSED
    assert not marker.exists()


def test_a_retry_replaces_the_lease_of_a_holder_that_is_gone(host: Host):
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    place_lease(host, "thm.wells.r1.json", container="wells", run="r1", pid=gone.pid)

    lease = acquire(host, "thm", "wells", "r1", 1.0)

    assert json.loads(lease.path.read_text())["boot_id"] == "boot-1"
    assert "holder_gone" in (host.leases / "removed.log").read_text()


def test_a_retry_is_refused_while_the_holder_lives(host: Host):
    place_lease(host, "thm.wells.r1.json", container="wells", run="r1", pid=os.getpid())

    with pytest.raises(Refused, match="still alive"):
        acquire(host, "thm", "wells", "r1", 1.0)


def test_a_lease_without_a_pid_is_not_taken_over(host: Host):
    place_lease(host, "thm.wells.r1.json", container="wells", run="r1")

    with pytest.raises(Refused, match="still alive"):
        acquire(host, "thm", "wells", "r1", 1.0)


def test_lease_and_usage_files_are_readable_by_other_users(host: Host, tmp_path: Path):
    """A launcher running as another user must be able to read what we write."""
    from solver_experiments import disk

    lease = acquire(host, "thm", "wells", "r1", 1.0)
    disk.write_usage(host, "thm", "wells", [tmp_path])

    assert lease.path.stat().st_mode & 0o777 == 0o644
    assert disk.usage_file(host, "thm", "wells").stat().st_mode & 0o777 == 0o644
