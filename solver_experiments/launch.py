"""Launch a run under a lease, with disk accounting and the registry of runs.

Around :func:`leases.run_with_lease` this does what the THM project adds to the host
protocol: it marks the runs a reset interrupted, refuses a launch the disk budget does
not allow, takes the first run's expected peak from earlier measurements, and records
each run in ``runs/<container>.jsonl`` of the exchange clone (``THM_EXCHANGE_DIR``).

"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
from pathlib import Path
from typing import Any

from solver_experiments import disk, leases, registry
from solver_experiments.leases import (
    EXIT_CONFIGURATION,
    EXIT_REFUSED,
    EXIT_USAGE,
    EXIT_WRAPPER_FAILED,
    ConfigurationError,
    Host,
    Refused,
    UsageError,
    format_time,
)


def exchange_directory(option: Path | None) -> Path:
    path = option or (
        Path(os.environ["THM_EXCHANGE_DIR"])
        if "THM_EXCHANGE_DIR" in os.environ
        else None
    )
    if path is None:
        raise ConfigurationError("set THM_EXCHANGE_DIR or give --exchange-directory")
    return path


def live_runs(host: Host, container: str) -> set[str]:
    """The runs of ``container`` that hold a lease from this boot."""
    boot_id = host.boot_id()
    held = (leases.read_lease(path) for path in leases.lease_files(host))
    return {
        lease["run"]
        for lease in held
        if lease and lease["container"] == container and lease["boot_id"] == boot_id
    }


def run_resumed_from(data_path: Path | None) -> Any:
    """``resumed_from`` of the run's ``run.json``, wherever the record keeps it."""
    if data_path is None:
        return None
    try:
        record = json.loads((data_path / "run.json").read_text())
    except (OSError, ValueError):
        return None
    return record.get("provenance", {}).get("resumed_from", record.get("resumed_from"))


def status_of(child_code: int) -> str:
    if child_code == 0:
        return "done"
    return registry.INTERRUPTED if child_code < 0 else "failed"


def launch(
    host: Host,
    exchange: Path,
    project: str,
    container: str,
    run: str,
    command: list[str],
    expected_peak_gb: float | None = None,
    case: str | None = None,
    grid_multiplier: float | None = None,
    data_path: Path | None = None,
    roots: list[Path] | None = None,
) -> int:
    """Launch ``command`` as ``run``; return the wrapper's exit code.

    Raises:
        UsageError, ConfigurationError, Refused: Nothing was started.

    """
    leases.check_name("run", run)
    registry.mark_interrupted(
        exchange,
        container,
        host.boot_id(),
        live_runs(host, container),
        format_time(host.now()),
    )
    events = registry.read_all_events(exchange)
    resume = registry.is_resumable(
        registry.read_events(registry.registry_file(exchange, container)), run
    )
    if expected_peak_gb is None:
        expected_peak_gb = registry.measured_peak_gb(events, case, grid_multiplier)
    if expected_peak_gb is None:
        raise UsageError(
            "no measured peak for this case and grid: give --expected-peak-gb"
        )
    warning = check_disk(
        host, project, container, resume, events, case, grid_multiplier, roots
    )

    def record_start() -> None:
        registry.append_event(
            exchange,
            container,
            {
                "run": run,
                "container": container,
                "case": case,
                "grid_multiplier": grid_multiplier,
                "status": registry.RUNNING,
                "expected_peak_gb": expected_peak_gb,
                "data_path": None if data_path is None else str(data_path),
                "boot_id": host.boot_id(),
                "launched_at": format_time(host.now()),
                **({"warning": warning} if warning else {}),
            },
        )

    extra = {"case": case, "grid_multiplier": grid_multiplier, "pid": os.getpid()}
    code, child_code = leases.run_with_lease(
        host,
        project,
        container,
        run,
        expected_peak_gb,
        command,
        {key: value for key, value in extra.items() if value is not None},
        on_started=record_start,
    )
    record_end(host, exchange, container, run, child_code, data_path, roots, project)
    return code


def check_disk(
    host, project, container, resume, events, case, grid_multiplier, roots
) -> str | None:
    """Refuse or warn according to the disk budget; return the warning, if any."""
    if not roots:
        return None
    disk.write_usage(host, project, container, roots)
    verdict = disk.judge(
        disk.project_bytes(host, project),
        leases.read_limits(host, project)["disk_gb"],
        registry.expected_disk_bytes(events, case, grid_multiplier),
        resume=resume,
    )
    if verdict.refuse:
        raise Refused(verdict.refuse)
    if verdict.warning:
        print(f"warning: {verdict.warning}", file=sys.stderr)
    return verdict.warning


def record_end(
    host, exchange, container, run, child_code, data_path, roots, project
) -> None:
    """Write the final registry line and refresh the usage file."""
    started = registry.latest_by_run(
        registry.read_events(registry.registry_file(exchange, container))
    )[run]
    launched = leases.parse_time(started["launched_at"])
    ended = host.now()
    if roots:
        disk.write_usage(host, project, container, roots)
    registry.append_event(
        exchange,
        container,
        {
            **started,
            "status": status_of(child_code),
            "exit_code": child_code,
            "measured_peak_gb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            / 1024**2,
            "wall_seconds": (ended - launched).total_seconds(),
            "disk_bytes": None if data_path is None else disk.tree_bytes(data_path),
            "resumed_from": run_resumed_from(data_path),
            "ended_at": format_time(ended),
        },
    )


def main(arguments: list[str]) -> int:
    """Command line: ``launch`` the command given after ``--``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--expected-peak-gb", type=float)
    parser.add_argument("--case")
    parser.add_argument("--grid-multiplier", type=float)
    parser.add_argument("--data-path", type=Path, help="the run's output directory")
    parser.add_argument("--results-roots", type=Path, help="file listing the roots")
    parser.add_argument("--wrapper", help="program that runs the command")
    parser.add_argument("--host-directory", type=Path)
    parser.add_argument("--exchange-directory", type=Path)
    split = arguments.index("--") if "--" in arguments else len(arguments)
    options = parser.parse_args(arguments[:split])
    command = arguments[split + 1 :]
    host = Host() if options.host_directory is None else Host(options.host_directory)
    try:
        if not command:
            raise UsageError("no command given after --")
        exchange = exchange_directory(options.exchange_directory)
        roots_file = options.results_roots or (
            exchange / "config" / f"results_roots.{options.container}.txt"
        )
        return launch(
            host,
            exchange,
            options.project,
            options.container,
            options.run,
            ([options.wrapper] if options.wrapper else []) + command,
            options.expected_peak_gb,
            options.case,
            options.grid_multiplier,
            None if options.data_path is None else options.data_path.resolve(),
            disk.read_roots(roots_file),
        )
    except Refused as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    except UsageError as error:
        print(f"usage: {error}", file=sys.stderr)
        return EXIT_USAGE
    except ConfigurationError as error:
        print(f"configuration: {error}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except OSError as error:
        print(f"wrapper failed: {error}", file=sys.stderr)
        return EXIT_WRAPPER_FAILED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
