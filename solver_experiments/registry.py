"""The registry of runs: one JSON line per event in ``runs/<container>.jsonl``.

Each container appends to its own file in the exchange clone, so agents never write
the same file. A run has a ``running`` line when it starts and a final line when it
ends; the latest line of a run is its state. Agents commit and push the files at sync
points. Nothing here touches git.

"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

RUNNING = "running"
INTERRUPTED = "interrupted"


def registry_file(exchange: Path, container: str) -> Path:
    return exchange / "runs" / f"{container}.jsonl"


def read_events(path: Path) -> list[dict[str, Any]]:
    """The events in ``path``; a missing file or a line that is not JSON is skipped."""
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def read_all_events(exchange: Path) -> list[dict[str, Any]]:
    """The events of every container, in file order."""
    return [
        event
        for path in sorted((exchange / "runs").glob("*.jsonl"))
        for event in read_events(path)
    ]


def append_event(exchange: Path, container: str, event: dict[str, Any]) -> None:
    """Append one line, after a newline if a crash left the last line unfinished."""
    path = registry_file(exchange, container)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = path.read_bytes() if path.exists() else b""
    unfinished = bool(content) and not content.endswith(b"\n")
    with path.open("a") as stream:
        stream.write(
            ("\n" if unfinished else "") + json.dumps(event, sort_keys=True) + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())


def latest_by_run(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The latest event of each run, keyed by run name."""
    return {event["run"]: event for event in events if "run" in event}


def is_resumable(events: list[dict[str, Any]], run: str) -> bool:
    """Whether the latest line of ``run`` says it stopped before it finished.

    A launch under such a name continues the run, so its output is already counted.
    A finished run launched again under its name is a new run.

    """
    latest = latest_by_run(events).get(run)
    return latest is not None and latest.get("status") in (INTERRUPTED, "failed")


def measured_peak_gb(
    events: list[dict[str, Any]], case: str | None, grid_multiplier: float | None
) -> float | None:
    """The largest measured peak of runs of this case and grid, or None.

    An unlabelled run (no case) has no peers to measure against.

    """
    if case is None:
        return None
    peaks = [
        event["measured_peak_gb"]
        for event in events
        if event.get("case") == case
        and event.get("grid_multiplier") == grid_multiplier
        and event.get("measured_peak_gb") is not None
    ]
    return max(peaks) if peaks else None


def expected_disk_bytes(
    events: list[dict[str, Any]], case: str | None, grid_multiplier: float | None
) -> int | None:
    """The largest output of runs of this case and grid, or None if unlabelled."""
    if case is None:
        return None
    sizes = [
        event["disk_bytes"]
        for event in events
        if event.get("case") == case
        and event.get("grid_multiplier") == grid_multiplier
        and event.get("disk_bytes") is not None
    ]
    return max(sizes) if sizes else None


def mark_interrupted(
    exchange: Path, container: str, boot_id: str, live_runs: set[str], ended_at: str
) -> list[str]:
    """Close the runs of this container that a reset left as ``running``.

    A run is interrupted if its latest line says ``running`` for another boot and no
    lease of this container is held for it.

    Returns:
        The names of the runs marked.

    """
    latest = latest_by_run(read_events(registry_file(exchange, container)))
    marked = []
    for run, event in latest.items():
        if (
            event.get("status") == RUNNING
            and event.get("boot_id") != boot_id
            and run not in live_runs
        ):
            append_event(
                exchange,
                container,
                {**event, "status": INTERRUPTED, "ended_at": ended_at},
            )
            marked.append(run)
    return marked
