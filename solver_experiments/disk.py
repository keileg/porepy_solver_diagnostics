"""Disk accounting for a project's results, against the host's ``limits.json``.

A launcher sums the results roots of its container and writes the sum to
``usage/<project>.<container>.json`` (protocol section 7). The project's total is the
sum of its containers' files. Crossing 80 % of the limit is a warning, 100 % refuses a
launch, as does a run whose expected output would cross it.

"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from solver_experiments.leases import (
    PROTOCOL_VERSION,
    Host,
    format_time,
    write_atomically,
)

WARNING_FRACTION = 0.8
GB = 1024**3
SHARED_REFERENCE = Path("/shared/reference")
"""Reference data the containers of a project share; one copy, counted once."""


def read_roots(path: Path) -> list[Path]:
    """The paths in ``path``, one per line; blank and ``#`` lines are skipped."""
    if not path.exists():
        return []
    lines = (line.strip() for line in path.read_text().splitlines())
    return [Path(line) for line in lines if line and not line.startswith("#")]


def tree_bytes(root: Path) -> int:
    """The bytes of the files below ``root``, as ``du -sb`` counts them; 0 if absent."""
    total = 0
    for directory, _, names in os.walk(root):
        for name in names:
            try:
                total += (Path(directory) / name).lstat().st_size
            except OSError:
                continue
    return total


def usage_file(host: Host, project: str, container: str) -> Path:
    return host.directory / "usage" / f"{project}.{container}.json"


def write_usage(host: Host, project: str, container: str, roots: list[Path]) -> int:
    """Measure ``roots``, write the container's usage file, return the total bytes."""
    sizes = {str(root): tree_bytes(root) for root in roots}
    total = sum(sizes.values())
    path = usage_file(host, project, container)
    path.parent.mkdir(exist_ok=True)
    write_atomically(
        path,
        json.dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "project": project,
                "container": container,
                "timestamp": format_time(host.now()),
                "total_bytes": total,
                "roots": sizes,
            }
        ),
    )
    return total


def project_bytes(
    host: Host, project: str, shared_reference: Path = SHARED_REFERENCE
) -> int:
    """The sum of the project's usage files, stale ones included, and the shared
    reference data (0 if there is none)."""
    total = tree_bytes(shared_reference)
    for path in (host.directory / "usage").glob(f"{project}.*.json"):
        try:
            total += int(json.loads(path.read_text())["total_bytes"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return total


@dataclass
class DiskVerdict:
    refuse: str | None = None
    warning: str | None = None


def judge(
    used_bytes: int,
    limit_gb: float,
    expected_bytes: int | None = None,
    resume: bool = False,
) -> DiskVerdict:
    """Decide whether a launch may start, given the project's use of its disk budget.

    A resume of a registered run is never refused: its output is already counted, and
    refusing it would strand the run.

    """
    limit = limit_gb * GB
    verdict = DiskVerdict()
    if used_bytes >= WARNING_FRACTION * limit:
        verdict.warning = (
            f"project results use {used_bytes / GB:.1f} of {limit_gb:g} GB"
        )
    if resume:
        return verdict
    if used_bytes >= limit:
        verdict.refuse = f"project results use {used_bytes / GB:.1f} of {limit_gb:g} GB"
    elif expected_bytes is not None and used_bytes + expected_bytes > limit:
        verdict.refuse = (
            f"expected output {expected_bytes / GB:.1f} GB would take the project's "
            f"results ({used_bytes / GB:.1f} GB) past {limit_gb:g} GB"
        )
    return verdict
