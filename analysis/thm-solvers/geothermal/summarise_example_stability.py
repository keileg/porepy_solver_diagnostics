"""Summary of the example runs, from their run.log.

Usage: python summarise.py <run directory> [...]

For each run: the outcome, the attempts spent on the well-opening step (the first step
of the shipped one-hour interval), and the iterations per step over the injection.
"""

import re
import sys
from pathlib import Path

STEP = re.compile(r"Time step #(\d+): dt=(\S+), time=(\S+) of (\S+), attempt=(\d+)")
ITERATION = re.compile(r"newton_solver: Iter (\d+)/")
FAILED = "Failed to solve the nonlinear problem"


def attempts(log: Path) -> list[dict]:
    rows: list[dict] = []
    for line in log.read_text().splitlines():
        if match := STEP.search(line):
            _, dt, time, end, attempt = match.groups()
            rows.append(
                dict(
                    dt=float(dt),
                    time=float(time),
                    end=float(end),
                    attempt=int(attempt),
                    iterations=0,
                    failed=False,
                )
            )
        elif rows and ITERATION.search(line):
            rows[-1]["iterations"] += 1
        elif rows and FAILED in line:
            rows[-1]["failed"] = True
    return rows


def summary(directory: str) -> str:
    rows = attempts(Path(directory) / "run.log")
    opening_start = next(i for i, row in enumerate(rows) if row["dt"] <= 3600.0)
    opening = [rows[opening_start]]
    for row in rows[opening_start + 1 :]:
        if row["attempt"] == 1:
            break
        opening.append(row)
    injection = [
        row for row in rows[opening_start + len(opening) :] if not row["failed"]
    ]
    later_failures = sum(row["failed"] for row in rows[opening_start + len(opening) :])
    its = [row["iterations"] for row in injection]
    tail = its[len(its) // 2 :]
    return (
        f"{directory:<22} attempts {len(rows):4d}  iterations {sum(r['iterations'] for r in rows):5d}  "
        f"opening: {len(opening)} attempts, passed at dt={opening[-1]['dt']:.0f} s "
        f"({opening[-1]['iterations']} its)  later failures {later_failures}  "
        f"injection steps {len(injection)}, its/step max {max(its, default=0)}, "
        f"second half {min(tail, default=0)}-{max(tail, default=0)}, "
        f"last dt {rows[-1]['dt']:.2e}, t {rows[-1]['time']:.3e} of {rows[-1]['end']:.3e}"
    )


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        print(summary(directory))
