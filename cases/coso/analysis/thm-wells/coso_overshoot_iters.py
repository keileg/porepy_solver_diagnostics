"""Per-iteration version of coso_overshoot.py, for the failed attempts and their retries.

Usage: coso_overshoot_iters.py <telemetry_main.jsonl> <first day> <last day>

Iteration k's state is iteration k-1's record (the previous attempt's last for k = 1).
Cells with an upstream gap under 1 K are skipped. Per iteration and producer: the
largest r over the cells, CFL before (anchor) and after (step) at that cell, the
predicted r = CFL_after / (1 + CFL_before), and the number of cells with r > 1; '*' if
any well temperature of the iteration was put on a bound by the cap.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import (
    PRODUCERS,
    TEMPERATURE_BOUNDS,
    attempts_starting_in,
    read_attempts,
)  # noqa: E402

import coso_overshoot as co  # noqa: E402


def overshoot(before, after):
    rows = []
    for r, k, c0, c1 in co.overshoot(before, after):
        z = np.asarray(after["cell_z"])
        order = np.argsort(-z)
        t0 = np.asarray(before["variables"]["temperature"]["value"])[order]
        dT = np.asarray(after["variables"]["temperature"]["increment"])[order]
        if abs(dT[k] / r) >= 1.0:
            rows.append((r, k, c0, c1))
    return rows


def clipped(iteration):
    lo, hi = TEMPERATURE_BOUNDS
    return any(
        abs(v - lo) < 0.1 or abs(v - hi) < 0.1
        for w in iteration["wells"]["wells"]
        for v in w["variables"]["temperature"]["value"]
    )


def main():
    attempts = [a for a in read_attempts(sys.argv[1]) if a.iterations]
    for attempt in attempts_starting_in(
        attempts, float(sys.argv[2]), float(sys.argv[3])
    ):
        previous = [a for a in attempts if a.successful and a.index < attempt.index]
        if not previous:
            continue
        status = f"ok {attempt.dt:6.1f}s" if attempt.successful else "FAILED"
        print(f"[{attempt.index:3d}] {status}")
        states = [previous[-1].iterations[-1]] + attempt.iterations
        for k in range(1, len(states)):
            parts = []
            for name in PRODUCERS:
                b = next(
                    w for w in states[k - 1]["wells"]["wells"] if w["well_name"] == name
                )
                a = next(
                    w for w in states[k]["wells"]["wells"] if w["well_name"] == name
                )
                rows = overshoot(b, a)
                if not rows:
                    parts.append(f"{name} -")
                    continue
                r, cell, c0, c1 = max(rows)
                over = sum(1 for row in rows if row[0] > 1)
                parts.append(
                    f"{name} r {r:8.2f} @{cell} CFL {c0:7.1e}->{c1:7.1e} pred {c1 / (1 + c0):8.2f} over {over}"
                )
            print(
                f"   it {k:2d}{'*' if clipped(states[k]) else ' '} " + " | ".join(parts)
            )


main()
