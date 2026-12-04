"""Opening behaviour of L1 runs: attempts, iterations and well flow directions.

Usage: sweep_report.py <run output dir> [max attempts]

Per attempt from the opening on: outcome, dt, iteration count, the number of
iterations in which the cap put a well temperature on a bound, and per iteration the
column flow direction of each well (injector/producer): '+' up, '-' down, 'a+b-' split
(a faces up, b down; only faces above 1e-3 of the well's largest flux counted), '0'
none. The expected pattern is '-/+'. Then the accepted wellhead fluid flux of each
well at the first accepted step.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cases/coso/analysis"))
from well_records import read_attempts  # noqa: E402

T_OPEN = 236520000.0
BOUNDS = (273.16, 647.0)


def column_sign(well):
    f = np.asarray(well["faces"]["fluid_flux"])
    fz = np.asarray(well["face_z"])
    interior = f[np.argsort(-fz)[1:-1]]
    big = np.abs(interior) > 1e-3 * max(np.abs(f).max(), 1e-300)
    up, down = int(np.sum((interior > 0) & big)), int(np.sum((interior < 0) & big))
    if up and not down:
        return "+"
    if down and not up:
        return "-"
    return f"{up}+{down}-" if up or down else "0"


def capped(iteration):
    return any(
        min(abs(v - BOUNDS[0]), abs(v - BOUNDS[1])) < 0.1
        for w in iteration["wells"]["wells"]
        for v in w["variables"]["temperature"]["value"]
    )


def wellhead_flux(well):
    f = np.asarray(well["faces"]["fluid_flux"])
    return f[int(np.argmax(well["face_z"]))]


def main():
    run = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    attempts = [a for a in read_attempts(run / "telemetry.jsonl") if a.iterations]
    opening = [a for a in attempts if a.start >= T_OPEN - 1][:limit]
    for a in opening:
        status = f"ok {a.dt:7.0f}s" if a.successful else "FAILED   "
        dirs = " ".join(
            "/".join(column_sign(w) for w in it["wells"]["wells"])
            for it in a.iterations
        )
        caps = sum(capped(it) for it in a.iterations)
        print(
            f"  [{a.index}] {status} {len(a.iterations):2d} it, capped {caps:2d}: {dirs}"
        )
    first_ok = next((a for a in opening if a.successful), None)
    if first_ok is not None:
        wells = first_ok.iterations[-1]["wells"]["wells"]
        print(
            "  accepted wellhead flux: "
            + ", ".join(f"{w['well_name']} {wellhead_flux(w):+.2e}" for w in wells)
        )


if __name__ == "__main__":
    main()
