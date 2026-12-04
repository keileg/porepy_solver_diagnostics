"""Does the first Newton update of an attempt overshoot the upstream temperature?

Usage: coso_overshoot.py <telemetry_main.jsonl> <first day> <last day>

L1 mechanism: a cell that starts the step at (near) zero flow lacks the q dh/dT anchor
in the first Jacobian, so the first update moves it by about CFL x (T_up - T), with CFL
the per-cell CFL of the step's flow; an anchored implicit upwind step moves it by
CFL / (1 + CFL) x (T_up - T), never past the upstream temperature.

Per cell, top first: r = dT1 / (T_up - T0), with T0 the start state, dT1 the first
iteration's increment (after the cap), and the upstream cell given by the direction of
the step's flow (face flux after iteration 1; positive taken as upward, as on L1).
Cells next to a junction split (no face to a neighbour) are skipped. Printed per
attempt and well: the cell with the largest r, its CFL0 (start state) and CFL1 (after
iteration 1), and the ratio r / CFL1 (about 1 without anchor, about 1/(1+CFL0) with it),
plus the number of cells with r > 1, i.e. overshooting their upstream temperature.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import attempts_starting_in, read_attempts  # noqa: E402

DAY = 86400.0


def overshoot(start_well, first_well):
    z = np.asarray(first_well["cell_z"])
    order = np.argsort(-z)
    z = z[order]
    t0 = np.asarray(start_well["variables"]["temperature"]["value"])[order]
    dt1 = np.asarray(first_well["variables"]["temperature"]["increment"])[order]
    cfl0 = np.asarray(start_well["cfl"])[order]
    cfl1 = np.asarray(first_well["cfl"])[order]
    face_z = np.asarray(first_well["face_z"])
    flux = np.asarray(first_well["faces"]["darcy_flux"])

    def face_between(k):
        """Flux on the single face between cells k and k+1, None if there is none."""
        between = np.nonzero((face_z < z[k]) & (face_z > z[k + 1]))[0]
        return flux[between[0]] if between.size == 1 else None

    rows = []
    for k in range(z.size):
        below = face_between(k) if k + 1 < z.size else None
        above = face_between(k - 1) if k > 0 else None
        if below is not None and below > 0:  # upward flow enters from the cell below
            upstream = k + 1
        elif above is not None and above < 0:  # downward flow enters from above
            upstream = k - 1
        else:
            continue
        gap = t0[upstream] - t0[k]
        if abs(gap) < 1e-6:
            continue
        rows.append((dt1[k] / gap, k, cfl0[k], cfl1[k]))
    return rows


def main():
    attempts = [a for a in read_attempts(sys.argv[1]) if a.iterations]
    for attempt in attempts_starting_in(
        attempts, float(sys.argv[2]), float(sys.argv[3])
    ):
        previous = [a for a in attempts if a.successful and a.index < attempt.index]
        if not previous:
            continue
        start = previous[-1].iterations[-1]
        first = attempt.iterations[0]
        status = f"ok {attempt.dt:7.1f}s" if attempt.successful else "FAILED    "
        parts = []
        for start_well, first_well in zip(
            start["wells"]["wells"], first["wells"]["wells"]
        ):
            rows = overshoot(start_well, first_well)
            if not rows:
                parts.append(f"{first_well['well_name']}: -")
                continue
            r, k, c0, c1 = max(rows)
            over = sum(1 for row in rows if row[0] > 1)
            parts.append(
                f"{first_well['well_name']}: r {r:7.2f} @{k} CFL0 {c0:7.1e} CFL1 {c1:7.1e} "
                f"r/CFL1 {r / c1:5.2f} over {over}"
            )
        print(
            f"[{attempt.index:3d}] {attempt.start / DAY:8.5f} d {status} {len(attempt.iterations):2d} it"
        )
        for part in parts:
            print("     " + part)


if __name__ == "__main__":
    main()
