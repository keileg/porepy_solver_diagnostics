"""Do Coso's opening attempts show L1's first-iteration column shift?

Usage: coso_column_shift.py <telemetry_main.jsonl> <first day> <last day>

L1 finding: when a column starts a step at (near) zero flow, the first Newton update
shifts the temperature of the column above the junction uniformly, by about
(temperature step between neighbouring cells) x (per-cell CFL of the step's flow),
because the energy rows lack q dh/dT. With flow at the start, the upwind chain from the
inflow end anchors the column.

Per attempt in the window, and per well (top cell first):
  CFL0   the per-cell CFL of the state the attempt starts from (the last iteration of
         the previous successful attempt), maximum over the well's cells;
  CFL1   the same after the first iteration;
  dT1    the first iteration's temperature increment per cell (after the cap; '*' marks
         a cell put on a temperature bound), and 'J' the junction(s);
  unif   over the cells above the (upper) junction, excluding the top cell: the smallest
         over the largest |dT1| (1 = perfectly uniform), with the sign agreement;
  pred   neighbouring-cell temperature step (median, start state) x CFL1, the L1 scale.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import TEMPERATURE_BOUNDS, attempts_starting_in, read_attempts  # noqa: E402

DAY = 86400.0


def at_bound(values):
    lo, hi = TEMPERATURE_BOUNDS
    return [abs(v - lo) < 0.1 or abs(v - hi) < 0.1 for v in values]


def junction_depths(iteration, well):
    wells = iteration["wells"]
    depth = {j["domain_id"]: j["z"] for j in wells["junctions"]}
    return sorted(
        (
            depth[i["subdomain_ids"][1]]
            for i in wells["interfaces"]
            if i["codim"] == 1 and i["subdomain_ids"][0] == well["domain_id"]
        ),
        reverse=True,
    )


def describe(start_well, first_well, iteration):
    z = np.asarray(first_well["cell_z"])
    order = np.argsort(-z)
    temp0 = np.asarray(start_well["variables"]["temperature"]["value"])[order]
    dT = np.asarray(first_well["variables"]["temperature"]["increment"])[order]
    values = np.asarray(first_well["variables"]["temperature"]["value"])[order]
    clipped = at_bound(values)
    cfl0 = max(start_well["cfl"])
    cfl1 = max(first_well["cfl"])
    junctions = junction_depths(iteration, first_well)
    above = np.nonzero(z[order] > junctions[0])[0] if junctions else np.arange(z.size)
    interior = above[1:]
    if interior.size:
        a = np.abs(dT[interior])
        unif = a.min() / max(a.max(), 1e-300)
        same_sign = np.all(np.sign(dT[interior]) == np.sign(dT[interior][0]))
    else:
        unif, same_sign = np.nan, False
    step = np.median(np.abs(np.diff(temp0)))
    cells = (
        " ".join(
            f"{v:+8.1e}{'*' if c else ' '}"
            + ("|J" if k == above[-1] and junctions else "")
            for k, (v, c) in enumerate(zip(dT, clipped))
        )
        if above.size
        else ""
    )
    return (
        f"CFL0 {cfl0:8.1e} CFL1 {cfl1:8.1e} unif {unif:4.2f}{'=' if same_sign else '~'} "
        f"pred {step * cfl1:8.1e} | {cells}"
    )


def main():
    attempts = [a for a in read_attempts(sys.argv[1]) if a.iterations]
    window = attempts_starting_in(attempts, float(sys.argv[2]), float(sys.argv[3]))
    for attempt in window:
        previous = [a for a in attempts if a.successful and a.index < attempt.index]
        if not previous:
            continue
        start = previous[-1].iterations[-1]
        first = attempt.iterations[0]
        status = f"ok {attempt.dt:7.1f}s" if attempt.successful else "FAILED    "
        print(
            f"[{attempt.index:3d}] {attempt.start / DAY:8.5f} d {status} {len(attempt.iterations):2d} it"
        )
        for start_well, first_well in zip(
            start["wells"]["wells"], first["wells"]["wells"]
        ):
            print(
                f"   {first_well['well_name']:8s} {describe(start_well, first_well, first)}"
            )


main()
