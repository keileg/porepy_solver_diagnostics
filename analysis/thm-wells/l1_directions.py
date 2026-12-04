"""Per iteration of each L1 opening attempt: the sign of each well's column flow.

Usage: l1_directions.py <run dir>

Column flow = the fluid flux on the face just below the top cell and on the face above
the junction-coupled cells (telemetry, evaluated after the update). Printed as signs,
'+' upward, '-' downward, with the converged reference direction of the first accepted
opening attempt for comparison (injector should be '-', producer '+').
"""

import sys

import numpy as np

import well_dive as wd

attempts = [a for a in wd.read_attempts(wd.RUN / "telemetry.jsonl") if a.iterations]
opening = [a for a in attempts if a.start is not None and a.start >= wd.T_OPEN - 1][:8]


def column_sign(w):
    f = np.asarray(w["faces"]["fluid_flux"])
    fz = np.asarray(w["face_z"])
    interior = np.argsort(-fz)[1:-1]
    flows = f[interior]
    big = np.abs(flows) > 1e-3 * max(np.abs(f).max(), 1e-300)
    up, down = int(np.sum((flows > 0) & big)), int(np.sum((flows < 0) & big))
    return (
        "+"
        if up and not down
        else "-"
        if down and not up
        else f"{up}+{down}-"
        if up or down
        else "0"
    )


for a in opening:
    status = f"ok {a.dt:7.0f}s" if a.successful else "FAILED   "
    rows = []
    for it in a.iterations:
        rows.append("/".join(column_sign(w) for w in it["wells"]["wells"]))
    print(f"[{a.index}] {status} {len(a.iterations):2d} it: " + " ".join(rows))
