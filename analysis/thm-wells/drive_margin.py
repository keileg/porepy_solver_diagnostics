"""How firmly does the wellhead pressure set the L1 well flow direction?

Usage: drive_margin.py <run dir> <system>

With the temperatures held as data, the non-energy part of the linearised system gives
the flow response to a uniform 1 K change of a well column (cells above the junction):
solve A[R, P] dx = -A[R, T] dT, R all rows but the energy balances, P all unknowns but
the temperatures. Printed per well: the change of the well-junction interface Darcy flux
per K, the converged flux of the first accepted opening step (telemetry), and their
ratio, the column temperature change that would cancel the drive.

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys

import numpy as np
import scipy.sparse.linalg as spla

import column_probe_lib as cp
import well_dive as wd

a, *_ = wd.load(wd.RUN / "linear_systems" / f"system_{int(sys.argv[2]):04d}.npz")
n = a.shape[0]
e_rows = np.concatenate(
    [
        np.asarray(e["indices"])
        for e in wd.DOFS["equations"]
        if e["name"] == "energy_balance_equation"
    ]
)
t_cols = np.concatenate(
    [
        np.asarray(e["indices"])
        for e in wd.DOFS["variables"]
        if e["name"] == "temperature"
    ]
)
rows = np.setdiff1d(np.arange(n), e_rows)
cols = np.setdiff1d(np.arange(n), t_cols)
assert rows.size == cols.size
lu = spla.splu(a[rows][:, cols].tocsc())
attempts = [x for x in wd.read_attempts(wd.RUN / "telemetry.jsonl") if x.iterations]
accepted = next(
    x for x in attempts if x.successful and x.start >= wd.T_OPEN - 1
).iterations[-1]
for label, (well, junc, wj, fj) in cp.WELLS.items():
    order = cp.ORDER[0 if label == "inj" else 1]
    coupled = cp.coupled_cells(label)
    last = max(int(np.nonzero(order == c)[0][0]) for c in coupled)
    dT = np.zeros(n)
    dT[cp.T_WELL[label][order[: last + 1]]] = 1.0
    dx = np.zeros(n)
    dx[cols] = lu.solve(-(a[rows] @ dT))
    flux_cols = cp.cols("interface_darcy_flux", "interface", wj)
    response = dx[flux_cols].sum()
    intf = next(i for i in accepted["wells"]["interfaces"] if i["interface_id"] == wj)
    q = float(np.sum(intf["variables"]["interface_darcy_flux"]["value"]))
    print(
        f"{label}: dq/dT {response:+.2e} per K | converged q {q:+.2e} | cancelling column change {q / response:+.2e} K"
    )
