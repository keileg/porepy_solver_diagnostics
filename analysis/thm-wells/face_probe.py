"""Face flux changes of the first Newton update along the well columns.

Usage: face_probe.py <run dir> <system a> <system b>   (first iterations, two dt)

Each well mass/energy row reads  S.x (storage) + out - in + I (interface terms) = b.
With the storage part S recovered from the two dt (A = S/dt + K), the linearised change
of the downward face flux below cell k follows from the closed bottom end upwards:
f_{k-1} = S.x_k + f_k + I_k - b_k (f below the bottom cell is zero). Same for the energy
flux e. Printed per face, top face (the wellhead) first: the mass flux change f, the
energy flux change e, and e/f, the enthalpy the linearised step carries across the face.
For comparison, the energy-to-mass ratio of each cell's storage entries is printed per
cell (enthalpy-like, units as e/f).

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys

import numpy as np

import column_probe_lib as cp
import well_dive as wd

SYS_A, SYS_B = int(sys.argv[2]), int(sys.argv[3])


def fmt(v):
    return " ".join(f"{x:9.1e}" for x in v)


def faces(a, s, b, x, rows, own_cols):
    """Downward flux change at each face below the cells, top cell first, plus the
    inflow at the top face (first entry)."""
    n = a.shape[0]
    other = np.setdiff1d(np.arange(n), own_cols)
    stored = s[rows] @ x
    interface = a[rows][:, other] @ x[other]
    flux = np.zeros(rows.size + 1)  # flux[k+1] is below cell k; flux[0] the top face
    for k in range(rows.size - 1, -1, -1):
        flux[k] = stored[k] + flux[k + 1] + interface[k] - b[rows[k]]
    return flux


def analyse(a, s, b, x, dt):
    print(f"\n=== dt {dt:.0f}")
    for label, ids in cp.WELLS.items():
        well = ids[0]
        order = cp.ORDER[0 if label == "inj" else 1]
        own = np.concatenate([cp.T_WELL[label], cp.cols("pressure", "subdomain", well)])
        m = cp.rows("mass_balance_equation", "subdomain", well)[order]
        e = cp.rows("energy_balance_equation", "subdomain", well)[order]
        f = faces(a, s, b, x, m, own)
        g = faces(a, s, b, x, e, own)
        print(f"  {label}: dT    [{fmt(x[cp.T_WELL[label]][order])}]")
        print(f"  {label}: f     [{fmt(f)}]")
        print(f"  {label}: e     [{fmt(g)}]")
        print(f"  {label}: e/f   [{fmt(g / np.where(f == 0, np.nan, f))}]")


def main():
    run = wd.RUN / "linear_systems"
    a1, b1, x1, _, dt1 = wd.load(run / f"system_{SYS_A:04d}.npz")
    a2, b2, x2, _, dt2 = wd.load(run / f"system_{SYS_B:04d}.npz")
    analyse(a1, cp.storage_part(a1, dt1, a2, dt2), b1, x1, dt1)
    analyse(a2, cp.storage_part(a2, dt2, a1, dt1), b2, x2, dt2)


main()
