"""Per-cell budget of the first Newton update in the well columns.

Usage: budget_probe.py <run dir> <system a> <system b>   (first iterations, two dt)

For the captured update x, each well mass (M) and energy (E) row's (A x)_i is split by
the unknowns it acts on: the storage part of the well temperature entries (S.dT, from
the two dt), the remaining well temperature entries (K.dT), the well pressure entries
(dp), and everything else (other). The parts sum to b_i (about 0 below the top cell).
Also printed: the well pressure and temperature updates. Cells top first.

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


def part(a, rows, cols, x):
    sub = a[rows][:, cols]
    return sub @ x[cols]


def budget(a, s, x, dt):
    print(f"\n=== dt {dt:.0f}")
    n = a.shape[0]
    for label, ids in cp.WELLS.items():
        well = ids[0]
        order = cp.ORDER[0 if label == "inj" else 1]
        t_cols = cp.T_WELL[label]
        p_cols = cp.cols("pressure", "subdomain", well)
        rest = np.setdiff1d(np.arange(n), np.concatenate([t_cols, p_cols]))
        print(f"  {label}: dp [{fmt(x[p_cols][order])}]")
        print(f"  {label}: dT [{fmt(x[t_cols][order])}]")
        for name, key in (
            ("mass_balance_equation", "M"),
            ("energy_balance_equation", "E"),
        ):
            r = cp.rows(name, "subdomain", well)[order]
            sdt = part(s, r, t_cols, x)
            kdt = part(a, r, t_cols, x) - sdt
            print(f"    {key} S.dT  [{fmt(sdt)}]")
            print(f"    {key} K.dT  [{fmt(kdt)}]")
            print(f"    {key} dp    [{fmt(part(a, r, p_cols, x))}]")
            print(f"    {key} other [{fmt(part(a, r, rest, x))}]")


def main():
    run = wd.RUN / "linear_systems"
    a1, _, x1, _, dt1 = wd.load(run / f"system_{SYS_A:04d}.npz")
    a2, _, x2, _, dt2 = wd.load(run / f"system_{SYS_B:04d}.npz")
    budget(a1, cp.storage_part(a1, dt1, a2, dt2), x1, dt1)
    budget(a2, cp.storage_part(a2, dt2, a1, dt1), x2, dt2)


main()
