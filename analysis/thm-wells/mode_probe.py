"""Is the first-step column shift a near-null mode anchored only by heat storage?

Usage: mode_probe.py <run dir> <system a> <system b>   (first iterations, two dt)

For each of the two systems:
  base         well temperature update as captured;
  no-storage   the storage part of the well energy rows (recovered from the two dt)
               removed: if heat storage alone anchors the mode, the update explodes;
  no-buoyancy  every temperature dependence of the well and junction fluxes removed
               consistently: mass and flux-type rows lose their temperature columns, and
               the well energy rows keep only their storage part in the temperature
               columns. Heat then enters the column only by the enthalpy the
               pressure-driven flow carries;
  mode         the residual of the candidate mode itself: a uniform 1 K shift of the
               column above the junction, plus the pressure change that keeps the well
               mass rows balanced (least squares). Reported: its energy-row residual,
               against the storage part alone and against the energy rows' temperature
               entries times 1 K.

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

import column_probe_lib as cp
import well_dive as wd

SYS_A, SYS_B = int(sys.argv[2]), int(sys.argv[3])


def restrict(a, r, c):
    """Matrix with only the (r, c) block of a kept."""
    n = a.shape[0]
    rm = sps.diags(np.isin(np.arange(n), r).astype(float))
    cm = sps.diags(np.isin(np.arange(n), c).astype(float))
    return (rm @ a @ cm).tocsr()


def column_above_junction(label):
    """Local well cells above the upper junction-coupled cell, top first."""
    order = cp.ORDER[0 if label == "inj" else 1]
    coupled = cp.coupled_cells(label)
    top_coupled = min(int(np.nonzero(order == c)[0][0]) for c in coupled)
    return order[: top_coupled + 1]


def mode_residual(a, s, label):
    well = cp.WELLS[label][0]
    cells = column_above_junction(label)
    t_cols = cp.T_WELL[label][cells]
    p_cols = cp.cols("pressure", "subdomain", well)
    m_rows = cp.rows("mass_balance_equation", "subdomain", well)
    e_rows = cp.rows("energy_balance_equation", "subdomain", well)[cells]
    v = np.zeros(a.shape[0])
    v[t_cols] = 1.0
    # Pressure change that rebalances the mass rows (hydrostatic compensation).
    rhs = -(a @ v)[m_rows]
    dp, *_ = np.linalg.lstsq(a[m_rows][:, p_cols].toarray(), rhs, rcond=None)
    v[p_cols] = dp
    r = a @ v
    mass_left = np.abs(r[m_rows]).max()
    energy = np.abs(r[e_rows])
    storage = np.abs((s @ v)[e_rows])
    t_only = np.abs(a[e_rows][:, t_cols] @ np.ones(cells.size))
    return (
        f"{label}: {cells.size} cells; mass left {mass_left:.1e}; energy residual "
        f"median {np.median(energy):.1e} (storage {np.median(storage):.1e}, T entries alone "
        f"{np.median(t_only):.1e}); dp median {np.median(np.abs(dp)):.1e}"
    )


def main():
    a1, b1, x1, _, dt1 = wd.load(wd.RUN / "linear_systems" / f"system_{SYS_A:04d}.npz")
    a2, b2, x2, _, dt2 = wd.load(wd.RUN / "linear_systems" / f"system_{SYS_B:04d}.npz")
    for a, b, x, dt, (ao, dto) in (
        (a1, b1, x1, dt1, (a2, dt2)),
        (a2, b2, x2, dt2, (a1, dt1)),
    ):
        s = cp.storage_part(a, dt, ao, dto)
        print(f"\n=== dt {dt:.0f}")
        print(f"  {'base':11s} {cp.profile(x)}")
        s_well = restrict(s, cp.E_WELL, cp.T_ALL)
        try:
            y = spla.spsolve((a - s_well).tocsc(), b)
            print(f"  {'no-storage':11s} {cp.profile(y)}")
        except RuntimeError as error:
            print(f"  no-storage: singular ({error})")
        mass_type = np.concatenate([cp.M_WELL, cp.FLUX_ROWS])
        a_nb = a - restrict(a, mass_type, cp.T_ALL)
        e_block = restrict(a_nb, cp.E_WELL, cp.T_ALL)
        a_nb = a_nb - e_block + s_well
        print(f"  {'no-buoyancy':11s} {cp.profile(spla.spsolve(a_nb.tocsc(), b))}")
        for label in cp.WELLS:
            print("  mode " + mode_residual(a, s, label))


main()
