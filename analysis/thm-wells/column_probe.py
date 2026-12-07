"""Which Jacobian coupling makes the first Newton step shift the well column temperature?

Usage: column_probe.py <run dir> <system a> <system b>

Systems a and b must be first iterations of two opening attempts (same iterate, two
time steps), e.g. the 15 h and the 6750 s attempt. For each, the captured linear system
is re-solved after removing one coupling at a time, and the well temperature update is
printed per cell (binned to 8 for refined wells), top cell first:

  base       the captured system as is (checked against the captured update);
  -dM/dTw    well mass rows lose their well-temperature columns (buoyancy and density
             in the well's own mass balance);
  -dQ/dT     additionally, every flux-type well equation (well-junction darcy flux,
             junction-fracture well flux) and the junction mass rows lose all well and
             junction temperature columns: no mass equation sees the well temperatures;
  storage    the storage part of the well energy rows (recovered from the two time
             steps, since A(dt) = S/dt + K at the same iterate) is made 100 times
             stiffer, as if the well energy alone took a 100 times shorter step.

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

import well_dive as wd

SYS_A, SYS_B = int(sys.argv[2]), int(sys.argv[3])
WELLS = {"inj": (12, 14, 4, 6), "prod": (13, 15, 5, 7)}


def entries(kind, name, grid_kind, grid_id):
    for e in wd.DOFS[kind]:
        if (
            e["name"] == name
            and e["grid_kind"] == grid_kind
            and e["grid_id"] == grid_id
        ):
            return np.asarray(e["indices"])
    return np.array([], dtype=int)


def rows(name, grid_kind, grid_id):
    return entries("equations", name, grid_kind, grid_id)


def cols(name, grid_kind, grid_id):
    return entries("variables", name, grid_kind, grid_id)


def cell_order():
    """Top-first cell order of each well, from the well telemetry."""
    attempts = [a for a in wd.read_attempts(wd.RUN / "telemetry.jsonl") if a.iterations]
    it = next(a for a in attempts if a.start and a.start >= wd.T_OPEN - 1).iterations[0]
    return [np.argsort(-np.asarray(w["cell_z"])) for w in it["wells"]["wells"]]


ORDER = cell_order()
T_WELL = {k: cols("temperature", "subdomain", v[0]) for k, v in WELLS.items()}
T_JUNC = {k: cols("temperature", "subdomain", v[1]) for k, v in WELLS.items()}
M_WELL = np.concatenate(
    [rows("mass_balance_equation", "subdomain", v[0]) for v in WELLS.values()]
)
E_WELL = np.concatenate(
    [rows("energy_balance_equation", "subdomain", v[0]) for v in WELLS.values()]
)
FLUX_ROWS = np.concatenate(
    [rows("mass_balance_equation", "subdomain", v[1]) for v in WELLS.values()]
    + [rows("interface_darcy_flux_equation", "interface", v[2]) for v in WELLS.values()]
    + [rows("well_flux_equation", "interface", v[3]) for v in WELLS.values()]
)
T_ALL = np.concatenate(list(T_WELL.values()) + list(T_JUNC.values()))


def zero_block(a, r, c):
    a = a.tolil(copy=True)
    for i in r:
        for j in c:
            if a[i, j] != 0:
                a[i, j] = 0.0
    return a.tocsr()


def binned(v, bins=8):
    return v if v.size <= bins else v.reshape(bins, -1)[:, :].max(axis=1)


def profile(x):
    out = []
    for (label, _), order in zip(WELLS.items(), ORDER):
        dT = np.abs(x[T_WELL[label]])[order]
        out.append(
            f"{label} [{' '.join(f'{v:7.1e}' for v in binned(dT))}] J {abs(x[T_JUNC[label]][0]):.1e}"
        )
    return "   ".join(out)


def storage_part(a1, dt1, a2, dt2):
    return (a1 - a2) / (1.0 / dt1 - 1.0 / dt2) / dt1


def main():
    a1, b1, x1, _, dt1 = wd.load(wd.RUN / "linear_systems" / f"system_{SYS_A:04d}.npz")
    a2, b2, x2, _, dt2 = wd.load(wd.RUN / "linear_systems" / f"system_{SYS_B:04d}.npz")
    print(
        f"rhs differs between the two dt: {np.linalg.norm(b1 - b2) / np.linalg.norm(b1):.1e} (relative)"
    )
    for a, b, x, dt, other in (
        (a1, b1, x1, dt1, (a2, dt2)),
        (a2, b2, x2, dt2, (a1, dt1)),
    ):
        s = storage_part(a, dt, *other)
        k = a - s
        print(f"\n=== dt {dt:.0f}")
        base = spla.spsolve(a.tocsc(), b)
        print(
            f"  re-solve vs captured update: {np.linalg.norm(base - x) / np.linalg.norm(x):.1e}"
        )
        print(f"  {'base':9s} {profile(base)}")
        print(
            f"  {'-dM/dTw':9s} {profile(spla.spsolve(zero_block(a, M_WELL, T_ALL).tocsc(), b))}"
        )
        a_noq = zero_block(zero_block(a, M_WELL, T_ALL), FLUX_ROWS, T_ALL)
        print(f"  {'-dQ/dT':9s} {profile(spla.spsolve(a_noq.tocsc(), b))}")
        e_mask = sps.diags(np.isin(np.arange(a.shape[0]), E_WELL).astype(float))
        t_mask = sps.diags(np.isin(np.arange(a.shape[0]), T_ALL).astype(float))
        stiff = a + 99.0 * (e_mask @ s @ t_mask)
        print(f"  {'storage':9s} {profile(spla.spsolve(stiff.tocsc(), b))}")
        # Entries of one interior injector cell, a third down the column.
        order = ORDER[0]
        cell = order[len(order) // 3]
        m = rows("mass_balance_equation", "subdomain", 12)[cell]
        e = rows("energy_balance_equation", "subdomain", 12)[cell]
        p = cols("pressure", "subdomain", 12)[cell]
        t = T_WELL["inj"][cell]
        print(
            f"  injector cell {cell}: dM/dp {a[m, p]:.2e} dM/dT {a[m, t]:.2e} (storage {s[m, t]:.2e}) | "
            f"dE/dp {a[e, p]:.2e} dE/dT {a[e, t]:.2e} (storage {s[e, t]:.2e}, flux {k[e, t]:.2e})"
        )


main()
