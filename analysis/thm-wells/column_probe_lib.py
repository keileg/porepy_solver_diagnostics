"""Helpers shared by the column probes (from column_probe.py). Which Jacobian coupling makes the first Newton step shift the well column temperature?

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


def coupled_cells(label):
    """Local well cells coupled to the junction: the well pressures the well-junction
    interface flux rows depend on."""
    well, _, wj, _ = WELLS[label]
    a = wd.load(wd.RUN / "linear_systems" / "system_0000.npz")[0].tocsr()
    p_cols = cols("pressure", "subdomain", well)
    r = rows("interface_darcy_flux_equation", "interface", wj)
    used = np.unique(a[r].nonzero()[1])
    return [int(i) for i in np.nonzero(np.isin(p_cols, used))[0]]
