"""Per-cell evolution in each well, its junction and their interfaces.

Usage: well_cells.py <run dir> <attempt index> [max iterations]

For each iteration and well: row-scaled residuals per cell of the mass (M) and energy (E)
balance, top cell first, then the junction (J), the well-junction interface equations
(darcy D, enthalpy H, fourier F) on the two coupled cells, and the junction-fracture
interface equations (well flux Wq, well enthalpy flux Wh); then the raw Newton
temperature update per cell [K]; then the sign pattern of the well face fluxes against
the accepted reference (+ same, - reversed), top face first.
Numbers are printed as log10 rounded (e.g. -3 = 1e-3; '.' below 1e-8).

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys

import numpy as np

import well_dive as wd

attempt_index = int(sys.argv[2])
max_its = int(sys.argv[3]) if len(sys.argv) > 3 else 99

WELLS = {
    "inj": {"well": 12, "junc": 14, "wj": 4, "fj": 6},
    "prod": {"well": 13, "junc": 15, "wj": 5, "fj": 7},
}


def rows(kind_name, grid_kind, grid_id):
    for e in wd.DOFS["equations"]:
        if (
            e["name"] == kind_name
            and e["grid_kind"] == grid_kind
            and e["grid_id"] == grid_id
        ):
            return np.asarray(e["indices"])
    return np.array([], dtype=int)


def cols(name, grid_kind, grid_id):
    for e in wd.DOFS["variables"]:
        if (
            e["name"] == name
            and e["grid_kind"] == grid_kind
            and e["grid_id"] == grid_id
        ):
            return np.asarray(e["indices"])
    return np.array([], dtype=int)


def lg(values):
    out = []
    for v in np.atleast_1d(values):
        out.append("." if v < 1e-8 else f"{int(np.round(np.log10(v))):d}")
    return " ".join(f"{s:>3s}" for s in out)


def binned(values, bins=8):
    """Maximum over equal consecutive groups of cells, so 80 cells print as 8."""
    values = np.asarray(values)
    if values.size <= bins:
        return values
    return values.reshape(bins, -1).max(axis=1)


def main():
    attempts = [a for a in wd.read_attempts(wd.RUN / "telemetry.jsonl") if a.iterations]
    flat = [(a, k, it) for a in attempts for k, it in enumerate(a.iterations)]
    start = next(i for i, (a, _, _) in enumerate(flat) if a.start >= wd.T_OPEN - 1)
    paths = sorted((wd.RUN / "linear_systems").glob("system_*.npz"))
    reference = next(a for a in attempts if a.successful and a.start >= wd.T_OPEN - 1)
    ref_wells = reference.iterations[-1]["wells"]["wells"]
    for (a, k, it), path in zip(flat[start:], paths):
        if a.index != attempt_index or k >= max_its:
            continue
        A, b, x, *_ = wd.load(path)
        rs = wd.row_scaled(A, b)
        print(
            f"--- iteration {k + 1}  (res_abs {it['convergence_info']['res_abs']['norm']:.1e})"
        )
        for w_idx, (label, ids) in enumerate(WELLS.items()):
            w = ids["well"]
            order = np.argsort(-np.asarray(it["wells"]["wells"][w_idx]["cell_z"]))
            M = rs[rows("mass_balance_equation", "subdomain", w)][order]
            E = rs[rows("energy_balance_equation", "subdomain", w)][order]
            JM = rs[rows("mass_balance_equation", "subdomain", ids["junc"])]
            JE = rs[rows("energy_balance_equation", "subdomain", ids["junc"])]
            D = rs[rows("interface_darcy_flux_equation", "interface", ids["wj"])]
            H = rs[rows("interface_enthalpy_flux_equation", "interface", ids["wj"])]
            F = rs[rows("interface_fourier_flux_equation", "interface", ids["wj"])]
            Wq = rs[rows("well_flux_equation", "interface", ids["fj"])]
            Wh = rs[rows("well_enthalpy_flux_equation", "interface", ids["fj"])]
            dT = np.abs(x[cols("temperature", "subdomain", w)])[order]
            dTj = np.abs(x[cols("temperature", "subdomain", ids["junc"])])
            f = np.asarray(it["wells"]["wells"][w_idx]["faces"]["darcy_flux"])
            fr = np.asarray(ref_wells[w_idx]["faces"]["darcy_flux"])
            fz = np.asarray(it["wells"]["wells"][w_idx]["face_z"])
            mask = np.abs(fr) > 0
            face_order = np.argsort(-fz[mask])
            agree = (np.sign(f[mask]) * np.sign(fr[mask]))[face_order]
            signs = (
                f"{int(np.sum(agree < 0))}/{agree.size} reversed"
                if agree.size > 9
                else "".join("+" if a > 0 else "-" for a in agree)
            )
            M, E, dT = binned(M), binned(E), binned(dT)
            print(
                f"  {label:4s} M[{lg(M)}] J {lg(JM)} | E[{lg(E)}] J {lg(JE)} | D {lg(D)} H {lg(H)} F {lg(F)} | Wq {lg(Wq)} Wh {lg(Wh)}"
            )
            print(
                f"       dT[{' '.join(f'{v:7.1e}' for v in dT)}] J {dTj[0]:.1e}   flow {signs}"
            )


main()
