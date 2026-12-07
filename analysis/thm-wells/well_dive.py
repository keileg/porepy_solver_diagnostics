"""Well dive on captured L1 linear systems plus telemetry.

Usage: well_dive.py <run output dir> [cond]

Pairs each captured system (one per Newton iteration in the capture window) with its
telemetry iteration record, then prints per iteration:
  A. row-scaled residual maxima per group (wells, junctions, their interfaces, the rest)
     and, within the well groups, per equation;
  B. the unscaled Newton update maxima per group and variable (before the cap);
  C. well flow: faces whose sign differs from the accepted solution, and the smallest
     |flux| / |accepted flux| over each well's faces.
With 'cond': conditioning of the full scaled system and of the well block.

Row-scaled residual of row i: |b_i| / max_j |A_ij|, the size of the residual relative to
the terms forming it, in units of the row's unknowns.

Regenerating the systems. The captured systems of three L1 runs (the 15 h dive and the
two increment-tolerance 1e-5 runs, 100 m and 10 m wells; 2.4 GB) were deleted to save
disk, only each run's ``dof_map.json`` stays. They are a deterministic function of the
run's saved opening state (``state_236520000s.npz``, kept): restarting from it with the
same settings and ``--capture-window 236520000 236574000`` writes the same systems, as the
restart check of the 15 h dive showed. ``regenerate_systems.py dive|inc-100m|inc-10m``
does this (about 40 minutes, single thread, about 1 GB of memory) and prints the new run
directory, which is the ``<run output dir>`` argument of these scripts. It holds the
telemetry of the restarted run next to the systems.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cases/coso/analysis"))
from well_records import read_attempts  # noqa: E402

RUN = Path(sys.argv[1])
T_OPEN = 236520000.0
SYSTEMS = RUN / "linear_systems"
NO_SYSTEMS = (
    f"No captured systems in {SYSTEMS}. They were deleted to save disk and can be "
    "regenerated: see the docstring of well_dive.py and regenerate_systems.py."
)
if not any(SYSTEMS.glob("system_*.npz")):
    sys.exit(NO_SYSTEMS)
DOFS = json.loads((SYSTEMS / "dof_map.json").read_text())

# Grid ids (from the well telemetry): subdomains 12/13 wells, 14/15 junctions;
# interfaces 4/5 well-junction (codim 1), 6/7 fracture-junction (codim 2).
GROUPS = {
    ("subdomain", 12): "inj.well",
    ("subdomain", 14): "inj.junc",
    ("interface", 4): "inj.w-j",
    ("interface", 6): "inj.f-j",
    ("subdomain", 13): "prod.well",
    ("subdomain", 15): "prod.junc",
    ("interface", 5): "prod.w-j",
    ("interface", 7): "prod.f-j",
    ("subdomain", 0): "matrix",
    ("subdomain", 1): "frac1",
    ("subdomain", 2): "frac2",
}
WELL_GROUPS = [g for g in GROUPS.values() if g.startswith(("inj", "prod"))]


def group_of(entry):
    key = (entry["grid_kind"], entry["grid_id"])
    if key in GROUPS:
        return GROUPS[key]
    return "other.intf" if entry["grid_kind"] == "interface" else "other.sd"


def index_by(kind):
    """{(group, name): indices} for equations or variables."""
    out = defaultdict(list)
    for e in DOFS[kind]:
        out[(group_of(e), e["name"])].extend(e["indices"])
    return {k: np.asarray(v) for k, v in out.items()}


ROWS = index_by("equations")
COLS = index_by("variables")
ALL_GROUPS = sorted(
    {g for g, _ in ROWS} | {g for g, _ in COLS},
    key=lambda g: (list(GROUPS.values()).index(g) if g in GROUPS.values() else 99),
)


def load(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path}: {NO_SYSTEMS}")
    z = np.load(path)
    a = sps.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return a, z["rhs"], z["solution"], float(z["time"]), float(z["dt"])


def row_scaled(a, b):
    row_max = abs(a).max(axis=1).toarray().ravel()
    return np.abs(b) / np.maximum(row_max, np.finfo(float).tiny)


def group_max(values, index):
    out = defaultdict(float)
    for (g, name), idx in index.items():
        if idx.size:
            out[g] = max(out[g], float(np.max(values[idx])))
    return out


def by_name_max(values, index, groups):
    out = {}
    for (g, name), idx in index.items():
        if g in groups and idx.size:
            out[(g, name)] = float(np.max(values[idx]))
    return out


def flow_table(iteration, reference):
    """Per well: faces with a sign opposite to the reference, min |flux|/|ref|."""
    out = []
    for w, r in zip(iteration["wells"]["wells"], reference["wells"]["wells"]):
        f = np.asarray(w["faces"]["darcy_flux"])
        fr = np.asarray(r["faces"]["darcy_flux"])
        mask = np.abs(fr) > 0
        flipped = int(np.sum(np.sign(f[mask]) != np.sign(fr[mask])))
        ratio = f[mask] / fr[mask]
        out.append(
            (flipped, int(mask.sum()), float(np.min(ratio)), float(np.max(ratio)))
        )
    return out


def main():
    attempts = [a for a in read_attempts(RUN / "telemetry.jsonl") if a.iterations]
    paths = sorted(SYSTEMS.glob("system_*.npz"))
    systems = [load(p) for p in paths]
    # Every solve in the window is captured, in order, and the window opens with the
    # first attempt of the opening step.
    flat = [(a, k, it) for a in attempts for k, it in enumerate(a.iterations)]
    start = next(i for i, (a, k, _) in enumerate(flat) if a.start >= T_OPEN - 1)
    pairs = list(zip(flat[start : start + len(systems)], systems))
    reference = next(a for a in attempts if a.successful and a.start >= T_OPEN - 1)
    ref_it = reference.iterations[-1]
    print(
        f"{len(systems)} systems, reference attempt {reference.index} (dt {reference.dt})"
    )
    last_attempt = None
    for (a, k, it), (A, b, x, t, dt) in pairs:
        if a.index != last_attempt:
            print(
                f"\n=== attempt {a.index}  dt {dt:.0f}  ok {a.successful}  its {len(a.iterations)}"
            )
            print("   it  " + " ".join(f"{g:>10s}" for g in ALL_GROUPS))
            last_attempt = a.index
        rs = row_scaled(A, b)
        gm = group_max(rs, ROWS)
        print(f"R {k + 1:3d} " + " ".join(f"{gm.get(g, 0):10.1e}" for g in ALL_GROUPS))
        upd = {}
        for var in ("temperature", "pressure"):
            idx = {key: v for key, v in COLS.items() if key[1] == var}
            upd[var] = group_max(np.abs(x), idx)
            print(
                f"{var[0].upper()} {k + 1:3d} "
                + " ".join(
                    f"{upd[var].get(g, 0):10.1e}" if g in upd[var] else f"{'':10s}"
                    for g in ALL_GROUPS
                )
            )
        fl = flow_table(it, ref_it)
        eqs = by_name_max(rs, ROWS, WELL_GROUPS)
        top = sorted(eqs.items(), key=lambda kv: -kv[1])[:4]
        print(
            "      flow inj flip %d/%d ratio[%.1e,%.1e]  prod flip %d/%d ratio[%.1e,%.1e]"
            % (*fl[0], *fl[1])
        )
        print(
            "      top well rows: "
            + "; ".join(
                f"{g}/{n.replace('_equation', '')} {v:.1e}" for (g, n), v in top
            )
        )


if __name__ == "__main__":
    main()
