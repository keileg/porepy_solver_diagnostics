"""Where outside the wells the residual and the temperature update sit.

Usage: well_where.py <run dir> <attempt index>

Per iteration of the attempt: for the fracture and interface groups, each equation's
largest row-scaled residual and the cell holding it (marked * if it is a fracture cell
holding a junction); and the number of fracture cells whose raw Newton temperature
update exceeds 50 K, with how many of them are junction cells or their neighbours.

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys
from collections import defaultdict

import numpy as np

import well_dive as wd

attempt_index = int(sys.argv[2])


def junction_cells(iteration):
    """{fracture grid id: cell} of the fracture cells holding the junctions."""
    out = {}
    for intf in iteration["wells"]["interfaces"]:
        if intf["codim"] == 2:
            pc = intf["primary_cells"]
            out[pc["domain_id"]] = pc["cells"][0]
    return out


def entries(kind, groups):
    """[(group, name, grid id, local index -> global index array)]."""
    out = []
    for e in wd.DOFS[kind]:
        g = wd.group_of(e)
        if g in groups:
            out.append((g, e["name"], e["grid_id"], np.asarray(e["indices"])))
    return out


def main():
    attempts = [a for a in wd.read_attempts(wd.RUN / "telemetry.jsonl") if a.iterations]
    flat = [(a, k, it) for a in attempts for k, it in enumerate(a.iterations)]
    start = next(i for i, (a, _, _) in enumerate(flat) if a.start >= wd.T_OPEN - 1)
    paths = sorted((wd.RUN / "linear_systems").glob("system_*.npz"))
    eq_entries = entries("equations", ["frac1", "frac2", "other.intf", "matrix"])
    temp_entries = [
        e for e in entries("variables", ["frac1", "frac2"]) if e[1] == "temperature"
    ]
    for (a, k, it), path in zip(flat[start:], paths):
        if a.index != attempt_index:
            continue
        A, b, x, *_ = wd.load(path)
        rs = wd.row_scaled(A, b)
        jc = junction_cells(it)
        best = defaultdict(lambda: (0.0, None))
        for g, name, gid, idx in eq_entries:
            if idx.size == 0:
                continue
            local = int(np.argmax(rs[idx]))
            value = float(rs[idx][local])
            if value > best[(g, name)][0]:
                ncomp = max(1, idx.size // max(1, len(set([0]))))
                best[(g, name)] = (value, (gid, local))
        top = sorted(best.items(), key=lambda kv: -kv[1][0])[:5]
        text = []
        for (g, name), (v, (gid, local)) in top:
            mark = (
                "*"
                if jc.get(gid) is not None and g.startswith("frac") and local == jc[gid]
                else ""
            )
            text.append(
                f"{g}/{name.replace('_equation', '')}@{gid}:{local}{mark} {v:.1e}"
            )
        big = []
        for g, name, gid, idx in temp_entries:
            dT = np.abs(x[idx])
            cells = np.nonzero(dT > 50.0)[0]
            big.append(
                f"{g}: {cells.size} cells >50K (max {dT.max():.1e} at {int(np.argmax(dT))}{'*' if int(np.argmax(dT)) == jc.get(gid) else ''})"
            )
        print(f"{k + 1:2d} " + "; ".join(text))
        print("    " + " | ".join(big) + f"   junction cells {jc}")


main()
