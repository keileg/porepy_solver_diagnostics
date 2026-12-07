"""Which residual entries drive the first-step column temperature shift?

Usage: forcing_probe.py <run dir> <system a> <system b>   (first iterations, two dt)

For each well, the column shift is measured by the mean temperature update over the
cells above (and including) the junction-coupled cells: alpha = c . x with x = A^-1 b.
Then alpha = g . b with g = A^-T c, so g_i b_i is the share of residual entry i in the
shift. g is the left counterpart of the soft mode, scaled by its amplification.

Printed per system and well:
  alpha, checked against c . x of the captured update;
  the shares summed per equation block (group/equation), largest first;
  within the well's own mass (M) and energy (E) rows: g, b and g*b per cell, top first
  (binned to 8 for refined wells, by sum);
  how much of |g| sits on the well's own energy and mass rows.
Then, between the two dt, which blocks of b and of g changed.

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys
from collections import defaultdict

import numpy as np
import scipy.sparse.linalg as spla

import column_probe_lib as cp
import well_dive as wd

SYS_A, SYS_B = int(sys.argv[2]), int(sys.argv[3])


def row_labels(n):
    labels = np.empty(n, dtype=object)
    for e in wd.DOFS["equations"]:
        labels[np.asarray(e["indices"], dtype=int)] = (
            f"{wd.group_of(e)}/{e['name'].replace('_equation', '')}"
        )
    return labels


def column_above_junction(label):
    order = cp.ORDER[0 if label == "inj" else 1]
    coupled = cp.coupled_cells(label)
    last = max(int(np.nonzero(order == c)[0][0]) for c in coupled)
    return order[: last + 1]


def binned_sum(v, bins=8):
    return v if v.size <= bins else v.reshape(bins, -1).sum(axis=1)


def fmt(v):
    return " ".join(f"{x:9.1e}" for x in v)


def analyse(a, b, x, dt, labels):
    lu = spla.splu(a.T.tocsc())
    out = {}
    print(f"\n=== dt {dt:.0f}")
    for label in cp.WELLS:
        well = cp.WELLS[label][0]
        cells = column_above_junction(label)
        c = np.zeros(a.shape[0])
        c[cp.T_WELL[label][cells]] = 1.0 / cells.size
        g = lu.solve(c)
        share = g * b
        print(
            f"  {label}: {cells.size} cells; alpha {share.sum():.3e} (captured {c @ x:.3e})"
        )
        blocks = defaultdict(float)
        for lab, s in zip(labels, share):
            blocks[lab] += s
        top = sorted(blocks.items(), key=lambda kv: -abs(kv[1]))[:8]
        for lab, s in top:
            print(f"    {lab:45s} {s:+.3e}")
        order = cp.ORDER[0 if label == "inj" else 1]
        for name, key in (
            ("mass_balance_equation", "M"),
            ("energy_balance_equation", "E"),
        ):
            r = cp.rows(name, "subdomain", well)[order]
            print(f"    {key} g  [{fmt(binned_sum(g[r]))}]")
            print(f"    {key} b  [{fmt(binned_sum(b[r]))}]")
            print(f"    {key} gb [{fmt(binned_sum(share[r]))}]")
        e_rows = cp.rows("energy_balance_equation", "subdomain", well)
        m_rows = cp.rows("mass_balance_equation", "subdomain", well)
        total = np.linalg.norm(g)
        print(
            f"    |g| on own energy rows {np.linalg.norm(g[e_rows]) / total:.3f}, "
            f"mass rows {np.linalg.norm(g[m_rows]) / total:.3f}"
        )
        out[label] = (g, blocks)
    return out


def main():
    run = wd.RUN / "linear_systems"
    a1, b1, x1, _, dt1 = wd.load(run / f"system_{SYS_A:04d}.npz")
    a2, b2, x2, _, dt2 = wd.load(run / f"system_{SYS_B:04d}.npz")
    labels = row_labels(a1.shape[0])
    r1 = analyse(a1, b1, x1, dt1, labels)
    r2 = analyse(a2, b2, x2, dt2, labels)
    print("\n=== between the two dt")
    db = defaultdict(float)
    nb = defaultdict(float)
    for lab, v1, v2 in zip(labels, b1, b2):
        db[lab] += (v1 - v2) ** 2
        nb[lab] += v1**2
    for lab in sorted(db, key=lambda k: -db[k])[:6]:
        print(
            f"  rhs {lab:45s} |b1-b2| {np.sqrt(db[lab]):.2e}  |b1| {np.sqrt(nb[lab]):.2e}"
        )
    for label in cp.WELLS:
        changes = sorted(
            set(r1[label][1]) | set(r2[label][1]),
            key=lambda k: -abs(r1[label][1][k] - r2[label][1][k]),
        )[:5]
        for lab in changes:
            print(
                f"  {label} share {lab:42s} {r1[label][1][lab]:+.3e} -> {r2[label][1][lab]:+.3e}"
            )


main()
