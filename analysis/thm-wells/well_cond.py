"""Conditioning of captured L1 systems. Usage: well_cond.py <run dir> <system numbers...>

For each system: equilibrate rows then columns (each by its largest entry), then
- full system: 1-norm condition estimate, smallest singular value by inverse
  iteration, and the (group, variable) / (group, equation) shares of the corresponding
  right / left singular vectors;
- well block (rows and columns of wells, junctions and their interfaces): dense SVD,
  condition number, and the composition of its two smallest singular vectors.

Needs the captured linear systems of the run. If they were deleted, regenerate them
with regenerate_systems.py (see the module docstring of well_dive.py).
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).parent))
import well_dive as wd  # noqa: E402


def equilibrate(a):
    r = 1.0 / np.maximum(abs(a).max(axis=1).toarray().ravel(), 1e-300)
    a = sps.diags(r) @ a
    c = 1.0 / np.maximum(abs(a).max(axis=0).toarray().ravel(), 1e-300)
    return (a @ sps.diags(c)).tocsc(), r, c


def shares(vector, index, top=5):
    out = defaultdict(float)
    for key, idx in index.items():
        if idx.size:
            out[key] += float(np.sum(vector[idx] ** 2))
    total = sum(out.values())
    items = sorted(out.items(), key=lambda kv: -kv[1])[:top]
    return ", ".join(
        f"{g}/{n.replace('_equation', '')} {v / total:.2f}" for (g, n), v in items
    )


def smallest_singular(matrix, lu, iterations=30, seed=0):
    """Inverse iteration on A^T A: returns sigma_min and its right and left vectors."""
    v = np.random.default_rng(seed).standard_normal(matrix.shape[0])
    v /= np.linalg.norm(v)
    for _ in range(iterations):
        w = lu.solve(lu.solve(v, trans="T"))
        lam = np.linalg.norm(w)
        v = w / lam
    left = matrix @ v
    sigma = np.linalg.norm(left)
    return sigma, v, left / sigma


def full_system(a):
    s, _, _ = equilibrate(a)
    lu = spla.splu(s)
    n = s.shape[0]
    inv = spla.LinearOperator(
        (n, n), matvec=lu.solve, rmatvec=lambda y: lu.solve(y, trans="T")
    )
    cond1 = spla.norm(s, 1) * spla.onenormest(inv)
    sigma, right, left = smallest_singular(s, lu)
    return cond1, sigma, shares(right, wd.COLS), shares(left, wd.ROWS)


def well_block(a):
    rows = np.concatenate([i for (g, _), i in wd.ROWS.items() if g in wd.WELL_GROUPS])
    cols = np.concatenate([i for (g, _), i in wd.COLS.items() if g in wd.WELL_GROUPS])
    block = a[rows][:, cols]
    s, _, _ = equilibrate(sps.csr_matrix(block))
    dense = s.toarray()
    u, sv, vt = np.linalg.svd(dense)
    order = np.argsort(cols)
    cols_sorted = cols[order]
    local_cols = {
        k: order[np.searchsorted(cols_sorted, np.intersect1d(i, cols))]
        for k, i in wd.COLS.items()
        if np.intersect1d(i, cols).size
    }
    order_r = np.argsort(rows)
    rows_sorted = rows[order_r]
    local_rows = {
        k: order_r[np.searchsorted(rows_sorted, np.intersect1d(i, rows))]
        for k, i in wd.ROWS.items()
        if np.intersect1d(i, rows).size
    }
    lines = [
        f"well block {dense.shape}, sigma max {sv[0]:.2e}, min {sv[-1]:.2e}, cond {sv[0] / sv[-1]:.2e}; smallest five {np.array2string(sv[-5:], precision=1)}"
    ]
    for k in (1, 2):
        lines.append(
            f"   sigma_{k} from the bottom {sv[-k]:.1e}: unknowns {shares(vt[-k], local_cols)} | equations {shares(u[:, -k], local_rows)}"
        )
    return "\n".join(lines)


def main():
    run = Path(sys.argv[1])
    for number in map(int, sys.argv[2:]):
        a, b, x, t, dt = wd.load(run / "linear_systems" / f"system_{number:04d}.npz")
        cond1, sigma, right, left = full_system(a)
        print(f"\n### system {number}: dt {dt:.0f}")
        print(
            f"full scaled system {a.shape}: cond_1 est {cond1:.2e}, sigma_min {sigma:.2e}"
        )
        print(f"   smallest-sigma unknowns: {right}")
        print(f"   smallest-sigma equations: {left}")
        print(well_block(a))


if __name__ == "__main__":
    main()
