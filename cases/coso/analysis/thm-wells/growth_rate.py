"""Implied growth rate of the producer flows over accepted steps, and lambda*dt of
the failed attempts.

Usage: growth_rate.py <telemetry_main.jsonl> <last s into ramp>

Implicit Euler on q' = lambda q multiplies q by 1/(1 - lambda dt) per step, so an
accepted step with growth factor f implies lambda = (1 - 1/f)/dt. Per accepted step
(end time into the ramp): dt, and per producer the wellhead-flux growth factor and the
implied lambda. A failed attempt is shown with the largest lambda of the step before
it times its own dt; an accepted step likewise (the 'predicted' lambda dt).
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts, well  # noqa: E402

R0 = 165600.0
attempts = [a for a in read_attempts(sys.argv[1]) if a.iterations]
last = float(sys.argv[2])
prev_q, prev_lam = None, None
for a in attempts:
    if a.start < R0 - 1 or a.start - R0 > last:
        continue
    if not a.successful:
        pred = "" if prev_lam is None else f"{prev_lam:.4f}"
        print(
            f"{a.start - R0:7.0f} FAILED                                   "
            f"lambda_prev {pred}"
        )
        continue
    q = {
        n: well(a.iterations[-1], n)["faces"]["darcy_flux"][0]
        for n in ("16A-20", "16B-20")
    }
    row, lams = [], []
    for n in q:
        if (
            prev_q is not None
            and prev_q[n] != 0
            and np.sign(prev_q[n]) == np.sign(q[n])
        ):
            f = q[n] / prev_q[n]
            lam = (1 - 1 / f) / a.dt
            lams.append(lam)
            row.append(f"{n[:3]} f {f:6.2f} lam {lam:+.4f}")
        else:
            row.append(f"{n[:3]} {'sign change' if prev_q else '':>20}")
    predicted = "" if prev_lam is None else f"pred lam*dt {prev_lam * a.dt:5.2f}"
    print(
        f"{a.start + a.dt - R0:7.0f} dt {a.dt:6.1f}  "
        + " | ".join(row)
        + f"  {predicted}"
    )
    prev_q, prev_lam = q, (max(lams) if lams else prev_lam)
