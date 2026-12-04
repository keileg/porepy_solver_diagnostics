"""Per failed attempt in a window: for each well, the iterations whose wellhead flux
has the opposite sign to the accepted retry's converged flux, and the well's peak CFL.

Usage: rs1_failed_wells.py <telemetry_main.jsonl> <first day> <last day>
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts, well  # noqa: E402

NAMES = ("68-20RD", "16A-20", "16B-20")
a = [x for x in read_attempts(sys.argv[1]) if x.iterations]
lo, hi = float(sys.argv[2]) * 86400, float(sys.argv[3]) * 86400
for k, x in enumerate(a):
    if x.successful or not lo <= x.start <= hi:
        continue
    retry = next(y for y in a[k + 1 :] if y.successful)
    parts = []
    for n in NAMES:
        ref = np.sign(well(retry.iterations[-1], n)["faces"]["darcy_flux"][0])
        signs = "".join(
            "x" if np.sign(well(it, n)["faces"]["darcy_flux"][0]) != ref else "."
            for it in x.iterations
        )
        cfl = max(max(well(it, n)["cfl"]) for it in x.iterations)
        parts.append(f"{n} {signs} {cfl:7.1e}")
    print(f"{x.start - 165600:7.0f}s  " + " | ".join(parts))
