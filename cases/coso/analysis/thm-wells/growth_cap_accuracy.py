"""Compare the well states of Coso opening-1 runs at equal times.

Usage: growth_cap_accuracy.py <reference run dir> <run dir> [<run dir> ...]

Per well, the top-cell temperature and the wellhead flux of each accepted step's last
iteration are interpolated linearly to the reference's accepted times in windows of the
ramp (seconds into it). Printed: the largest temperature difference [K] and the largest
relative flux difference (against the reference's window maximum), per window. The
reference is any run; with a cap series, use the smallest c.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts, well  # noqa: E402

R0 = 165600.0
END = 2.25 * 86400.0
WELLS = ("68-20RD", "16A-20", "16B-20")
WINDOWS = [(0, 500), (500, 1500), (1500, 4000), (4000, 12000), (12000, 40000), (40000, 1e9)]


def series(run: Path):
    out = {w: ([], [], []) for w in WELLS}
    for a in read_attempts(run / "telemetry_main.jsonl"):
        if not a.successful or not a.iterations or not (R0 <= a.start < END):
            continue
        it = a.iterations[-1]
        t = a.start + a.dt - R0
        for w in WELLS:
            g = well(it, w)
            top = int(np.argmax(g["cell_z"]))
            out[w][0].append(t)
            out[w][1].append(g["variables"]["temperature"]["value"][top])
            out[w][2].append(g["faces"]["darcy_flux"][0])
    return {w: tuple(np.array(x) for x in v) for w, v in out.items()}


def main():
    ref = series(Path(sys.argv[1]))
    for p in sys.argv[2:]:
        s = series(Path(p))
        print(f"\n{Path(p).name} against {Path(sys.argv[1]).name}  (max |dT| [K] / max rel. flux diff)")
        print("window [s]".ljust(14) + "".join(w.ljust(22) for w in WELLS))
        for lo, hi in WINDOWS:
            row = f"{lo:.0f}-{min(hi, 28800):.0f}".ljust(14)
            for w in WELLS:
                tr, Tr, qr = ref[w]
                m = (tr >= lo) & (tr < hi)
                if not m.any():
                    row += "-".ljust(22)
                    continue
                T = np.interp(tr[m], s[w][0], s[w][1])
                q = np.interp(tr[m], s[w][0], s[w][2])
                scale = np.abs(qr[m]).max() or 1.0
                row += f"{np.abs(T - Tr[m]).max():6.2f} / {np.abs(q - qr[m]).max() / scale:6.1e}".ljust(22)
            print(row)


main()
