"""Compare an rs1 run with the growth-rate dt cap against the uncapped restart.

Usage: growth_cap_report.py <capped run dir> <uncapped run dir>

Per run, from the ramp start (165600 s) on: accepted and failed attempts, Newton
iterations (all attempts), main-run wall time, worst backward error; then each failed
attempt (start into the ramp, dt, iterations, peak well CFL, wells whose wellhead flux
in the iterates opposes the accepted retry's), and lambda*dt of the failed attempt from
the capped run's growth log (largest positive rate of the step before, times its dt).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts, well  # noqa: E402

R0 = 165600.0
END = 2.25 * 86400.0  # both runs stop at the first step past it
WELLS = ("68-20RD", "16A-20", "16B-20")


def summary(run: Path):
    attempts = [
        a
        for a in read_attempts(run / "telemetry_main.jsonl")
        if a.iterations and R0 - 1e-6 <= a.start < END
    ]
    metrics = json.loads((run / "metrics_main.json").read_text())
    failed = [a for a in attempts if not a.successful]
    iters = sum(len(a.iterations) for a in attempts)
    print(
        f"{run.name}: {sum(a.successful for a in attempts)} accepted, {len(failed)} failed, "
        f"{iters} Newton iterations ({sum(len(a.iterations) for a in failed)} in failed), "
        f"main run {metrics['timing']['run_time']:.0f} s to {metrics['timing']['simulated_time']:.0f} s"
    )
    return attempts


def wellhead(it, name):
    return well(it, name)["faces"]["darcy_flux"][0]


def failures(attempts, rates=None):
    for a in attempts:
        if a.successful:
            continue
        retry = next(
            b for b in attempts if b.successful and abs(b.start - a.start) < 1e-6
        )
        q_ok = {n: wellhead(retry.iterations[-1], n) for n in WELLS}
        opposed = {
            n[:3]: sum(
                np.sign(wellhead(it, n)) != np.sign(q_ok[n]) for it in a.iterations
            )
            for n in WELLS
        }
        cfl = max(
            max(max(w["cfl"]) for w in it["wells"]["wells"]) for it in a.iterations
        )
        dt = retry.dt / 0.2  # every retry here is the controller's cut by 0.2
        lamdt = ""
        if rates is not None:
            before = [e for e in rates if e["time"] <= a.start + 1e-6]
            if before:
                pos = [r for r in before[-1]["growth_rates"].values() if r > 0]
                lamdt = f"lambda*dt {max(pos) * dt:.2f}" if pos else "no growing flux"
        print(
            f"  {a.start - R0:8.0f} s dt {dt:7.1f} it {len(a.iterations)} CFL {cfl:.1e} "
            f"opposed {opposed} retry dt {retry.dt:.1f} {lamdt}"
        )


capped, uncapped = Path(sys.argv[1]), Path(sys.argv[2])
rates = [
    json.loads(line) for line in (capped / "growth_cap.jsonl").read_text().splitlines()
]
for run in (capped, uncapped):
    attempts = summary(run)
    failures(attempts, rates if run == capped else None)
