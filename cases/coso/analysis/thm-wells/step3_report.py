"""Outcome of the wells-first and oracle runs on rs1 x4, per failed attempt.

Usage: step3_report.py

For each start time of a failed attempt of the original x4 run:
- original: iterations of the failed attempt (20 = max) and the retry's dt;
- wells_first: whether the solve of the wells alone converged, its iterations, the
  largest residual at the start and end, the reversals per iteration; then the
  outcome of the global attempt that followed (ok/FAILED, iterations, peak well CFL);
- oracle: the outcome of the attempt with the recorded directions held, and the
  contradicted directions at its first and last flux update.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts  # noqa: E402

R = Path("/workdir/solver_experiments/results/coso/rs1")
STARTS = [
    165843.75,
    165953.125,
    166089.84375,
    166138.671875,
    166224.12109375,
    166330.9326171875,
    173444.375,
    174127.96875,
    179285.439453125,
    183290.87158203125,
    188297.66174316406,
]


def first_attempt_at(run: Path, start: float):
    telemetry = run / "telemetry_main.jsonl"
    if not telemetry.exists():
        return None
    for attempt in read_attempts(telemetry):
        if attempt.iterations and abs(attempt.start - start) < 1e-6:
            return attempt
    return None


def peak_cfl(attempt):
    return max(
        max(max(w["cfl"]) for w in it["wells"]["wells"]) for it in attempt.iterations
    )


def outcome(attempt):
    if attempt is None:
        return "not reached"
    status = "ok" if attempt.successful else "FAILED"
    return f"{status:6} {len(attempt.iterations):2d} it, CFL {peak_cfl(attempt):.1e}"


def main():
    original = [
        a for a in read_attempts(R / "x4" / "telemetry_main.jsonl") if a.iterations
    ]
    for start in STARTS:
        failed = next(a for a in original if abs(a.start - start) < 1e-6)
        retry = next(
            a for a in original if a.successful and abs(a.start - start) < 1e-6
        )
        print(
            f"=== {start - 165600:8.0f} s into the ramp (retry dt {retry.dt:.1f} s); "
            f"original: {outcome(failed)}"
        )
        run = R / "wells_first" / f"s{start}"
        log = run / "wells_first.jsonl"
        if log.exists():
            for entry in map(json.loads, log.read_text().splitlines()):
                its = entry["iterations"]
                residuals = [e["residual"] for e in its]
                print(
                    f"  wells first (dt {entry['dt']:.1f}): converged "
                    f"{entry['converged']}, {len(its)} it, residual "
                    f"{residuals[0] if its else float('nan'):.1e} -> "
                    f"{residuals[-1] if its else float('nan'):.1e}, reversed "
                    f"{[e['reversed'] for e in its]}, capped {sum(e['capped'] for e in its)}"
                )
            print(f"    then global: {outcome(first_attempt_at(run, start))}")
        run = R / "oracle" / f"s{start}"
        log = run / "oracle_upwind.jsonl"
        if log.exists():
            entries = [json.loads(line) for line in log.read_text().splitlines()]
            first = [e for e in entries if abs(e["dt"] - entries[0]["dt"]) < 1e-9]
            print(
                f"  oracle (dt {entries[0]['dt']:.1f}): {outcome(first_attempt_at(run, start))}; "
                f"contradicted {[e['contradicted'] for e in first]} of {first[0]['held']}"
            )


if __name__ == "__main__":
    main()
