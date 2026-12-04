"""Progress of the lith_conversion main runs, and the rs4 check against L09/L09m2.

Per run: simulated time, accepted and failed steps, Newton iterations. For rs4, the
step records (status, dt, iterations) are compared with the reference run's.

Usage: python progress.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "slip_investigation"
REFERENCE = {
    "m4": OLD / "main2_mu09/L09_rate1e-6",
    "m2": OLD / "main4_mu09_m2/L09m2_rate1e-6",
}


def steps(run: Path) -> list[tuple]:
    """(status, time, dt, iterations) per step record."""
    out, iterations = [], 0
    path = run / "telemetry_main.jsonl"
    for line in path.open():
        record = json.loads(line)
        if record.get("record_type") == "iteration":
            iterations += 1
            continue
        out.append(
            (record.get("status"), record.get("time"), record.get("dt"), iterations)
        )
        iterations = 0
    return out


def summary(name: str, records: list[tuple]) -> None:
    times = [r[1] for r in records if r[1] is not None]
    failed = sum(r[0] != "successful" for r in records)
    iterations = sum(r[3] for r in records)
    print(
        f"{name}: t = {max(times) / 86400:7.2f} d, {len(records) - failed} accepted, "
        f"{failed} failed, {iterations} iterations"
    )


def same(a: tuple, b: tuple) -> bool:
    dt_equal = a[2] is None or b[2] is None or abs(a[2] - b[2]) <= 1e-9 * max(1, b[2])
    return a[0] == b[0] and a[3] == b[3] and dt_equal


for label in ["rs3_m4", "rs3_m2", "rs4_m4", "rs4_m2"]:
    records = steps(HERE / label / "main")
    summary(label, records)
    if label.startswith("rs4"):
        reference = steps(REFERENCE[label[-2:]])
        n = min(len(records), len(reference))
        differing = [i for i in range(n) if not same(records[i], reference[i])]
        print(f"   vs reference: {n} step records compared, differing: {differing[:5]}")
