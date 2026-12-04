"""One line per run: steps, iterations, failures, labels, linear-solve outcomes.

python summarise.py <results directory>
"""

import json
import sys
from collections import Counter
from pathlib import Path

for run in sorted(Path(sys.argv[1]).iterdir()):
    tel = run / "telemetry.jsonl"
    if not tel.exists():
        continue
    records = [json.loads(line) for line in tel.read_text().splitlines()]
    steps = [r for r in records if r["record_type"] == "time_step"]
    its = [r for r in records if r["record_type"] == "iteration"]
    ok = [s for s in steps if s["status"] == "successful"]
    linear = Counter(
        (r.get("linear_solver") or {}).get("outcome", "success")
        if not (r.get("linear_solver") or {}).get("success", True)
        else "success"
        for r in its
    )
    metrics = (
        json.loads((run / "metrics.json").read_text())
        if (run / "metrics.json").exists()
        else {}
    )
    labels = (metrics.get("classification") or {}).get(
        "label_counts", metrics.get("label_counts")
    )
    name = (
        run.name.split("__")[0]
        .replace("_injection_duration=946080000.0", "")
        .replace("_well_depth=0.6", "")
    )
    last = ok[-1] if ok else {"time": 0, "dt": 0}
    dts = sorted(s["dt"] for s in ok)
    print(
        f"{name:32s} steps {len(ok):3d} (failed {len(steps) - len(ok):2d}), iterations {len(its):4d}, "
        f"end {(last['time'] + last['dt']) / 3.1536e7:6.2f} yr, median dt {dts[len(dts) // 2] / 3.1536e7:.3f} yr, "
        f"linear {dict(linear)}"
    )
