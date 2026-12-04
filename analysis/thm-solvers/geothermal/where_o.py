"""Where the energy and mass residuals peak, iteration by iteration, in given attempts.

    python where_o.py <run directory> <attempt> [<attempt> ...]

Attempts are numbered as the classifier numbers them: every attempt of the run in order,
failed ones included. Prints the temperature and pressure increment norms and the grid
cell holding each residual maximum (grid names of the geothermal case).
"""

import json
import sys
from pathlib import Path

NAMES = {
    0: "matrix",
    1: "frac1",
    2: "frac2",
    3: "isect",
    12: "well_inj",
    13: "well_prod",
    14: "junc_inj",
    15: "junc_prod",
}


def attempts(run: Path) -> list[list[dict]]:
    out: list[list[dict]] = []
    for line in (run / "telemetry.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["record_type"] != "iteration":
            continue
        if record["iteration_index"] == 1:
            out.append([])
        out[-1].append(record)
    return out


def where(record: dict, block: str) -> str:
    entry = (record.get("blocks") or {}).get(block) or {}
    loc = entry.get("argmax_location") or {}
    if not loc:
        return "-"
    return f"{NAMES.get(loc['domain_id'], loc['domain_id'])}[{loc['cell']}]"


run = Path(sys.argv[1])
all_attempts = attempts(run)
for index in map(int, sys.argv[2:]):
    print(f"== {run.name} attempt {index}")
    for it in all_attempts[index]:
        inc = it["convergence_info"]["inc"]
        print(
            f"   it {it['iteration_index']:2d}  dT {inc['temperature']:.1e}  "
            f"dp {inc['pressure']:.1e}  energy@{where(it, 'energy_balance_equation'):14s}"
            f" mass@{where(it, 'mass_balance_equation')}"
        )
