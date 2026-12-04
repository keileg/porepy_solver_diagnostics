"""Per-iteration location table of an L1 run's opening attempts. Arg: run directory.

Domain ids: 0 matrix, 1-2 fractures (1 meets the injector, 2 the producer), 3 their
intersection, 12/13 injector/producer, 14/15 their junctions.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cases/coso/analysis"))
from well_records import read_attempts  # noqa: E402

NAMES = {
    0: "M",
    1: "F1",
    2: "F2",
    3: "X",
    12: "Winj",
    13: "Wprod",
    14: "Jinj",
    15: "Jprod",
}
T_OPEN = 2.5 * 3 * 365 * 86400


def where(loc):
    return f"{NAMES.get(loc['domain_id'], 'd' + str(loc['domain_id']))}:{loc['cell']}"


def row(k, i):
    inc = i["increments"]
    T, p = inc["temperature"], inc["pressure"]
    cs = i["contact_state"]
    ff = i["fracture_flow"]["aperture"]
    wells = i["wells"]["wells"]
    cfl = max(max(w["cfl"]) for w in wells)
    wT = np.concatenate([w["variables"]["temperature"]["value"] for w in wells])
    jT = [j["variables"]["temperature"]["value"][0] for j in i["wells"]["junctions"]]
    head = [w["faces"]["darcy_flux"][w["wellhead"]["faces"][0]] for w in wells]
    return (
        f"{k:2d} {i['convergence_info']['res_abs']['norm']:8.1e} "
        f"dT {T['increment_inf_norm']:8.1e}@{where(T['argmax_location']):9s} "
        f"dp {p['increment_inf_norm']:8.1e}@{where(p['argmax_location']):9s} "
        f"o/st/sl {cs['num_open']:3d}/{cs['num_stick']:3d}/{cs['num_slip']:3d} "
        f"flip {i['cycle']['num_flipped_cells']:3d} "
        f"apmax {ff['max']:7.1e} x{ff['max_change_factor']:7.1e} "
        f"CFL {cfl:7.1e} wT[{wT.min():5.1f},{wT.max():5.1f}] "
        f"jT[{jT[0]:5.1f},{jT[1]:5.1f}] head[{head[0]:9.1e},{head[1]:9.1e}]"
    )


attempts = read_attempts(sys.argv[1] + "/telemetry.jsonl")
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 99
opening = [a for a in attempts if a.start >= T_OPEN - 1][:limit]
for a in opening:
    print(f"--- attempt {a.index}, ok {a.successful}, its {len(a.iterations)}")
    for k, i in enumerate(a.iterations):
        print(row(k + 1, i))
