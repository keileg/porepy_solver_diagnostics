"""Drive margin at opening 1, and the direction of the converged well flow through it.

Usage: rs1_drive.py <telemetry_main.jsonl> [last day]

Part 1, from the last accepted state before the ramp (165600 s), per well: shut-in
wellhead pressure (top cell pressure minus the weight of the fluid between the top
cell centre and the wellhead), the column sensitivity (weight change per uniform K,
beta g sum rho h, cells top-down with lengths from the face z), and the imposed drive
(wellhead target minus shut-in) in Pa and in K of column temperature.

Part 2, per accepted attempt from the ramp start: the time into the ramp, dt, the
wellhead Darcy flux and well-junction interface flux of every well, '<' where the
interface flux has changed sign since the previous accepted step, and the largest
well CFL. Failed attempts are listed in place with their largest CFL over all
iterations and whether the accepted retry of the same interval reverses a well.

Units: pressure GPa, density 1e9 kg/m^3, fluxes in model units (sign only matters).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts, well  # noqa: E402

RAMP_START = 165600.0
G = 9.81
BETA = 7.8745e-4
GPA = 1e9
TARGETS = {"68-20RD": 0.3e6, "16A-20": 101325.0, "16B-20": 101325.0}
NAMES = ("68-20RD", "16A-20", "16B-20")


def interface_flux(iteration, name):
    w = well(iteration, name)
    for intf in iteration["wells"]["interfaces"]:
        if w["domain_id"] in intf["subdomain_ids"]:
            others = set(intf["subdomain_ids"]) - {w["domain_id"]}
            if any(j["domain_id"] in others for j in iteration["wells"]["junctions"]):
                return float(np.sum(intf["variables"]["interface_darcy_flux"]["value"]))
    raise KeyError(name)


def drive_margin(iteration):
    for name in NAMES:
        w = well(iteration, name)
        z = np.asarray(w["cell_z"])
        order = np.argsort(-z)
        faces = np.unique(np.round(w["face_z"], 6))[::-1]
        lengths = faces[:-1] - faces[1:]
        rho = np.asarray(w["fluid"]["density"])[order] * GPA
        p = np.asarray(w["variables"]["pressure"]["value"])[order] * GPA
        t = np.asarray(w["variables"]["temperature"]["value"])[order]
        shut_in = p[0] - rho[0] * G * (faces[0] - z[order][0])
        sensitivity = BETA * G * float(np.sum(rho * lengths))
        drive = TARGETS[name] - shut_in
        print(
            f"{name}: depth {faces[0] - faces[-1]:.0f} m, T top/bottom {t[0]:.1f}/"
            f"{t[-1]:.1f} K, rho mean {np.mean(rho):.0f}; shut-in wellhead "
            f"{shut_in:.5e} Pa; column {sensitivity:.3e} Pa/K; drive {drive:+.3e} Pa "
            f"= {drive / sensitivity:+.2e} K"
        )


def max_cfl(iterations):
    return max(max(max(w["cfl"]) for w in it["wells"]["wells"]) for it in iterations)


def directions(attempts, last):
    previous = None
    print(f"{'t-ramp':>8} {'dt':>7} " + " ".join(f"{n:>22}" for n in NAMES) + "   CFL")
    for attempt in attempts:
        if attempt.start < RAMP_START - 1 or attempt.start > last:
            continue
        into = attempt.start - RAMP_START
        if not attempt.successful:
            print(
                f"{into:8.0f} FAILED  ({len(attempt.iterations)} it, max CFL "
                f"{max_cfl(attempt.iterations):.1e})"
            )
            continue
        final = attempt.iterations[-1]
        fluxes = [interface_flux(final, n) for n in NAMES]
        heads = [well(final, n)["faces"]["darcy_flux"][0] for n in NAMES]
        cells = []
        for k, (h, q) in enumerate(zip(heads, fluxes)):
            flag = (
                "<"
                if previous is not None and np.sign(q) != np.sign(previous[k])
                else " "
            )
            cells.append(f"{h:+.2e}/{q:+.2e}{flag}")
        previous = fluxes
        end = into + attempt.dt
        print(
            f"{end:8.0f} {attempt.dt:7.1f} "
            + " ".join(f"{c:>22}" for c in cells)
            + f"   {max_cfl([final]):.1e}"
        )


def main():
    attempts = [a for a in read_attempts(sys.argv[1]) if a.iterations]
    last = float(sys.argv[2]) * 86400 if len(sys.argv) > 2 else 2.0 * 86400
    shut = [a for a in attempts if a.successful and a.start < RAMP_START - 1][-1]
    print(f"Shut-in state: attempt ending {shut.start + shut.dt:.0f} s")
    drive_margin(shut.iterations[-1])
    print(
        "\nwellhead flux / junction interface flux of the accepted state "
        "(t-ramp = end of step)"
    )
    directions(attempts, last)


if __name__ == "__main__":
    main()
