"""Does a restart reproduce the original run from the restart time on?

Usage: restart_compare.py <original telemetry_main.jsonl> <restart telemetry_main.jsonl>
                          <restart time [s]>

Records of the original run are aligned with the restart's from the first record of
the attempt starting at the restart time (attempts grouped with well_records). Every
field except wall-clock times is compared. Prints the number of records compared, the
first record that differs and the fields that differ there, and the largest relative
difference over all numeric fields, then the attempt sequences (start, dt, outcome,
iterations) side by side until they part.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from well_records import read_attempts  # noqa: E402

WALL_CLOCK = re.compile(r"(solve_time|_time$|wall|elapsed|duration)")
GRID_LABEL = re.compile(r"(domain_id|subdomain_ids|interface_id|by_subdomain)")
"""Grid ids depend on the order the grids were created in, which a restart changes."""


def leaves(record, path=""):
    if isinstance(record, dict):
        for key, value in record.items():
            if not WALL_CLOCK.search(key) and not GRID_LABEL.search(key):
                yield from leaves(value, f"{path}/{key}")
    elif isinstance(record, list):
        for i, value in enumerate(record):
            yield from leaves(value, f"{path}[{i}]")
    else:
        yield path, record


def relative(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        scale = max(abs(a), abs(b))
        return 0.0 if scale == 0 else abs(a - b) / scale
    return 0.0 if a == b else np.inf


def main():
    original_path, restart_path, time = sys.argv[1], sys.argv[2], float(sys.argv[3])
    original = [json.loads(line) for line in open(original_path)]
    restart = [json.loads(line) for line in open(restart_path)]
    attempts = read_attempts(original_path)
    first = next(a for a in attempts if np.isclose(a.start, time, rtol=1e-12))
    # Locate the first record of that attempt by matching its first iteration record.
    target = json.dumps(first.iterations[0], sort_keys=True)
    offset = next(
        i for i, r in enumerate(original) if json.dumps(r, sort_keys=True) == target
    )
    pairs = list(zip(original[offset:], restart))
    print(
        f"original records from {offset}; compared {len(pairs)} "
        f"(original {len(original) - offset}, restart {len(restart)})"
    )
    first_diff, worst = None, (0.0, None, None)
    for k, (a, b) in enumerate(pairs):
        la, lb = dict(leaves(a)), dict(leaves(b))
        differing = [p for p in la.keys() | lb.keys() if la.get(p) != lb.get(p)]
        if differing and first_diff is None:
            first_diff = (k, sorted(differing)[:10], len(differing))
        for p in differing:
            r = relative(la.get(p), lb.get(p))
            if r > worst[0]:
                worst = (r, k, p)
    print("first differing record:", first_diff)
    print("largest relative difference:", worst)
    sequence = [
        [
            (
                round(a.start, 3),
                a.dt and round(a.dt, 3),
                a.successful,
                len(a.iterations),
            )
            for a in read_attempts(f)
            if a.start >= time - 1e-6
        ]
        for f in (original_path, restart_path)
    ]
    for k, (a, b) in enumerate(zip(*sequence)):
        if a != b:
            print(f"attempt sequences part at attempt {k}: {a} vs {b}")
            break
    else:
        print(
            f"attempt sequences agree over {min(map(len, sequence))} attempts "
            f"(original {len(sequence[0])}, restart {len(sequence[1])})"
        )


if __name__ == "__main__":
    main()
