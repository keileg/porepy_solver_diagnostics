"""Tests of the telemetry comparison behind the reproduction fingerprints.

A failure here means a fingerprint would pass although the run changed, or fail on
values that legitimately differ between runs (wall-clock times, grid ids).

"""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_fingerprints.py"
spec = importlib.util.spec_from_file_location("check_fingerprints", SCRIPT)
check_fingerprints = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_fingerprints)

RECORD = {
    "iteration_index": 1,
    "linear_solver": {"solve_time": 0.3, "success": True},
    "blocks": {"mass": {"residual": 1e-8, "argmax": {"domain_id": 4, "cell": 7}}},
}


def altered(**changes):
    return json.loads(json.dumps({**RECORD, **changes}))


def test_identical_records_have_no_difference():
    assert check_fingerprints.first_difference([RECORD], [altered()]) is None


def test_wall_clock_times_and_grid_ids_are_ignored():
    other = altered(linear_solver={"solve_time": 9.9, "success": True})
    other["blocks"]["mass"]["argmax"]["domain_id"] = 12

    assert check_fingerprints.first_difference([RECORD], [other]) is None


def test_a_changed_value_is_reported_with_its_path():
    other = altered()
    other["blocks"]["mass"]["residual"] = 2e-8

    index, path, expected, actual = check_fingerprints.first_difference(
        [RECORD, RECORD], [RECORD, other]
    )

    assert (index, path) == (1, "/blocks/mass/residual")
    assert (expected, actual) == (1e-8, 2e-8)


def test_a_missing_record_is_a_difference():
    difference = check_fingerprints.first_difference([RECORD, RECORD], [RECORD])

    assert difference[0] == 1


def test_gzipped_records_are_read(tmp_path: Path):
    path = tmp_path / "reference.jsonl.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(json.dumps(RECORD) + "\n")

    assert check_fingerprints.read_records(path) == [RECORD]
