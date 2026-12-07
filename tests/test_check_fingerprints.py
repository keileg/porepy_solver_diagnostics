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


def test_a_changed_contact_state_is_a_difference_whatever_the_grid_ids():
    base = altered(
        contact_state={"by_subdomain": {"3": {"num_slip": 0}, "10": {"num_slip": 0}}}
    )
    renumbered = altered(
        contact_state={"by_subdomain": {"7": {"num_slip": 0}, "21": {"num_slip": 0}}}
    )
    changed = altered(
        contact_state={"by_subdomain": {"7": {"num_slip": 0}, "21": {"num_slip": 4}}}
    )

    assert check_fingerprints.first_difference([base], [renumbered]) is None
    index, path, expected, actual = check_fingerprints.first_difference(
        [base], [changed]
    )
    assert path == "/contact_state/by_subdomain[1]/num_slip"
    assert (expected, actual) == (0, 4)


def test_a_missing_key_differs_from_a_null_value():
    with_null = altered(extra=None)

    _, path, expected, actual = check_fingerprints.first_difference(
        [RECORD], [with_null]
    )

    assert (path, expected, actual) == ("/extra", "<missing>", None)


def test_only_the_solve_time_is_dropped_not_other_times():
    other = altered(simulation_time=5.0)
    base = altered(simulation_time=4.0)

    assert check_fingerprints.first_difference([base], [other])[1] == "/simulation_time"


def test_a_missing_record_is_a_difference():
    difference = check_fingerprints.first_difference([RECORD, RECORD], [RECORD])

    assert difference[0] == 1


def test_gzipped_records_are_read(tmp_path: Path):
    path = tmp_path / "reference.jsonl.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(json.dumps(RECORD) + "\n")

    assert check_fingerprints.read_records(path) == [RECORD]


def test_a_failing_run_is_reported_not_raised(tmp_path: Path, capsys):
    directory = tmp_path / "fp"
    directory.mkdir()
    (directory / "fingerprint.toml").write_text(
        'command = ["false"]\ntelemetry = "*.jsonl"\n'
    )

    ok = check_fingerprints.check_fingerprint("state", "fp", directory, record=False)

    assert not ok
    assert "the run failed" in capsys.readouterr().out
