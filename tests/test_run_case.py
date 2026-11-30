"""Tests that the command line of `scripts/run_case.py` builds the specs it names.

A failure means a run is labelled and configured as something other than what its
command line asked for.

"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from solver_experiments import CaseSpec, SolverSpec

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_case.py"


@pytest.fixture
def run_case_script():
    spec = importlib.util.spec_from_file_location("run_case_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def specs(script, monkeypatch, *arguments: str) -> tuple[CaseSpec, SolverSpec]:
    monkeypatch.setattr(sys, "argv", ["run_case.py", *arguments])
    return script.build_specs(script.parse_arguments())


def test_a_zero_override_is_kept(run_case_script, monkeypatch) -> None:
    """Zero equals False in Python, so a filter on equality drops it and the run
    silently uses the shipped value."""
    case, _ = specs(run_case_script, monkeypatch, "--dilation-angle", "0")
    assert case.dilation_angle == 0.0
    assert case.case_id == "dilation_angle=0.0"


def test_absent_options_keep_the_shipped_specs(run_case_script, monkeypatch) -> None:
    assert specs(run_case_script, monkeypatch) == (CaseSpec(), SolverSpec())


def test_initial_iterate_options_stay_out_of_the_specs(
    run_case_script, monkeypatch
) -> None:
    """Run options must not reach the specs: the case id would change, or the spec
    constructors would reject them."""
    arguments = ("--initial-iterate", "state.npz", "--initial-iterate-scope", "wells")
    assert specs(run_case_script, monkeypatch, *arguments) == (CaseSpec(), SolverSpec())
