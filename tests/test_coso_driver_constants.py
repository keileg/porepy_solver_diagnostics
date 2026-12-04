"""Tests of the driver's rewriting of a runscript's constants.

A failure most likely means that a run silently used the script's own cell size or
strain rate instead of the one the variant asked for, so that runs compared as a
series differ in something else than they claim.

"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

DRIVER = Path(__file__).parents[1] / "cases" / "coso" / "driver.py"
SCRIPT = """BOUNDARY_STRAIN_RATE = 1.0e-6  # [1/year], tectonic extension in x.
cell_size_multiplier = 1  # 1 corresponds to original COSO
CELL_SIZE_BOUNDARY = 318.0 * cell_size_multiplier  # [m]
"""


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("coso_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "runscript_x.py"
    path.write_text(SCRIPT)
    return path


def test_constants_are_replaced_and_comments_kept(driver, script):
    driver._set_runscript_constants(
        script, {"cell_size_multiplier": 4.0, "BOUNDARY_STRAIN_RATE": 3.5e-06}
    )
    lines = script.read_text().splitlines()
    assert lines[0].startswith("BOUNDARY_STRAIN_RATE = 3.5e-06  # [1/year]")
    assert lines[1].startswith("cell_size_multiplier = 4.0  # 1 corresponds")
    assert lines[2] == "CELL_SIZE_BOUNDARY = 318.0 * cell_size_multiplier  # [m]"


def test_none_leaves_the_script_untouched(driver, script):
    driver._set_runscript_constants(
        script, {"cell_size_multiplier": None, "BOUNDARY_STRAIN_RATE": None}
    )
    assert script.read_text() == SCRIPT


def test_missing_constant_is_an_error(driver, script):
    with pytest.raises(ValueError, match="no line 'NOT_THERE"):
        driver._set_runscript_constants(script, {"NOT_THERE": 1.0})
