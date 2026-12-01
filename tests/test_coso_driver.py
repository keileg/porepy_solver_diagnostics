"""Tests of the Coso driver's changes to a runscript's model.

The driver runs the runscripts unmodified and changes only what a variant names, so a
failure here most likely means a variant differs from the script in more than it says.

"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

COSO_CASE = Path(__file__).parents[1] / "cases" / "coso"


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(COSO_CASE))
    import driver

    return driver


def test_meshing_overrides_replace_only_the_named_arguments(driver) -> None:
    script_arguments = {"cell_size_boundary": 318.0, "cell_size_fracture": 76.0}
    model = SimpleNamespace(params={"meshing_arguments": script_arguments})
    driver._override_meshing_arguments(model, {"cell_size_boundary": 1000.0})
    assert model.params["meshing_arguments"] == {
        "cell_size_boundary": 1000.0,
        "cell_size_fracture": 76.0,
    }
    assert script_arguments["cell_size_boundary"] == 318.0
