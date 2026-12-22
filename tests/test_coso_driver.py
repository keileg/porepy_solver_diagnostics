"""Tests of the Coso driver's changes to a runscript's model.

The driver runs the runscripts unmodified and changes only what a variant names, so a
failure here most likely means a variant differs from the script in more than it says.

"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from porepy.numerics.solvers.newton_solver import NewtonSolver

from solver_experiments.case import CaseSpec, SolverSpec, build_model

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


@pytest.fixture(scope="module")
def well_model(tmp_path_factory):
    """A prepared model with wells: the geothermal example as the harness builds it."""
    directory = tmp_path_factory.mktemp("well_model")
    # gmsh writes the well mesh to the working directory.
    with contextlib.chdir(directory):
        model = build_model(CaseSpec(), SolverSpec(), folder_name="viz")
        model.prepare_simulation()
    return model


def _sign_pattern(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Nonzero values of alternating sign, shaped as the given arrays."""
    return [np.where(np.arange(a.size) % 2 == 0, 1.0, -1.0) for a in arrays]


def test_held_well_fluxes_replace_the_stored_ones(driver, well_model) -> None:
    """Holding must replace what every upwind discretisation of the wells reads; a
    failure means a held direction would not reach the discretisation."""
    fluxes = driver._WellUpwindFluxes(well_model)
    stored = fluxes.current()
    pattern = _sign_pattern(stored)
    fluxes.hold(pattern)
    try:
        assert all(np.array_equal(a, b) for a, b in zip(fluxes.current(), pattern))
        for key in well_model.darcy_flux_storage_keywords():
            for grid_data, held in zip(fluxes._data, pattern):
                assert np.array_equal(
                    grid_data[driver.pp.PARAMETERS][key]["darcy_flux"], held
                )
        reversed_pattern = [-f for f in pattern]
        assert fluxes.contradicted(pattern, reversed_pattern) == sum(
            f.size for f in pattern
        )
    finally:
        fluxes.hold(stored)


class _FakeFluxModel:
    """Stands in for a model: storing the fluxes copies the 'physical' ones."""

    def __init__(self, physical: list[np.ndarray]) -> None:
        self.physical = physical
        self.stored = [f.copy() for f in physical]
        self.time_manager = SimpleNamespace(time=10.0, dt=1.0)

    def update_flux_values(self) -> None:
        self.stored = [f.copy() for f in self.physical]

    def before_time_step(self) -> None:
        self.update_flux_values()

    def after_nonlinear_iteration(self, *args, **kwargs) -> None:
        self.update_flux_values()

    def after_nonlinear_convergence(self) -> None:
        pass

    def before_nonlinear_iteration(self) -> None:
        pass


@pytest.fixture
def fake_fluxes(driver, monkeypatch):
    """Make the hooks handle the stored fluxes of a :class:`_FakeFluxModel`."""
    contradicted = driver._WellUpwindFluxes.contradicted

    class FakeFluxes:
        def __init__(self, model) -> None:
            self.model = model

        def current(self):
            return [f.copy() for f in self.model.stored]

        def hold(self, fluxes):
            self.model.stored = [f.copy() for f in fluxes]

    FakeFluxes.contradicted = staticmethod(contradicted)
    monkeypatch.setattr(driver, "_WellUpwindFluxes", FakeFluxes)


def test_freeze_holds_the_fluxes_after_the_given_iteration(
    driver, fake_fluxes, tmp_path
) -> None:
    """Each attempt must upwind as usual up to the given iteration and in that
    iteration's directions after it, whatever the iterates do."""
    model = _FakeFluxModel([np.array([1.0, 1.0])])
    log = tmp_path / "frozen.jsonl"
    driver._freeze_well_upwind(model, after=1, path=log)
    model.before_time_step()
    model.physical = [np.array([1.0, -1.0])]
    model.after_nonlinear_iteration()
    model.physical = [np.array([-1.0, -1.0])]
    model.after_nonlinear_iteration()
    assert np.array_equal(model.stored[0], [1.0, -1.0])
    # The next attempt starts from its own state, not the previous attempt's held one.
    model.before_time_step()
    assert np.array_equal(model.stored[0], [-1.0, -1.0])
    model.physical = [np.array([2.0, 2.0])]
    model.after_nonlinear_iteration()
    assert np.array_equal(model.stored[0], [2.0, 2.0])
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["iteration"], e["contradicted"]) for e in entries] == [(2, 1)]


def test_recorded_upwind_is_held_in_the_attempts_it_is_asked_for(
    driver, fake_fluxes, tmp_path
) -> None:
    """A converged attempt's fluxes must be recorded under its start time, and an
    oracle run must upwind in them from the first assembly of an attempt with that
    start, and only there. A failure means the oracle tests other directions than
    those of the recorded solution."""
    recording = _FakeFluxModel([np.array([-1.0, 1.0])])
    record = tmp_path / "well_upwind.jsonl"
    driver._record_well_upwind(recording, record)
    recording.after_nonlinear_convergence()
    assert json.loads(record.read_text()) == {
        "start": 9.0,
        "dt": 1.0,
        "fluxes": [[-1.0, 1.0]],
    }
    model = _FakeFluxModel([np.array([1.0, 1.0])])
    log = tmp_path / "oracle.jsonl"
    with pytest.raises(ValueError):
        driver._hold_recorded_well_upwind(model, record, [5.0], log)
    driver._hold_recorded_well_upwind(model, record, [9.0], log)
    model.before_time_step()
    assert np.array_equal(model.stored[0], [-1.0, 1.0])
    model.physical = [np.array([1.0, -1.0])]
    model.after_nonlinear_iteration()
    assert np.array_equal(model.stored[0], [-1.0, 1.0])
    model.time_manager.time = 12.0
    model.before_time_step()
    assert np.array_equal(model.stored[0], [1.0, -1.0])
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["iteration"], e["contradicted"]) for e in entries] == [(0, 1), (1, 2)]


@pytest.fixture
def fresh_well_model(tmp_path, monkeypatch):
    """A prepared model with wells, for a test that changes its state."""
    monkeypatch.chdir(tmp_path)
    model = build_model(CaseSpec(), SolverSpec(), folder_name="viz")
    model.prepare_simulation()
    return model


def test_well_subsystem_is_a_square_block_on_the_well_grids(
    driver, fresh_well_model
) -> None:
    """The subsystem must pair as many equations as unknowns, all on the wells,
    their junctions and their interfaces; a failure means a subsystem solve would
    be ill-posed or update unknowns outside the wells."""
    mdg = fresh_well_model.mdg
    subsystem = driver._well_subsystem(fresh_well_model)
    matrix, rhs = subsystem.linear_system(fresh_well_model)
    assert matrix.shape == (subsystem.columns.size, subsystem.columns.size)
    assert rhs.size == subsystem.columns.size
    reservoir = [sd for sd in mdg.subdomains() if sd.dim >= 2]
    reservoir_interfaces = [
        intf
        for intf in mdg.interfaces()
        if all(sd in reservoir for sd in mdg.interface_to_subdomain_pair(intf))
    ]
    assert not any(
        variable.domain in reservoir + reservoir_interfaces
        for variable in subsystem.variables
    )


def test_well_subsystem_solve_converges_and_holds_the_rest(
    driver, fresh_well_model
) -> None:
    """From well temperatures moved off a solution, the subsystem solve must converge
    and leave every other unknown as it was. A failure points at the mapping of the
    subsystem increment into the global one."""
    model = fresh_well_model
    system = model.equation_system
    subsystem = driver._well_subsystem(model)
    well_temperatures = [
        v for v in subsystem.variables if v.name == "temperature" and v.domain.dim == 1
    ]
    shifted = system.get_variable_values(well_temperatures, iterate_index=0) + 10.0
    system.set_variable_values(shifted, well_temperatures, iterate_index=0)
    model.update_derived_quantities()
    others = np.setdiff1d(np.arange(system.num_dofs()), subsystem.columns)
    before = system.get_variable_values(iterate_index=0)[others]
    converged, entries = driver._solve_well_subsystem(NewtonSolver(), model, subsystem)
    assert converged
    assert entries[0]["increment"] > 1.0
    assert np.array_equal(system.get_variable_values(iterate_index=0)[others], before)


def test_wells_are_solved_first_only_before_the_chosen_attempts_first_iteration(
    driver, monkeypatch, tmp_path
) -> None:
    """The well solve must precede the first iteration of an attempt with a chosen
    start, retries included, and no other iteration; a failure means the global
    Newton runs from another state than intended."""
    solves = []
    monkeypatch.setattr(driver, "_well_subsystem", lambda model: "subsystem")
    monkeypatch.setattr(
        driver,
        "_solve_well_subsystem",
        lambda solver, model, subsystem: solves.append(model.time_manager.time)
        or (True, []),
    )
    model = _FakeFluxModel([np.array([1.0])])
    log = tmp_path / "wells_first.jsonl"
    driver._solve_wells_first(None, model, [9.0], log)
    for end_time in (10.0, 10.0, 11.0):
        model.time_manager.time = end_time
        model.before_time_step()
        model.before_nonlinear_iteration()
        model.before_nonlinear_iteration()
    assert solves == [10.0, 10.0]
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(e["start"], e["converged"]) for e in entries] == [(9.0, True)] * 2


def test_a_runscript_is_dirty_unless_it_is_the_pinned_one_with_declared_constants(
    driver, tmp_path
) -> None:
    """The case state must say when the runscript is not the pinned commit's."""
    plain = driver.Variant(script="runscript_1")
    coarser = driver.Variant(script="runscript_1", cell_size_multiplier=2.0)
    tree = driver._snapshot_coso(tmp_path / "plain", plain)
    declared_tree = driver._snapshot_coso(tmp_path / "coarser", coarser)
    edited = driver._snapshot_coso(tmp_path / "edited", plain)
    script = edited / "runscript_1.py"
    script.write_text(script.read_text() + "\nNUM_BINS_PER_INTERVAL = 9\n")

    assert not driver._case_state(tree, plain)["dirty"]
    assert not driver._case_state(declared_tree, coarser)["dirty"]
    assert driver._case_state(edited, plain)["dirty"]
    assert driver._case_state(declared_tree, plain)["dirty"]


@pytest.fixture
def two_commit_repository(driver, tmp_path, monkeypatch):
    """A Coso-like repository whose runscript changes between its two commits."""
    import subprocess

    repository = tmp_path / "coso_repository"
    repository.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repository), "-c", "user.name=t", "-c", "user.email=t@t",
             *args],
            check=True, capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip

    git("init", "-q")
    script = repository / "runscript_4_standalone.py"
    commits = []
    for version in (1, 2):
        script.write_text(
            f"CELL_SIZE_MULTIPLIER = 3.0\nNUM_BINS = 3\nVERSION = {version}\n"
        )
        git("add", ".")
        git("commit", "-q", "-m", f"version {version}")
        commits.append(git("rev-parse", "HEAD"))
    monkeypatch.setattr(driver, "COSO_REPOSITORY", repository)
    monkeypatch.setattr(driver, "COSO_COMMIT", commits[0])
    return commits


def test_a_variant_unpacks_its_own_commit_and_is_clean_against_it(
    driver, tmp_path, two_commit_repository
) -> None:
    """A run of a newer standalone version must not silently use the pinned one."""
    first, second = two_commit_repository
    name = "runscript_4_standalone"
    pinned = driver.Variant(script=name)
    newer = driver.Variant(script=name, coso_commit=second)
    tree_pinned = driver._snapshot_coso(tmp_path / "pinned", pinned)
    tree_newer = driver._snapshot_coso(tmp_path / "newer", newer)

    assert "VERSION = 1" in (tree_pinned / f"{name}.py").read_text()
    assert "VERSION = 2" in (tree_newer / f"{name}.py").read_text()
    assert driver._case_state(tree_pinned, pinned)["commit"] == first
    state = driver._case_state(tree_newer, newer)
    assert state["commit"] == second
    assert not state["dirty"]
    # Judged against the pinned commit instead, the newer script would be dirty.
    assert driver._case_state(tree_newer, pinned)["dirty"]


def test_constants_by_name_are_declared_edits_not_dirt(
    driver, tmp_path, two_commit_repository
) -> None:
    """``--set`` keeps an integer an integer, and the state stays clean."""
    name = "runscript_4_standalone"
    variant = driver.Variant(
        script=name,
        coso_commit=two_commit_repository[1],
        constants={"CELL_SIZE_MULTIPLIER": 4.0, "NUM_BINS": 5},
    )
    tree = driver._snapshot_coso(tmp_path / "set", variant)
    text = (tree / f"{name}.py").read_text()

    assert "CELL_SIZE_MULTIPLIER = 4.0" in text
    assert "NUM_BINS = 5\n" in text
    assert not driver._case_state(tree, variant)["dirty"]


def test_a_constant_the_script_lacks_is_an_error(
    driver, tmp_path, two_commit_repository
) -> None:
    variant = driver.Variant(
        script="runscript_4_standalone",
        coso_commit=two_commit_repository[1],
        constants={"NOT_THERE": 1.0},
    )
    with pytest.raises(ValueError, match="no line 'NOT_THERE"):
        driver._snapshot_coso(tmp_path / "missing", variant)


def test_a_constant_given_as_an_expression_is_replaced_and_its_comment_kept(
    driver, tmp_path
) -> None:
    """Times like ``2 * pp.HOUR`` are set in seconds; the comment stays."""
    script = tmp_path / "script.py"
    script.write_text(
        "import porepy as pp\n"
        "TRANSITION_DURATION = 2 * pp.HOUR  # Ramps.\n"
        "INITIAL_SHUTIN_DURATION = 2 * pp.DAY\n"
        "    TRANSITION_DURATION = 5  # not module level\n"
    )
    driver._set_runscript_constants(
        script, {"TRANSITION_DURATION": 1800.0, "INITIAL_SHUTIN_DURATION": 0.0}
    )
    text = script.read_text()

    assert "TRANSITION_DURATION = 1800.0  # Ramps.\n" in text
    assert "INITIAL_SHUTIN_DURATION = 0.0\n" in text
    assert "    TRANSITION_DURATION = 5  # not module level\n" in text


def test_an_assignment_continued_on_the_next_line_is_an_error(driver, tmp_path) -> None:
    script = tmp_path / "script.py"
    script.write_text("BOUNDS = (\n    0.0,\n    1.0,\n)\n")
    with pytest.raises(ValueError, match="no line 'BOUNDS"):
        driver._set_runscript_constants(script, {"BOUNDS": 2.0})


def test_options_are_merged_into_the_scripts_own_petsc_solver(driver) -> None:
    """Only the named option changes; the script's other options stay as it set them."""
    script_options = {"gmres": {"ksp_max_it": 400, "ksp_gmres_restart": 400}}
    solver = SimpleNamespace(solver_options=script_options)
    variant = driver.Variant(
        script="runscript_4_standalone", solver_options={"gmres": {"ksp_rtol": 1e-6}}
    )
    returned = driver._linear_solver(variant, SimpleNamespace(linear_solver=solver))
    assert returned is solver
    assert solver.solver_options == {
        "gmres": {"ksp_max_it": 400, "ksp_gmres_restart": 400, "ksp_rtol": 1e-6}
    }
    assert script_options["gmres"] == {"ksp_max_it": 400, "ksp_gmres_restart": 400}


def test_options_for_a_script_solver_without_petsc_are_refused(driver) -> None:
    variant = driver.Variant(
        script="runscript_4_standalone", solver_options={"gmres": {"ksp_rtol": 1e-6}}
    )
    with pytest.raises(ValueError, match="need a PETSc solver"):
        driver._linear_solver(variant, SimpleNamespace(linear_solver=object()))


def test_main_run_options_leave_the_initialisation_alone(driver) -> None:
    """A looser tolerance meant for the main run must not reach the initialisation."""
    variant = driver.Variant(
        script="runscript_4_standalone",
        main_solver_options={"gmres": {"ksp_rtol": 1e-6}},
    )

    def script_solver():
        return SimpleNamespace(
            solver_options={"gmres": {"ksp_max_it": 400, "ksp_gmres_restart": 400}}
        )

    initialization = driver._linear_solver(
        variant, SimpleNamespace(linear_solver=script_solver()), "initialization"
    )
    main = driver._linear_solver(
        variant, SimpleNamespace(linear_solver=script_solver()), "main"
    )
    assert "ksp_rtol" not in initialization.solver_options["gmres"]
    assert main.solver_options["gmres"] == {
        "ksp_max_it": 400,
        "ksp_gmres_restart": 400,
        "ksp_rtol": 1e-6,
    }
