"""Tests that a case spec means what it says.

The campaign's conclusions rest on every run differing from the shipped example only in
the axis under study, so the construction of model parameters is where a silent mistake
would be most expensive.

"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import porepy as pp
import pytest

from solver_experiments.case import (
    ADMISSIBILITY_BOUNDS,
    CaseSpec,
    SolverSpec,
    build_model,
    build_model_params,
)


def injection_pressures(params: dict) -> list[float]:
    """The injection well's pressure at each interval start."""
    return [
        interval.values["pressures"]
        for interval in params["well_schedule"]["injection_well"]
    ]


@pytest.fixture
def shipped() -> dict:
    """Model parameters of the unmodified case."""
    return build_model_params(CaseSpec(), SolverSpec(), folder_name="unused")


def test_default_spec_reproduces_the_shipped_example(shipped):
    """`CaseSpec()` must be the shipped configuration, since it is the baseline."""
    from porepy.examples.geothermal_reservoir import set_model_params

    example = set_model_params()
    assert shipped["well_schedule"] == example["well_schedule"]
    assert np.allclose(
        shipped["lithostatic_stress_multipliers"],
        example["lithostatic_stress_multipliers"],
    )
    for constant in ("dilation_angle", "friction_coefficient"):
        assert getattr(shipped["material_constants"]["solid"], constant) == getattr(
            example["material_constants"]["solid"], constant
        )
    assert shipped["meshing_arguments"] == example["meshing_arguments"]


def test_case_id_names_only_what_differs():
    """The identifier is what results directories are keyed by."""
    assert CaseSpec().case_id == "baseline"
    assert CaseSpec(dilation_angle=0.2).case_id == "dilation_angle=0.2"


def test_only_the_injection_phase_pressures_are_scaled(shipped):
    """The first two protocol entries drive the closed-well initialisation.

    Scaling them would change the initialisation rather than the injection, which is the
    axis actually under study.

    """
    scaled = injection_pressures(
        build_model_params(
            CaseSpec(injection_pressure_scale=2.0), SolverSpec(), folder_name="unused"
        )
    )
    original = injection_pressures(shipped)
    assert scaled[:2] == original[:2]
    assert scaled[2:] == [2.0 * value for value in original[2:]]


def test_shortening_the_schedule_keeps_the_leading_time_points(shipped):
    """A shortened run must be a prefix of the full one, or runs are not comparable."""
    short = build_model_params(
        CaseSpec(schedule_length=3), SolverSpec(), folder_name="unused"
    )
    full_schedule = shipped["time_manager"].schedule.get_array()
    short_schedule = short["time_manager"].schedule.get_array()
    assert np.allclose(short_schedule, full_schedule[:3])
    for name, intervals in short["well_schedule"].items():
        assert intervals == shipped["well_schedule"][name][:3]


def test_end_time_fraction_shortens_only_the_last_interval(shipped):
    """The knob exists to make the expensive final interval affordable."""
    partial = build_model_params(
        CaseSpec(schedule_length=3, end_time_fraction=0.5),
        SolverSpec(),
        folder_name="unused",
    )["time_manager"].schedule.get_array()
    full = shipped["time_manager"].schedule.get_array()
    assert np.allclose(partial[:-1], full[:2])
    assert partial[-1] == pytest.approx(full[1] + 0.5 * (full[2] - full[1]))


def test_solid_constants_other_than_the_swept_one_are_untouched(shipped):
    """Replacing one constant must not reset the example's other basalt values."""
    modified = build_model_params(
        CaseSpec(dilation_angle=0.05), SolverSpec(), folder_name="unused"
    )["material_constants"]["solid"]
    assert modified.dilation_angle == 0.05
    assert modified.residual_aperture == (
        shipped["material_constants"]["solid"].residual_aperture
    )
    assert modified.normal_permeability == (
        shipped["material_constants"]["solid"].normal_permeability
    )


def test_dt_min_reaches_the_time_manager():
    """The stepper's floor is a solver setting, and the runs vary it."""
    parameters = build_model_params(
        CaseSpec(), SolverSpec(dt_min=60.0), folder_name="unused"
    )
    assert parameters["time_manager"].dt_min_max[0] == pytest.approx(60.0)


def test_ramping_the_well_opening_only_adds_stopping_points(shipped):
    """A ramped run must see the same pressure-versus-time as the shipped one.

    The ramp exists to force the stepper to stop more often while the well opens. If
    it also changed the protocol, a difference in solver behaviour could not be
    attributed to the time stepping.

    """
    ramped = build_model_params(
        CaseSpec(schedule_length=3, injection_ramp_steps=4),
        SolverSpec(),
        folder_name="unused",
    )
    times = ramped["time_manager"].schedule.get_array()
    original = shipped["time_manager"].schedule.get_array()[:3]
    assert len(times) == 6
    assert np.allclose(np.asarray(times)[[0, 1, -1]], original)
    # Equal sub-intervals over the opening hour, each above the default dt_min.
    opening = np.diff(np.asarray(times)[1:])
    assert np.allclose(opening, opening[0])
    assert opening[0] > SolverSpec().dt_min

    pressures = injection_pressures(ramped)
    expected = np.interp(times, original, injection_pressures(shipped)[:3])
    assert np.allclose(pressures, expected)


def test_ramp_points_keep_the_well_open(shipped):
    """Each sub-interval of the opening must take the boundary condition type of the
    interval it subdivides; a ramp point inheriting the closed-well type would keep
    the well shut for part of the opening hour."""
    ramped = build_model_params(
        CaseSpec(schedule_length=3, injection_ramp_steps=4),
        SolverSpec(),
        folder_name="unused",
    )
    for name, intervals in ramped["well_schedule"].items():
        original = shipped["well_schedule"][name]
        types = [interval.bc_type for interval in intervals]
        assert types == [original[0].bc_type] + [original[1].bc_type] * 5


def test_injection_temperature_reaches_every_injection_interval():
    """Only the injected fluid changes temperature; the production well's values are
    the shipped ones."""
    params = build_model_params(
        CaseSpec(injection_temperature=290.0), SolverSpec(), folder_name="unused"
    )
    shipped = build_model_params(CaseSpec(), SolverSpec(), folder_name="unused")
    schedule = params["well_schedule"]
    assert all(i.values["temperatures"] == 290.0 for i in schedule["injection_well"])
    assert schedule["production_well"] == shipped["well_schedule"]["production_well"]


def test_no_ramp_leaves_the_schedule_alone(shipped):
    """`injection_ramp_steps=1` must be exactly the shipped schedule."""
    unramped = build_model_params(
        CaseSpec(injection_ramp_steps=1), SolverSpec(), folder_name="unused"
    )
    assert np.allclose(
        unramped["time_manager"].schedule.get_array(),
        shipped["time_manager"].schedule.get_array(),
    )


def test_restart_names_the_previous_run_s_times_file() -> None:
    """PorePy defaults the times file to the new run's own output folder, where a
    restarted run has none yet, so it has to be named explicitly or the restart
    fails."""
    previous = Path("results/previous/viz")
    params = build_model_params(
        CaseSpec(), SolverSpec(), folder_name="results/new/viz", restart_from=previous
    )
    assert params["restart_options"] == {
        "restart": True,
        "pvd_file": previous / "data.pvd",
        "times_file": previous / "times.json",
    }


def test_no_restart_options_without_a_previous_run() -> None:
    """An unrequested restart would silently resume someone else's state."""
    params = build_model_params(CaseSpec(), SolverSpec(), folder_name="results/new/viz")
    assert "restart_options" not in params


def test_global_criteria_keep_the_shipped_tolerances() -> None:
    """The default spec must leave the convergence test exactly as shipped."""
    from porepy.examples.geothermal_reservoir import set_solver_params

    from solver_experiments.case import build_solver_params

    params = build_solver_params(SolverSpec())
    shipped = set_solver_params()
    assert "nl_convergence_criteria" not in params
    for key in ("nl_convergence_inc_atol", "nl_convergence_res_atol"):
        assert params[key] == shipped[key]


def test_increment_tolerance_changes_only_the_increment_test() -> None:
    """A looser increment test must leave the residual test as shipped, since the
    residual is then all that decides convergence; and it must not be dropped
    silently under the block-wise criteria, which replace the global tolerances."""
    from porepy.examples.geothermal_reservoir import set_solver_params

    from solver_experiments.case import build_solver_params

    params = build_solver_params(SolverSpec(increment_atol=1e-5))
    assert params["nl_convergence_inc_atol"] == 1e-5
    assert (
        params["nl_convergence_res_atol"]
        == set_solver_params()["nl_convergence_res_atol"]
    )
    with pytest.raises(ValueError, match="global criteria only"):
        build_solver_params(
            SolverSpec(convergence_criteria="blockwise", increment_atol=1e-5),
            model=_StubModel(),
        )


class _StubModel:
    """Enough of a model for the block-wise metrics, which only wrap and index."""

    class equation_system:  # noqa: N801 - mirrors the attribute it stands in for
        @staticmethod
        def assemble(*args, **kwargs):
            raise AssertionError("the stub model does not assemble")


def test_blockwise_criteria_replace_the_global_tolerances() -> None:
    """PorePy asserts that a criteria dictionary is not accompanied by the individual
    tolerances it would override, so leaving one behind aborts the run."""
    from solver_experiments.case import build_solver_params

    params = build_solver_params(
        SolverSpec(convergence_criteria="blockwise"), model=_StubModel()
    )
    assert set(params["nl_convergence_criteria"]) == {"inc", "res"}
    assert set(params["nl_divergence_criteria"]) == {
        "max_iter",
        "inc_nan",
        "res_nan",
        "inc_bound",
        "res_bound",
    }
    for key in params:
        assert not key.startswith(
            (
                "nl_convergence_inc",
                "nl_convergence_res",
                "nl_divergence_inc",
                "nl_divergence_res",
            )
        )
    assert "nl_max_iterations" not in params


def test_blockwise_criteria_split_increments_and_residuals_differently() -> None:
    """Increments are indexed by variable and residuals by equation; one metric used
    for both would group entries by the wrong blocks."""
    import porepy as pp

    from solver_experiments.case import build_solver_params
    from solver_experiments.convergence import RowScaledEquationMetric

    criteria = build_solver_params(
        SolverSpec(convergence_criteria="blockwise"), model=_StubModel()
    )["nl_convergence_criteria"]
    assert isinstance(criteria["inc"].metric, pp.VariableBasedEuclideanMetric)
    assert isinstance(criteria["res"].metric, RowScaledEquationMetric)


def test_blockwise_divergence_is_not_a_test_of_growth() -> None:
    """A fracture cell changing contact state moves its block nine orders within a
    step, so a bound relative to the block's own earlier value ends the attempt on a
    state change rather than on a runaway iterate."""
    from solver_experiments.case import build_solver_params

    spec = SolverSpec(convergence_criteria="blockwise")
    criteria = build_solver_params(spec, model=_StubModel())["nl_divergence_criteria"]
    for name in ("inc_bound", "res_bound"):
        assert criteria[name].tol == pytest.approx(spec.divergence_bound)
        assert not hasattr(criteria[name], "reference_value")


def test_the_default_unit_system_is_the_shipped_one(shipped) -> None:
    """The baseline must stay the shipped example, units included."""
    from porepy.examples.geothermal_reservoir import set_model_params

    example = set_model_params()["units"]
    assert shipped["units"].kg == example.kg
    assert shipped["units"].m == example.m
    assert shipped["units"].K == example.K


def test_a_named_unit_system_reaches_the_model() -> None:
    """A unit system that silently failed to apply would make every scaling
    measurement a measurement of the shipped one."""
    params = build_model_params(
        CaseSpec(units="pressure_temperature"), SolverSpec(), folder_name="unused"
    )
    assert params["units"].kg == 1.0e7
    assert params["units"].K == 1.0e2


def test_bounds_are_only_counted_by_default(shipped) -> None:
    """The baseline must not cap the Newton increment, or it is no longer shipped."""
    assert "variable_bounds" not in shipped


def test_capping_hands_the_admissibility_bounds_to_the_model() -> None:
    """Capping acts on the same bounds the telemetry counts against, in SI units,
    which the model converts itself."""
    params = build_model_params(
        CaseSpec(), SolverSpec(cap_to_bounds=True), folder_name="unused"
    )
    assert params["variable_bounds"] == ADMISSIBILITY_BOUNDS


def test_injection_duration_appends_one_point_holding_the_last_pressure(
    shipped,
) -> None:
    """Extending the run must change only its length, not the pressure history."""
    params = build_model_params(
        CaseSpec(injection_duration=30 * pp.YEAR), SolverSpec(), folder_name="unused"
    )
    shipped_times = shipped["time_manager"].schedule.get_array()
    times = params["time_manager"].schedule.get_array()
    assert np.array_equal(times[:-1], shipped_times)
    assert np.isclose(times[-1], shipped_times[1] + 30 * pp.YEAR)
    assert injection_pressures(params) == [
        *injection_pressures(shipped),
        injection_pressures(shipped)[-1],
    ]


def test_injection_duration_must_extend_the_shipped_schedule() -> None:
    with pytest.raises(ValueError):
        build_model_params(
            CaseSpec(injection_duration=pp.DAY), SolverSpec(), folder_name="unused"
        )


def test_dt_max_caps_the_initial_step_too() -> None:
    """The shipped initial step is three years, so a one-year bound must reach it, or
    the time manager would start above its own maximum."""
    params = build_model_params(
        CaseSpec(), SolverSpec(dt_max=pp.YEAR), folder_name="unused"
    )
    time_manager = params["time_manager"]
    assert time_manager.dt_min_max[1] == pp.YEAR
    assert time_manager.dt_init == pp.YEAR


@pytest.mark.parametrize(
    ("solver", "flux_owner", "discretization_owner"),
    [
        (SolverSpec(), "DarcysLaw", "DarcysLaw"),
        (
            SolverSpec(darcy_flux_discretization="tpfa"),
            "DarcysLaw",
            "FluxDiscretization",
        ),
        (
            SolverSpec(darcy_flux_discretization="tpfa", differentiable_darcy=True),
            "DarcysLawAd",
            "FluxDiscretization",
        ),
    ],
)
def test_darcy_flux_variants_take_precedence(
    solver, flux_owner, discretization_owner
) -> None:
    """A variant must supply the Darcy flux methods ahead of the shipped DarcysLaw, or
    the run silently uses the shipped flux and the comparison measures nothing."""
    from solver_experiments.case import _model_class

    model_class = _model_class(CaseSpec(), solver)

    def owner(method: str) -> str:
        return next(c for c in model_class.__mro__ if method in c.__dict__).__name__

    assert owner("darcy_flux") == flux_owner
    assert owner("darcy_flux_discretization") == discretization_owner


@pytest.mark.parametrize(
    ("tangential_contact", "owner_name"),
    [
        ("projection", "TangentialContactMechanicsEquation"),
        ("scaled_projection", "ScaledProjectionTangentialContactMechanicsEquation"),
    ],
)
def test_tangential_contact_formulation_takes_precedence(
    tangential_contact: str, owner_name: str
) -> None:
    """The scaled formulation must override the shipped one, or a comparison of the
    two formulations silently runs the shipped one twice."""
    from solver_experiments.case import _model_class

    solver = SolverSpec(tangential_contact=tangential_contact)
    model_class = _model_class(CaseSpec(), solver)
    owner = next(
        c
        for c in model_class.__mro__
        if "tangential_fracture_deformation_equation" in c.__dict__
    )
    assert owner.__name__ == owner_name


@pytest.mark.parametrize("depth", [0.8, 0.6])
def test_well_depth_sets_where_the_wells_end(depth: float) -> None:
    """The mixin must reproduce the shipped wells at the shipped depth, so that the
    geometry changes with the depth alone."""
    from porepy.applications.md_grids.model_geometries import TwoWells3d

    from solver_experiments.case import _WellDepth

    class Shipped(TwoWells3d):
        params = {"domain_sizes": np.array([1e3, 1e3, 1e3])}
        units = pp.Units()

    class Deepened(_WellDepth, Shipped):
        params = {**Shipped.params, "well_depth": depth}

    shipped, deepened = Shipped(), Deepened()
    shipped.set_wells()
    deepened.set_wells()
    for a, b in zip(shipped._wells, deepened._wells):
        assert np.allclose(b.pts[:, 0], a.pts[:, 0])
        assert np.allclose(b.pts[:2, 1], a.pts[:2, 1])
        assert np.isclose(b.pts[2, 1], -depth * 1e3)
        assert b.tags == a.tags


def test_iteration_target_replaces_the_range_rule() -> None:
    """With an iteration target, every interval's dt follows the scaled rule alone; a
    failure means the shipped range rule would still act on the step size."""
    from solver_experiments.case import _time_manager

    params = {"time_manager": pp.TimeManager(schedule=[0, 1, 2], dt_init=0.5)}
    time_manager = _time_manager(
        SolverSpec(iteration_target=8), params, np.array([0.0, 10.0, 20.0])
    )
    for interval in time_manager.schedule.intervals:
        (constraint,) = interval.constraints
        assert isinstance(constraint, pp.time_stepper.ScaledTargetNonlinearIterations)
        assert constraint.target_iterations == 8


@pytest.mark.parametrize("opening_step", [4 * pp.HOUR, pp.DAY, 10 * pp.DAY])
def test_opening_step_changes_only_where_the_stepper_stops(shipped, opening_step):
    """A longer first step after the opening must not change the well protocol.

    The well values are interpolated at the end of each step, so dropping stopping
    points only lengthens the step. If the well schedule were rebuilt from the
    stepper's points instead, the pressures would be interpolated between fewer points
    and the sweep would change the physics along with the step.

    """
    params = build_model_params(
        CaseSpec(), SolverSpec(opening_step=opening_step), folder_name="unused"
    )
    original = shipped["time_manager"].schedule.get_array()
    opening = original[1]
    expected = np.union1d(
        original[(original <= opening) | (original > opening + opening_step)],
        [opening + opening_step],
    )
    times = params["time_manager"].schedule.get_array()
    assert np.allclose(times, expected)
    assert params["well_schedule"] == shipped["well_schedule"]


def test_opening_step_shorter_than_the_first_interval_adds_a_stop(shipped):
    params = build_model_params(
        CaseSpec(), SolverSpec(opening_step=900.0), folder_name="unused"
    )
    original = shipped["time_manager"].schedule.get_array()
    times = params["time_manager"].schedule.get_array()
    assert np.allclose(times, np.insert(original, 2, original[1] + 900.0))


def test_friction_coefficient_reaches_the_solid() -> None:
    params = build_model_params(
        CaseSpec(friction_coefficient=1.0), SolverSpec(), folder_name="unused"
    )
    assert params["material_constants"]["solid"].friction_coefficient == 1.0


def test_capturing_systems_does_not_rename_the_run() -> None:
    """Capture only observes, so a captured run must share its id with the plain one."""
    assert SolverSpec(capture_window=(0.0, 1.0)).solver_id == SolverSpec().solver_id


def test_well_cell_size_refines_only_the_wells(shipped) -> None:
    params = build_model_params(
        CaseSpec(cell_size_well=10.0), SolverSpec(), folder_name="unused"
    )
    assert params["well_meshing_arguments"]["cell_size"] == 10.0
    assert params["meshing_arguments"] == shipped["meshing_arguments"]


@pytest.mark.parametrize(("cell_size", "num_cells"), [(None, 8), (10.0, 80)])
def test_wells_are_meshed_with_the_requested_cell_size(
    tmp_path, monkeypatch, cell_size, num_cells
) -> None:
    """PorePy's well meshing ignores the well cell size (gmsh sizes points, not
    lines), which the harness works around. A failure means the requested size no
    longer reaches the mesh."""
    monkeypatch.chdir(tmp_path)  # gmsh writes its mesh files to the working directory
    model = build_model(
        CaseSpec(cell_size_well=cell_size), SolverSpec(), folder_name="viz"
    )
    model.set_geometry()
    wells = [sd for sd in model.mdg.subdomains(dim=1) if model.is_well_grid(sd)]
    assert [sd.num_cells for sd in wells] == [num_cells, num_cells]


@pytest.mark.parametrize("scale", [0.0, 0.01, 1.0])
def test_drive_scaling_acts_on_open_wells_pressures_only(scale: float) -> None:
    """The scaled drive must leave closed wells and temperatures alone and move an open
    well's wellhead pressure towards its shut-in value. A failure means the probe
    changes something other than the drive."""
    from porepy.examples.geothermal_reservoir import WellBCType

    from solver_experiments.case import _ScaledWellDrive

    class Schedule:
        bc_type = WellBCType.DIRICHLET

        def well_value(self, well_tag: str, variable: str) -> float:
            return {"pressures": 9e6, "temperatures": 300.0}[variable]

        def well_bc_type(self, well_tag: str) -> WellBCType:
            return self.bc_type

    class Scaled(_ScaledWellDrive, Schedule):
        params = {"well_drive_scale": scale}

        def _zero_flux_top_pressure(self, sd) -> float:
            return 6e6

        def _well_grid(self, well_tag: str):
            return None

    model = Scaled()
    assert model.well_value("injection_well", "temperatures") == 300.0
    assert model.well_value("injection_well", "pressures") == 6e6 + scale * 3e6
    model.bc_type = WellBCType.NEUMANN
    assert model.well_value("injection_well", "pressures") == 9e6


def test_the_shipped_drive_adds_no_mixin() -> None:
    """At scale 1 the model class must be the shipped one, so the baseline is
    untouched by the probe's code."""
    from solver_experiments.case import _model_class, _ScaledWellDrive

    assert _ScaledWellDrive not in _model_class(CaseSpec(), SolverSpec()).__mro__
    assert (
        _ScaledWellDrive
        in _model_class(CaseSpec(well_drive_scale=0.1), SolverSpec()).__mro__
    )


def test_geotherm_and_thermal_expansion_reach_the_model(tmp_path, monkeypatch) -> None:
    """The initial well temperatures must follow the requested geotherm and the water
    density must follow the requested thermal expansion. A failure means the case
    labelled as hot is not, or that its columns do not lighten as asked."""
    monkeypatch.chdir(tmp_path)
    gradient, expansion = 0.25, 7.8745e-4
    model = build_model(
        CaseSpec(thermal_gradient=gradient, fluid_thermal_expansion=expansion),
        SolverSpec(),
        folder_name="viz",
    )
    model.prepare_simulation()
    system = model.equation_system
    for well in [sd for sd in model.mdg.subdomains(dim=1) if model.is_well_grid(sd)]:
        temperature = system.evaluate(model.temperature([well]))
        depth = -well.cell_centers[2]
        assert np.allclose(temperature, 293.15 + gradient * depth)
        pressure = model.units.convert_units(
            system.evaluate(model.pressure([well])), "Pa", to_si=True
        )
        density = system.evaluate(model.fluid.density([well]))
        reference = model.reference_variable_values
        reference_pressure = model.units.convert_units(
            reference.pressure, "Pa", to_si=True
        )
        expected = 998.2 * np.exp(
            pp.fluid_values.water["compressibility"] * (pressure - reference_pressure)
            - expansion * (temperature - reference.temperature)
        )
        assert np.allclose(density, model.units.convert_units(expected, "kg*m^-3"))
