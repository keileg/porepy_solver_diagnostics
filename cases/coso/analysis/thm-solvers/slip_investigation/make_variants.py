"""Write the runscript_4 variants of the slip-tendency investigation.

Base: the frozen runscript_4.py of the grid series. One change, plus an option:
- the initialisation runs under lithostatic Neumann tractions on all outer faces, with
  three anchor points (as run_example_3's InitializationModel), while the main run keeps
  runscript_4's Dirichlet displacement on all outer faces;
- optionally, per-fault friction coefficients (as run_example_3's back-computation).

The phase is a module constant, since the driver runs initialisation and main run as
two processes: ``*_init.py`` has LITHOSTATIC_INITIALIZATION_PHASE = 1, ``*_main.py`` 0.
"""

import sys
from pathlib import Path

BASE = Path("/workdir/solver_experiments/results/coso/series/runscript_4.py")
OUT = Path(__file__).resolve().parent


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


NEW_CLASS = '''

class LithostaticInitializationBoundaryConditions(
    DepthDisplacementInitialAndBoundaryConditions, BoundaryConditionsMechanicsNeumann
):
    """Initialise under lithostatic tractions, run with Dirichlet displacement.

    In the initialisation process, all outer faces carry the lithostatic traction of
    LithostaticBoundaryStressValues, with three anchor points against rigid motion, as
    in run_example_3's InitializationModel. In the main run, all outer faces are
    Dirichlet as in runscript_4. Only the boundary displacement's change from the
    reference state enters the stress, which is then the extension alone.
    """

    def bc_type_mechanics(self, sd: pp.Grid) -> pp.BoundaryConditionVectorial:
        if LITHOSTATIC_INITIALIZATION_PHASE:
            return BoundaryConditionsMechanicsNeumann.bc_type_mechanics(self, sd)
        return super().bc_type_mechanics(sd)

    def set_boundary_reference_values(self) -> None:
        if not LITHOSTATIC_INITIALIZATION_PHASE:
            # A state loaded from the initialisation carries its Neumann boundary data.
            # This run's own (Dirichlet) data must become the reference instead.
            self.update_all_boundary_conditions()
        super().set_boundary_reference_values()


def restore_initialized_reference_stress(model, state_file: str) -> None:
    """Reset the reference stress to the one found by the initialisation.

    Started from the well-free state, the driver re-derives the reference stress from
    the initialisation's boundary data with this run's discretisation. With Neumann
    data on faces that are now Dirichlet, that corrupts it next to the boundary.
    """
    saved = np.load(state_file)["sd0::reference_solutions::reference_stress"]
    sd, data = model.mdg.subdomains(dim=model.nd, return_data=True)[0]
    assert saved.size == model.nd * sd.num_faces
    pp.set_solution_values(
        name=model.reference_stress_key, values=saved, data=data, reference=True
    )

'''


def variant(
    phase: int,
    friction: dict | None,
    state_file: str | None = None,
    no_thermal_expansion: bool = False,
) -> str:
    text = BASE.read_text()
    text = replace_once(
        text,
        "    HydrostaticBoundaryPressureValues,\n    LithostaticBoundaryStressValues,\n"
        "    ThermalGradientBoundaryTemperatureValues,\n)",
        "    BoundaryConditionsMechanicsNeumann,\n    HydrostaticBoundaryPressureValues,\n"
        "    LithostaticBoundaryStressValues,\n"
        "    ThermalGradientBoundaryTemperatureValues,\n)",
    )
    text = replace_once(
        text,
        "    HagenPoiseuilleWellPermeability,\n    HeterogeneousPermeabilitySpecification,\n",
        "    HagenPoiseuilleWellPermeability,\n    HeterogeneousFrictionCoefficient,\n"
        "    HeterogeneousPermeabilitySpecification,\n",
    )
    text = replace_once(
        text,
        "BOUNDARY_STRAIN_RATE = 1.0e-6  # [1/year], tectonic extension in x.\n",
        "BOUNDARY_STRAIN_RATE = 1.0e-6  # [1/year], tectonic extension in x.\n"
        f"LITHOSTATIC_INITIALIZATION_PHASE = {phase}\n"
        f"FRICTION_COEFFICIENTS = {friction!r}  # None: granodiorite's constant value.\n"
        f"INITIAL_STATE_FILE = {state_file!r}  # The main run's initial state, for its reference stress.\n",
    )
    text = replace_once(
        text,
        "\n\n# ----------------------------------------------------------------------------------\n# Model\n",
        NEW_CLASS
        + "\n# ----------------------------------------------------------------------------------\n# Model\n",
    )
    text = replace_once(
        text,
        "    WellBoundaryConditions,\n    DepthDisplacementInitialAndBoundaryConditions,\n",
        "    WellBoundaryConditions,\n    LithostaticInitializationBoundaryConditions,\n"
        "    HeterogeneousFrictionCoefficient,\n",
    )
    text = replace_once(
        text,
        '        "use_wells": True,\n',
        '        "use_wells": True,\n'
        '        "heterogeneous_friction_coefficient": FRICTION_COEFFICIENTS is not None,\n'
        '        "friction_coefficients": FRICTION_COEFFICIENTS,\n',
    )
    text = replace_once(
        text,
        "    t0 = time.perf_counter()\n    pp.ModelRunner(\n",
        "    if not LITHOSTATIC_INITIALIZATION_PHASE and model.time_manager.time == 0:\n"
        "        restore_initialized_reference_stress(model, INITIAL_STATE_FILE)\n\n"
        "    t0 = time.perf_counter()\n    pp.ModelRunner(\n",
    )
    if no_thermal_expansion:
        text = replace_once(
            text,
            '"solid": pp.SolidConstants(**granodiorite_values),',
            '"solid": pp.SolidConstants(**{**granodiorite_values, "thermal_expansion": 0.0}),',
        )
    return text


if __name__ == "__main__":
    name = sys.argv[1]  # e.g. lith
    friction = eval(sys.argv[2]) if len(sys.argv) > 2 else None
    state_file = sys.argv[3] if len(sys.argv) > 3 else None
    (OUT / f"runscript_4_{name}_init.py").write_text(variant(1, None))
    no_te = len(sys.argv) > 4 and sys.argv[4] == "noTE"
    (OUT / f"runscript_4_{name}_main.py").write_text(
        variant(0, friction, state_file, no_te)
    )
    print("written", name, friction)
