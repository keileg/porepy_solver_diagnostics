"""A time-step cap from the growth rate of well flows.

A producer column can feed its own flow: upflow brings hot fluid up, the column
lightens, and the flow grows at a rate λ (a thermosiphon). Implicit Euler's step
operator for such a mode, 1 - λ dt, is singular at λ dt = 1, and Newton fails on steps
near or past it. The cap here keeps λ dt below a chosen fraction, with λ estimated
from the wells' wellhead fluxes over the last accepted step.

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import porepy as pp


def wellhead_fluxes(model, names: list[str]) -> dict[str, float]:
    """Darcy flux through the wellhead face of each named well, in model units.

    The wellhead is the face of the well's grid on the domain boundary; a well split
    into several grids by fracture crossings has it on its top grid only. The flux
    excludes the mobility, as the model's ``darcy_flux`` does.

    Raises:
        ValueError: If a name matches no well with a wellhead.

    """
    fluxes = {}
    for well in model.mdg.subdomains(dim=1):
        if not model.is_well_grid(well):
            continue
        name = model.well_network.wells[well.well_num].tags.get("well_name")
        wellhead = np.flatnonzero(well.tags["domain_boundary_faces"])
        if name not in names or wellhead.size == 0:
            continue
        flux = model.equation_system.evaluate(model.darcy_flux([well]))
        fluxes[name] = float(flux[wellhead[0]])
    missing = sorted(set(names) - set(fluxes))
    if missing:
        raise ValueError(f"No well with a wellhead is named {missing}.")
    return fluxes


def implied_growth_rates(
    previous: dict[str, float] | None, current: dict[str, float], dt: float
) -> dict[str, float]:
    """Growth rate [1/s] of each flux, from one implicit-Euler step of length dt.

    Implicit Euler on q' = λq multiplies q by f = 1/(1 - λ dt) per step, so a step
    from q_prev to q implies λ = (1 - q_prev/q)/dt. A flux that was zero, or changed
    sign, implies no rate and is left out.

    """
    if previous is None:
        return {}
    rates = {}
    for name, flux in current.items():
        before = previous[name]
        if before != 0.0 and np.sign(before) == np.sign(flux):
            rates[name] = (1.0 - before / flux) / dt
    return rates


def growth_rate_cap(rates: dict[str, float], fraction: float) -> float:
    """Largest dt [s] with λ dt at most ``fraction`` for every growing flux."""
    fastest = max(rates.values(), default=0.0)
    return fraction / fastest if fastest > 0.0 else np.inf


class WellFlowGrowthCap(pp.time_stepper.TimeStepConstraint):
    """Caps dt at a fraction of the inverse growth rate of chosen wells' flows.

    A producer column can feed its own flow: upflow brings hot fluid up, the column
    lightens, and the flow grows at a rate λ (a thermosiphon). Implicit Euler on
    q' = λq has the step operator 1 - λ dt, singular at λ dt = 1: steps near it
    amplify Newton's updates of the flow, and steps beyond it reverse it. After each
    accepted step, λ is estimated from each well's wellhead flux
    (:func:`implied_growth_rates`), and the next step is capped at ``fraction``/λ for
    the fastest growing well. A failed attempt suggests no cap and is not remembered.

    Each accepted step writes its end time, dt, the wellhead fluxes, the growth rates
    and the cap (null for none) to ``path``.

    """

    def __init__(self, names: list[str], fraction: float, path: Path) -> None:
        self.names = names
        self.fraction = fraction
        self.path = path
        self._previous: dict[str, float] | None = None

    def suggest_dt(self, dt: float, context: dict) -> float:
        if not context["nonlinear_solver_status"].is_converged():
            return np.inf
        model = context["model"]
        # The scheduler passes the next interval's starting dt when the step ended on
        # an interval start; the step just taken is still the time manager's dt.
        dt = model.time_manager.dt
        fluxes = wellhead_fluxes(model, self.names)
        rates = implied_growth_rates(self._previous, fluxes, dt)
        self._previous = fluxes
        cap = growth_rate_cap(rates, self.fraction)
        _append_json_line(
            self.path,
            {
                "time": model.time_manager.time,
                "dt": dt,
                "fluxes": fluxes,
                "growth_rates": rates,
                "cap": cap if np.isfinite(cap) else None,
            },
        )
        return cap


def cap_dt_by_well_flow_growth(
    intervals: list, names: list[str], fraction: float, path: Path
) -> None:
    """Add a :class:`WellFlowGrowthCap` to every interval of a time schedule.

    The scheduler takes the smallest dt its constraints suggest, so the existing
    control still applies. One cap serves all intervals, so its growth estimate
    carries across interval boundaries.

    Parameters:
        intervals: The schedule's intervals, e.g. ``time_manager.schedule.intervals``.
        names: Names of the wells whose wellhead flux growth caps dt.
        fraction: Largest λ dt a step may take.
        path: JSON-lines log, one line per accepted step.

    """
    cap = WellFlowGrowthCap(names, fraction, path)
    # Intervals may share one constraint list: PorePy's TimeManager does so when built
    # from a plain array of schedule points. Appending to it once per interval would
    # make every step consult the cap several times.
    lists = {id(interval.constraints): interval.constraints for interval in intervals}
    for constraints in lists.values():
        constraints.append(cap)


def _append_json_line(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a") as file:
        file.write(json.dumps(entry) + "\n")
