"""Newton stopping tests that replace the Coso scripts' global ones, one at a time.

The scripts stop Newton when the root-mean-square of the whole residual is below one
absolute tolerance and that of the whole increment below another. Each function here
swaps one of the two tests and leaves the other, and the cap test, as they are:

- :func:`use_row_scaled_residual` measures every equation block in solution units
  (:class:`~solver_experiments.convergence.RowScaledEquationMetric`) against a floor
  and against its own value at the first check of the attempt.
- :func:`use_predicted_increment` stops when the increment still to come, estimated
  from the contraction of the last two increments, is below the script's tolerance.

"""

from __future__ import annotations

import numpy as np
import porepy as pp
from porepy.numerics.solvers.convergence_check import (
    ConvergenceCriterion,
    ConvergenceStatus,
)

from solver_experiments.convergence import RowScaledEquationMetric

RESIDUAL_KEYS = ("res_abs", "res_rel")
INCREMENT_KEYS = ("inc_abs", "inc_rel")


class PredictedIncrementCriterion(ConvergenceCriterion):
    """Stop when the increment still to come is estimated below a tolerance.

    With ``r`` the ratio of the last two increment norms, the remaining change of a
    contracting iteration is about ``norm * r / (1 - r)``. Under quadratic convergence
    that is the next increment, so stopping on it saves the iteration that only
    confirms convergence. The estimate needs two increments; an increment below the
    tolerance itself also passes, so the test is never stricter than an absolute test
    with the same tolerance.

    Parameters:
        tol: Tolerance on the estimated remaining change, in the metric's units.
        metric: Metric giving a single ``"norm"`` entry.

    """

    def __init__(self, tol: float, metric: pp.Metric) -> None:
        self.tol = tol
        self.metric = metric
        self._previous: float | None = None

    def reset(self) -> None:
        self._previous = None

    def check(self, increment: np.ndarray, **kwargs) -> tuple[ConvergenceStatus, dict]:
        norm = self.metric(increment)["norm"]
        estimate = np.inf
        if self._previous is not None and self._previous > 0.0:
            ratio = norm / self._previous
            if ratio < 1.0:
                estimate = norm * ratio / (1.0 - ratio)
        self._previous = norm
        converged = norm < self.tol or estimate < self.tol
        status = (
            ConvergenceStatus.CONVERGED
            if converged
            else ConvergenceStatus.CONTINUE_ITERATING
        )
        return status, {"norm": norm, "estimate": float(estimate)}


def _replace(criteria: dict, old: tuple[str, ...], new_key: str, new) -> None:
    missing = [key for key in old if key not in criteria]
    if missing:
        raise ValueError(f"The solver has no criteria {missing} to replace.")
    for key in old:
        del criteria[key]
    criteria[new_key] = new


def use_row_scaled_residual(solver, model, rtol: float, atol: float) -> None:
    """Replace the global residual test by a row-scaled test per equation block.

    A block passes when its row-scaled root-mean-square is below
    ``atol + rtol * reference``, the reference being its value at the attempt's
    first check (after the first update). The increment test is kept.

    """
    _replace(
        solver.convergence_criteria,
        RESIDUAL_KEYS,
        "res_row",
        pp.solvers.ResidualBasedCombinedCriterion(
            atol=atol, rtol=rtol, metric=RowScaledEquationMetric(model)
        ),
    )


def use_predicted_increment(solver) -> None:
    """Replace the absolute increment test by the predicted-increment test.

    The tolerance and the metric are the replaced test's, so only the stopping rule
    changes. The residual test is kept.

    """
    old = solver.convergence_criteria["inc_abs"]
    if not np.isinf(solver.convergence_criteria["inc_rel"].tol):
        raise ValueError("A relative increment test is active; it would be dropped.")
    _replace(
        solver.convergence_criteria,
        INCREMENT_KEYS,
        "inc_pred",
        PredictedIncrementCriterion(tol=old.tol, metric=old.metric),
    )
