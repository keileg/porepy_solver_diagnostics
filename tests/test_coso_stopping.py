"""Tests of the Newton stopping tests the Coso driver can swap in."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import porepy as pp
import pytest
from porepy.numerics.solvers.convergence_check import ConvergenceStatus
from porepy.numerics.solvers.newton_solver import NewtonSolver

COSO_CASE = Path(__file__).parents[1] / "cases" / "coso"


@pytest.fixture
def stopping(monkeypatch):
    monkeypatch.syspath_prepend(str(COSO_CASE))
    import stopping

    return stopping


def _rms_vector(norm: float, size: int = 4) -> np.ndarray:
    """A vector whose root-mean-square is ``norm``."""
    return np.full(size, norm)


def _statuses(criterion, norms: list[float]) -> list[ConvergenceStatus]:
    return [criterion.check(increment=_rms_vector(n))[0] for n in norms]


def test_predicted_increment_stops_once_the_estimated_remainder_is_small(
    stopping,
) -> None:
    criterion = stopping.PredictedIncrementCriterion(1e-8, pp.EuclideanMetric())
    # Remainders: none yet, 1e-3 * 1e-2 / 0.99 ~ 1e-5, 1e-6 * 1e-3 / 0.999 ~ 1e-9.
    assert _statuses(criterion, [1e-1, 1e-3, 1e-6]) == [
        ConvergenceStatus.CONTINUE_ITERATING,
        ConvergenceStatus.CONTINUE_ITERATING,
        ConvergenceStatus.CONVERGED,
    ]


def test_predicted_increment_needs_contraction_and_forgets_between_attempts(
    stopping,
) -> None:
    criterion = stopping.PredictedIncrementCriterion(1e-8, pp.EuclideanMetric())
    # A growing increment predicts nothing.
    assert _statuses(criterion, [1e-6, 2e-6]) == [
        ConvergenceStatus.CONTINUE_ITERATING
    ] * 2
    criterion.reset()
    # After a reset the first increment has no predecessor: 1e-9 passes only by
    # being below the tolerance itself.
    assert _statuses(criterion, [1e-9]) == [ConvergenceStatus.CONVERGED]
    criterion.reset()
    assert _statuses(criterion, [1e-7]) == [ConvergenceStatus.CONTINUE_ITERATING]


def test_the_increment_test_is_replaced_and_the_residual_test_kept(stopping) -> None:
    solver = NewtonSolver(
        {"nl_convergence_inc_atol": 1e-8, "nl_convergence_res_atol": 1e-5}
    )
    stopping.use_predicted_increment(solver)
    criteria = solver.convergence_criteria
    assert set(criteria) == {"inc_pred", "res_abs", "res_rel"}
    assert criteria["inc_pred"].tol == 1e-8
    assert criteria["res_abs"].tol == 1e-5


def test_the_residual_test_is_replaced_and_the_increment_test_kept(stopping) -> None:
    solver = NewtonSolver(
        {"nl_convergence_inc_atol": 1e-8, "nl_convergence_res_atol": 1e-5}
    )
    model = SimpleNamespace(equation_system=SimpleNamespace(assemble=lambda: None))
    stopping.use_row_scaled_residual(solver, model, rtol=1e-6, atol=1e-10)
    criteria = solver.convergence_criteria
    assert set(criteria) == {"inc_abs", "inc_rel", "res_row"}
    assert (criteria["res_row"].rtol, criteria["res_row"].atol) == (1e-6, 1e-10)
    assert criteria["inc_abs"].tol == 1e-8


def test_replacing_a_test_twice_is_an_error(stopping) -> None:
    solver = NewtonSolver({"nl_convergence_inc_atol": 1e-8})
    stopping.use_predicted_increment(solver)
    with pytest.raises(KeyError):
        stopping.use_predicted_increment(solver)
