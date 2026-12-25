"""Validation and failure behaviour of the high-level drivers.

These pin the error paths documented in USER_GUIDE §19: malformed
driver arguments are rejected before any assembly, a failed explicit
Newton solve raises (rather than silently degrading), and the
opt-in residual diagnostic also works through the iterative path.
"""

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.properties import CallableProperty


def _problem(**overrides):
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(8,))
    cv = ControlVolume(mesh)
    kwargs = dict(
        conductivity=10.0,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    kwargs.update(overrides)
    return ConductionProblem(cv, **kwargs), cv


def test_solve_rejects_non_positive_dt_and_step_count():
    problem, cv = _problem()
    initial = np.full(cv.shape, 300.0)

    with pytest.raises(ValueError, match="dt must be finite and positive"):
        problem.solve(dt=0.0, n_steps=1, initial_temperature=initial)
    with pytest.raises(ValueError, match="n_steps"):
        problem.solve(dt=1.0, n_steps=0, initial_temperature=initial)


def test_solve_rejects_bad_solver_options_type():
    problem, cv = _problem()

    with pytest.raises(TypeError, match="solver_options"):
        problem.solve(
            dt=1.0,
            n_steps=1,
            initial_temperature=np.full(cv.shape, 300.0),
            linear_solver="cg",
            solver_options="fast",
        )


def test_advance_rejects_out_of_range_theta():
    problem, cv = _problem()
    initial = np.full(cv.shape, 300.0)

    with pytest.raises(ValueError, match=r"theta must lie in \[0, 1\]"):
        problem.advance([0.0, 1.0], initial, theta=1.5)
    with pytest.raises(TypeError, match="theta must be a real number"):
        problem.advance([0.0, 1.0], initial, theta="half")


def test_transient_drivers_reject_non_positive_density():
    problem, cv = _problem(density=-5.0)

    with pytest.raises(ValueError, match="density"):
        problem.solve(
            dt=1.0,
            n_steps=1,
            initial_temperature=np.full(cv.shape, 300.0),
        )


def test_explicit_newton_failure_raises_instead_of_degrading():
    problem, _cv = _problem(
        conductivity=CallableProperty(
            lambda T: 10.0 + 0.05 * (T - 300.0) + 0.001 * (T - 300.0) ** 2
        )
    )

    with pytest.raises(RuntimeError, match="Newton iteration did not converge"):
        problem.solve_steady(
            nonlinear_solver="newton", picard_max_iterations=1
        )

    # The same budget under "auto" also fails loudly, with the generic
    # nonlinear-iteration message.
    with pytest.raises(RuntimeError, match="did not converge"):
        problem.solve_steady(picard_max_iterations=1)


def test_check_residuals_reports_true_residual_for_cg_solve():
    problem, cv = _problem()
    initial = np.full(cv.shape, 300.0)

    checked = problem.solve(
        dt=1.0,
        n_steps=3,
        initial_temperature=initial,
        linear_solver="cg",
        check_residuals=True,
    )
    unchecked = problem.solve(
        dt=1.0,
        n_steps=3,
        initial_temperature=initial,
        linear_solver="cg",
    )

    assert checked.residual_norms.shape == (3,)
    assert np.all(np.isfinite(checked.residual_norms))
    # The recomputed true residuals are at CG convergence level.
    assert np.all(checked.relative_residuals < 1e-6)
    # The diagnostic does not change the solution.
    np.testing.assert_allclose(
        checked.temperatures, unchecked.temperatures, rtol=0, atol=1e-8
    )
