"""Tests for the opt-in residual diagnostic of the direct step driver."""

import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import solve_transient_conduction_steps
from tat.mesh import CartesianMesh
from tat.models import internal_conductances


def setup(nx=20):
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(nx,)))
    kwargs = dict(
        cv=cv,
        density=1000.0,
        specific_heat=500.0,
        dt=1.0,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=5,
        internal_conductances=internal_conductances(cv, 10.0),
        boundary_conductances={(0, "lower"): np.array(200.0 / (1.0 / nx) * 0.5)},
        boundary_temperatures={(0, "lower"): np.array(400.0)},
    )
    return kwargs


def test_direct_driver_does_not_recompute_residuals_by_default():
    result = solve_transient_conduction_steps(**setup())

    assert result.residual_norms.shape == (5,)
    assert result.relative_residuals.shape == (5,)
    assert np.all(np.isnan(result.residual_norms))
    assert np.all(np.isnan(result.relative_residuals))
    # The solution itself is unaffected.
    assert np.all(np.isfinite(result.temperatures))


def test_check_residuals_true_reports_the_true_residual():
    result = solve_transient_conduction_steps(**setup(), check_residuals=True)

    assert np.all(np.isfinite(result.residual_norms))
    assert np.max(result.residual_norms) < 1e-7
    assert np.max(result.relative_residuals) < 1e-12


def test_check_residuals_does_not_change_the_solution():
    default = solve_transient_conduction_steps(**setup())
    checked = solve_transient_conduction_steps(**setup(), check_residuals=True)

    np.testing.assert_array_equal(default.temperatures, checked.temperatures)


@pytest.mark.parametrize("method", ["cg", "gmres", "bicgstab", "minres"])
def test_iterative_driver_reports_residuals_regardless_of_the_flag(method):
    kwargs = setup()
    kwargs["linear_solver"] = method
    kwargs["solver_options"] = {"rtol": 1e-10, "maxiter": 500}

    default = solve_transient_conduction_steps(**kwargs)
    explicit = solve_transient_conduction_steps(**kwargs, check_residuals=True)

    assert np.all(np.isfinite(default.residual_norms))
    np.testing.assert_allclose(default.residual_norms, explicit.residual_norms)
