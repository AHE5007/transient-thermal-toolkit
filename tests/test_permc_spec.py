"""Tests for the direct-solver ordering option (permc_spec)."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix, diags, identity, kron
from scipy.sparse.linalg import splu

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem
from tat.solvers.linear import PERMC_SPECS, default_permc_spec, solve_sparse_direct


def test_default_permc_spec_is_3d_only():
    assert default_permc_spec((10,)) is None
    assert default_permc_spec((10, 10)) is None
    assert default_permc_spec((10, 10, 10)) == "MMD_AT_PLUS_A"


def test_solve_sparse_direct_accepts_every_permc_spec():
    matrix = csc_matrix([[4.0, -1.0], [-1.0, 3.0]])
    rhs = np.array([1.0, 2.0])
    reference = solve_sparse_direct(matrix, rhs).solution

    for spec in PERMC_SPECS:
        result = solve_sparse_direct(matrix, rhs, permc_spec=spec)
        np.testing.assert_allclose(result.solution, reference)
        assert result.relative_residual < 1e-12


def test_solve_sparse_direct_rejects_unknown_permc_spec():
    with pytest.raises(ValueError, match="permc_spec"):
        solve_sparse_direct(csc_matrix(np.eye(2)), np.ones(2), permc_spec="fake")


def test_3d_problem_uses_the_mmd_ordering_by_default_and_gives_the_same_answer():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(6, 6, 6)))
    bc = [
        PrescribedTemperature(axis, side, 400.0)
        for axis in range(3)
        for side in ("lower", "upper")
    ]
    problem = ConductionProblem(
        cv, conductivity=15.0, density=7800.0, specific_heat=500.0,
        boundary_conditions=bc,
    )

    default = problem.solve_steady()
    colamd = problem.solve_steady(permc_spec="COLAMD")
    mmd = problem.solve_steady(permc_spec="MMD_AT_PLUS_A")

    np.testing.assert_allclose(default, mmd, atol=1e-10)
    np.testing.assert_allclose(colamd, mmd, atol=1e-8)
    np.testing.assert_allclose(default, 400.0, atol=1e-8)


def test_3d_step_driver_factors_with_mmd_and_matches_colamd():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(5, 5, 5)))
    bc = [
        PrescribedTemperature(axis, side, 350.0)
        for axis in range(3)
        for side in ("lower", "upper")
    ]

    def run(permc_spec):
        problem = ConductionProblem(
            cv, conductivity=15.0, density=7800.0, specific_heat=500.0,
            boundary_conditions=bc,
        )
        return problem.advance(
            np.linspace(0.0, 2.0, 5), 300.0, permc_spec=permc_spec
        )

    default = run(None)
    colamd = run("COLAMD")
    np.testing.assert_allclose(
        default.final_temperature, colamd.final_temperature, atol=1e-8
    )


def test_mmd_ordering_has_less_fill_than_colamd_in_3d():
    # A small 3-D conduction-like matrix: the MMD ordering reduces fill.
    n = 8
    one_dimensional = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    matrix = (
        kron(kron(one_dimensional, identity(n)), identity(n))
        + kron(kron(identity(n), one_dimensional), identity(n))
        + kron(kron(identity(n), identity(n)), one_dimensional)
    ).tocsc()

    colamd = splu(matrix, permc_spec="COLAMD")
    mmd = splu(matrix, permc_spec="MMD_AT_PLUS_A")

    assert mmd.L.nnz + mmd.U.nnz < colamd.L.nnz + colamd.U.nnz
