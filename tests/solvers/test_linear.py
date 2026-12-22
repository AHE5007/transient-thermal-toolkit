import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from tat.solvers import solve_sparse_direct


def test_solve_sparse_direct():
    matrix = csr_matrix(
        [
            [4.0, -1.0],
            [-1.0, 4.0],
        ]
    )
    rhs = np.array([3.0, 3.0])

    result = solve_sparse_direct(matrix, rhs)

    np.testing.assert_allclose(result.solution, [1.0, 1.0])
    assert result.residual_norm < 1e-12
    assert result.relative_residual < 1e-12


def test_reject_dense_matrix():
    with pytest.raises(TypeError):
        solve_sparse_direct(np.eye(2), np.ones(2))


def test_reject_non_square_matrix():
    with pytest.raises(ValueError):
        solve_sparse_direct(csr_matrix((2, 3)), np.ones(2))


def test_reject_invalid_rhs_shape():
    with pytest.raises(ValueError):
        solve_sparse_direct(csr_matrix(np.eye(2)), np.ones((2, 1)))


def test_detect_singular_matrix():
    matrix = csr_matrix(
        [
            [1.0, 2.0],
            [2.0, 4.0],
        ]
    )

    with pytest.raises(RuntimeError, match="singular"):
        solve_sparse_direct(matrix, np.array([3.0, 6.0]))


def test_solve_larger_system():
    expected = np.array([1.0, 2.0, 3.0])

    matrix = csr_matrix(
        [
            [4.0, -1.0, 0.0],
            [-1.0, 4.0, -1.0],
            [0.0, -1.0, 4.0],
        ]
    )
    rhs = matrix @ expected

    result = solve_sparse_direct(matrix, rhs)

    np.testing.assert_allclose(result.solution, expected)
    assert result.relative_residual < 1e-12


def test_solve_nonsymmetric_system():
    expected = np.array([2.0, -1.0])

    matrix = csr_matrix(
        [
            [3.0, 2.0],
            [1.0, 4.0],
        ]
    )
    rhs = matrix @ expected

    result = solve_sparse_direct(matrix, rhs)

    np.testing.assert_allclose(result.solution, expected)
    assert result.relative_residual < 1e-12


def test_zero_rhs():
    matrix = csr_matrix(
        [
            [2.0, -1.0],
            [-1.0, 2.0],
        ]
    )

    result = solve_sparse_direct(matrix, np.zeros(2))

    np.testing.assert_allclose(result.solution, np.zeros(2))
    assert result.residual_norm == 0.0
    assert result.relative_residual == 0.0


def test_reported_residual():
    matrix = csr_matrix(
        [
            [4.0, 1.0],
            [2.0, 3.0],
        ]
    )
    rhs = np.array([5.0, 5.0])

    result = solve_sparse_direct(matrix, rhs)
    expected_residual = np.linalg.norm(matrix @ result.solution - rhs)

    assert result.residual_norm == pytest.approx(expected_residual)


def test_csc_matrix_input():
    matrix = csc_matrix(
        [
            [4.0, -1.0],
            [-1.0, 4.0],
        ]
    )
    rhs = np.array([3.0, 3.0])

    result = solve_sparse_direct(matrix, rhs)

    np.testing.assert_allclose(result.solution, [1.0, 1.0])


def test_reject_nonfinite_matrix():
    matrix = csr_matrix(
        [
            [1.0, np.nan],
            [0.0, 1.0],
        ]
    )

    with pytest.raises(ValueError, match="finite"):
        solve_sparse_direct(matrix, np.ones(2))


def test_reject_nonfinite_rhs():
    matrix = csr_matrix(np.eye(2))

    with pytest.raises(ValueError, match="finite"):
        solve_sparse_direct(matrix, np.array([1.0, np.inf]))


def test_reject_empty_matrix():
    matrix = csr_matrix((0, 0))

    with pytest.raises(ValueError, match="empty"):
        solve_sparse_direct(matrix, np.array([]))


def test_condition_estimation_disabled_by_default():
    matrix = csr_matrix(np.diag([1.0, 100.0]))
    rhs = np.array([1.0, 100.0])

    result = solve_sparse_direct(matrix, rhs)

    assert result.condition_estimate is None


def test_condition_estimation_enabled():
    matrix = csr_matrix(np.diag([1.0, 100.0]))
    rhs = np.array([1.0, 100.0])

    result = solve_sparse_direct(
        matrix,
        rhs,
        estimate_condition=True,
    )

    assert result.condition_estimate == pytest.approx(100.0)
    np.testing.assert_allclose(result.solution, [1.0, 1.0])


def test_condition_estimation_for_identity_matrix():
    matrix = csr_matrix(np.eye(3))
    rhs = np.array([2.0, 3.0, 4.0])

    result = solve_sparse_direct(
        matrix,
        rhs,
        estimate_condition=True,
    )

    assert result.condition_estimate == pytest.approx(1.0)


def test_ill_conditioned_system_estimate():
    matrix = csr_matrix(np.diag([1.0, 1e-10]))
    rhs = np.array([1.0, 1e-10])

    result = solve_sparse_direct(
        matrix,
        rhs,
        estimate_condition=True,
    )

    assert result.condition_estimate == pytest.approx(1e10, rel=1e-4)
    assert result.relative_residual < 1e-12
