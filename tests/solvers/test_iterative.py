import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from tat.solvers.iterative import (
    make_ilu_preconditioner,
    make_jacobi_preconditioner,
    solve_iterative,
)


def spd_system():
    matrix = csr_matrix([
        [4.0, -1.0, 0.0],
        [-1.0, 4.0, -1.0],
        [0.0, -1.0, 3.0],
    ])
    expected = np.array([1.0, 2.0, -1.0])
    return matrix, matrix @ expected, expected


@pytest.mark.parametrize("method", ["cg", "gmres", "bicgstab", "minres"])
def test_iterative_methods_solve_spd_system(method):
    matrix, rhs, expected = spd_system()
    result = solve_iterative(matrix, rhs, method=method, rtol=1e-11)
    np.testing.assert_allclose(result.solution, expected, rtol=1e-9, atol=1e-10)
    assert result.converged
    assert result.info == 0
    assert result.residual_norm < 1e-9
    if method == "gmres":
        # GMRES always records SciPy's preconditioned residual estimates.
        assert result.iterations == result.residual_history.size
    else:
        # The per-iteration residual history is opt-in; the iteration count
        # is exact either way.
        assert result.residual_history.size == 0
        assert result.iterations > 0


def test_cg_with_jacobi_preconditioner():
    matrix, rhs, expected = spd_system()
    preconditioner = make_jacobi_preconditioner(matrix)
    result = solve_iterative(matrix, rhs, method="cg", M=preconditioner)
    np.testing.assert_allclose(result.solution, expected, rtol=1e-8, atol=1e-10)


def test_gmres_with_ilu_preconditioner():
    matrix, rhs, expected = spd_system()
    preconditioner = make_ilu_preconditioner(matrix)
    result = solve_iterative(matrix, rhs, method="gmres", M=preconditioner)
    np.testing.assert_allclose(result.solution, expected, rtol=1e-8, atol=1e-10)


def test_nonsymmetric_system_with_gmres():
    matrix = csr_matrix([[3.0, 2.0], [1.0, 4.0]])
    expected = np.array([2.0, -1.0])
    result = solve_iterative(matrix, matrix @ expected, method="gmres")
    np.testing.assert_allclose(result.solution, expected, rtol=1e-9, atol=1e-10)
    assert result.converged


def test_nonconvergence_is_reported_not_hidden():
    matrix = csr_matrix([
        [4.0, -1.0, 0.0],
        [-1.0, 4.0, -1.0],
        [0.0, -1.0, 3.0],
    ])
    result = solve_iterative(matrix, np.ones(3), method="cg", maxiter=1, rtol=1e-14)
    assert not result.converged
    assert result.info > 0


def test_reject_dense_matrix():
    with pytest.raises(TypeError):
        solve_iterative(np.eye(2), np.ones(2))


def test_reject_invalid_method():
    matrix, rhs, _ = spd_system()
    with pytest.raises(ValueError, match="method"):
        solve_iterative(matrix, rhs, method="bicg")


def test_reject_invalid_rhs():
    matrix, _, _ = spd_system()
    with pytest.raises(ValueError, match="rhs"):
        solve_iterative(matrix, np.ones((3, 1)))


def test_reject_zero_diagonal_for_jacobi():
    with pytest.raises(ValueError, match="diagonal"):
        make_jacobi_preconditioner(csr_matrix([[0.0, 1.0], [1.0, 2.0]]))




def test_reject_nonsquare_matrix():
    A = csr_matrix([[1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres")


def test_reject_empty_matrix():
    A = csr_matrix((0, 0))
    b = np.array([])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres")


def test_reject_nonfinite_matrix_values():
    A = csr_matrix([[np.nan, 0.0],
                    [0.0, 1.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres")


def test_reject_nonfinite_rhs():
    A = csr_matrix([[2.0, 0.0],
                    [0.0, 3.0]])
    b = np.array([1.0, np.inf])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres")


def test_reject_invalid_x0_shape():
    A = csr_matrix([[2.0, 0.0],
                    [0.0, 3.0]])
    b = np.array([1.0, 2.0])
    x0 = np.array([0.0])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres", x0=x0)


def test_reject_nonfinite_x0():
    A = csr_matrix([[2.0, 0.0],
                    [0.0, 3.0]])
    b = np.array([1.0, 2.0])
    x0 = np.array([0.0, np.nan])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres", x0=x0)


@pytest.mark.parametrize("rtol", [-1.0, np.nan, np.inf])
def test_reject_invalid_rtol(rtol):
    A = csr_matrix([[2.0, 0.0],
                    [0.0, 3.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres", rtol=rtol)


@pytest.mark.parametrize("atol", [-1.0, np.nan, np.inf])
def test_reject_invalid_atol(atol):
    A = csr_matrix([[2.0, 0.0],
                    [0.0, 3.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres", atol=atol)


@pytest.mark.parametrize("maxiter", [0, -1])
def test_reject_invalid_maxiter(maxiter):
    A = csr_matrix([[2.0, 0.0],
                    [0.0, 3.0]])
    b = np.array([1.0, 2.0])

    with pytest.raises(ValueError):
        solve_iterative(A, b, method="gmres", maxiter=maxiter)



def test_true_residual_norm_matches_independent_calculation():
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    result = solve_iterative(
        A,
        b,
        method="cg",
        rtol=1e-12,
        atol=0.0,
    )

    residual = b - A @ result.solution
    expected_norm = np.linalg.norm(residual)

    assert result.converged
    assert result.residual_norm == pytest.approx(
        expected_norm,
        rel=1e-10,
        abs=1e-14,
    )


def test_relative_residual_matches_independent_calculation():
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    result = solve_iterative(
        A,
        b,
        method="cg",
        rtol=1e-12,
        atol=0.0,
    )

    residual = b - A @ result.solution
    expected_relative_residual = (
        np.linalg.norm(residual) / np.linalg.norm(b)
    )

    assert result.relative_residual == pytest.approx(
        expected_relative_residual,
        rel=1e-10,
        abs=1e-14,
    )


def test_residual_history_contains_finite_values():
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    result = solve_iterative(
        A,
        b,
        method="cg",
        rtol=1e-12,
        atol=0.0,
        track_residual_history=True,
    )

    assert np.all(np.isfinite(result.residual_history))
    assert len(result.residual_history) > 0


def test_residual_history_is_off_by_default_and_costs_no_extra_matvecs():
    # Without tracking, CG performs (essentially) one matvec per iteration,
    # like SciPy's own solver; tracking adds one full SpMV per iteration.
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])
    b = np.array([1.0, 2.0])

    def counting_operator():
        count = [0]

        def matvec(x):
            count[0] += 1
            return A @ x

        return LinearOperator(A.shape, matvec=matvec, dtype=float), count

    plain_operator, plain_count = counting_operator()
    plain = solve_iterative(plain_operator, b, method="cg", rtol=1e-12)

    tracked_operator, tracked_count = counting_operator()
    tracked = solve_iterative(
        tracked_operator, b, method="cg", rtol=1e-12,
        track_residual_history=True,
    )

    # Same solution and iteration count with and without tracking.
    np.testing.assert_allclose(plain.solution, tracked.solution, rtol=1e-12)
    assert plain.iterations == tracked.iterations
    assert plain.residual_history.size == 0
    assert tracked.residual_history.size == plain.iterations
    # The tracked run pays roughly twice the matvecs of the plain one.
    assert plain_count[0] <= plain.iterations + 2
    assert tracked_count[0] >= 2 * plain.iterations - 2


def test_track_residual_history_must_be_a_boolean():
    matrix, rhs, _ = spd_system()
    with pytest.raises(TypeError, match="track_residual_history"):
        solve_iterative(matrix, rhs, track_residual_history=1)


def test_initial_guess_close_to_solution():
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    exact_solution = np.linalg.solve(A.toarray(), b)

    x0 = exact_solution + np.array([1e-8, -1e-8])

    result = solve_iterative(
        A,
        b,
        method="cg",
        x0=x0,
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(
        result.solution,
        exact_solution,
        rtol=1e-9,
        atol=1e-10,
    )



def test_zero_rhs_converges_to_zero_solution():
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.zeros(2)

    result = solve_iterative(
        A,
        b,
        method="cg",
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(result.solution, np.zeros(2), atol=1e-12)
    assert result.residual_norm == pytest.approx(0.0, abs=1e-12)


def test_zero_rhs_with_zero_initial_guess():
    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.zeros(2)
    x0 = np.zeros(2)

    result = solve_iterative(
        A,
        b,
        method="cg",
        x0=x0,
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(result.solution, x0, atol=1e-12)



# ============================================================
# Batch 2: Preconditioner, mathematical system, and failure tests
# ============================================================


# ------------------------------------------------------------
# A. Preconditioner validation
# ------------------------------------------------------------

def test_jacobi_rejects_dense_matrix():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])

    with pytest.raises((TypeError, ValueError)):
        make_jacobi_preconditioner(A)


def test_jacobi_rejects_nonsquare_matrix():
    A = csr_matrix([[1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0]])

    with pytest.raises(ValueError):
        make_jacobi_preconditioner(A)


def test_ilu_rejects_dense_matrix():
    A = np.array([[4.0, 1.0], [1.0, 3.0]])

    with pytest.raises((TypeError, ValueError)):
        make_ilu_preconditioner(A)


def test_ilu_rejects_nonsquare_matrix():
    A = csr_matrix([[1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0]])

    with pytest.raises(ValueError):
        make_ilu_preconditioner(A)


def test_ilu_rejects_invalid_drop_tol():
    A = csr_matrix([[4.0, 1.0], [1.0, 3.0]])

    with pytest.raises(ValueError):
        make_ilu_preconditioner(A, drop_tol=-1.0)


def test_ilu_rejects_invalid_fill_factor():
    A = csr_matrix([[4.0, 1.0], [1.0, 3.0]])

    with pytest.raises(ValueError):
        make_ilu_preconditioner(A, fill_factor=0.0)


# ------------------------------------------------------------
# B. Broader mathematical systems
# ------------------------------------------------------------

def test_minres_solves_symmetric_indefinite_system():
    A = csr_matrix([
        [2.0, 0.0],
        [0.0, -3.0],
    ])

    x_exact = np.array([1.0, 2.0])
    b = A @ x_exact

    result = solve_iterative(
        A,
        b,
        method="minres",
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(
        result.solution,
        x_exact,
        rtol=1e-9,
        atol=1e-10,
    )


def test_bicgstab_solves_nonsymmetric_system():
    A = csr_matrix([
        [4.0, 1.0],
        [2.0, 3.0],
    ])

    x_exact = np.array([1.0, 2.0])
    b = A @ x_exact

    result = solve_iterative(
        A,
        b,
        method="bicgstab",
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(
        result.solution,
        x_exact,
        rtol=1e-9,
        atol=1e-10,
    )


def test_gmres_with_small_restart():
    A = csr_matrix([
        [4.0, 1.0],
        [2.0, 3.0],
    ])

    x_exact = np.array([1.0, 2.0])
    b = A @ x_exact

    result = solve_iterative(
        A,
        b,
        method="gmres",
        restart=2,
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(
        result.solution,
        x_exact,
        rtol=1e-9,
        atol=1e-10,
    )


# ------------------------------------------------------------
# C. LinearOperator support
# ------------------------------------------------------------

def test_cg_accepts_linear_operator():
    A_dense = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    A = LinearOperator(
        shape=A_dense.shape,
        matvec=lambda x: A_dense @ x,
        dtype=np.float64,
    )

    x_exact = np.array([1.0, 2.0])
    b = A_dense @ x_exact

    result = solve_iterative(
        A,
        b,
        method="cg",
        rtol=1e-10,
        atol=0.0,
    )

    assert result.converged
    assert np.allclose(
        result.solution,
        x_exact,
        rtol=1e-9,
        atol=1e-10,
    )


# ------------------------------------------------------------
# D. Controlled failure mode
# ------------------------------------------------------------

def test_negative_solver_info_reports_nonconvergence(monkeypatch):
    import tat.solvers.iterative as iterative_module

    A = csr_matrix([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    b = np.array([1.0, 2.0])

    def fake_cg(A, b, **kwargs):
        return np.zeros_like(b), -1

    monkeypatch.setattr(iterative_module, "cg", fake_cg)

    result = solve_iterative(
        A,
        b,
        method="cg",
    )

    assert not result.converged



def test_iteration_count_matches_scipy_when_iteration_limit_is_hit():
    # A tridiagonal system of size 200 does not converge in 5 CG iterations,
    # so SciPy returns the number of performed iterations in ``info``.
    n = 200
    matrix = csr_matrix(
        np.diag(np.full(n, 2.0))
        + np.diag(np.full(n - 1, -1.0), 1)
        + np.diag(np.full(n - 1, -1.0), -1)
    )

    result = solve_iterative(matrix, np.ones(n), method="cg", maxiter=5)

    assert not result.converged
    assert result.info == 5
    assert result.iterations == result.info
