import warnings
from dataclasses import dataclass

import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import (
    LinearOperator,
    MatrixRankWarning,
    onenormest,
    splu,
    spsolve,
)
from scipy.sparse.linalg import norm as sparse_norm


@dataclass
class LinearSolveResult:
    solution: np.ndarray
    residual_norm: float
    relative_residual: float
    condition_estimate: float | None = None


#: SuperLU column-ordering options accepted by :func:`solve_sparse_direct`.
PERMC_SPECS = (
    "COLAMD",
    "MMD_AT_PLUS_A",
    "MMD_ATA",
    "NATURAL",
)


def default_permc_spec(shape):
    """Column ordering for a 3-D fill-in reduction, or ``None`` for 2-D.

    SuperLU's default ``COLAMD`` ordering is tuned for 2-D graph structure;
    on a 3-D conduction graph it produces roughly twice the fill of
    ``MMD_AT_PLUS_A``.  ``None`` leaves the SciPy default in place, which
    keeps the 1-D/2-D results (and the benchmark) bit-identical.
    """
    shape = tuple(shape)
    if len(shape) >= 3:
        return "MMD_AT_PLUS_A"
    return None


def solve_sparse_direct(
    matrix,
    rhs,
    *,
    estimate_condition: bool = False,
    permc_spec=None,
) -> LinearSolveResult:
    """Solve a sparse linear system using a direct solver.

    ``permc_spec`` selects the SuperLU column ordering; see
    :data:`PERMC_SPECS`.  ``None`` uses SciPy's default (``COLAMD``).
    """

    if not issparse(matrix):
        raise TypeError("matrix must be a SciPy sparse matrix.")

    matrix = matrix.tocsc()
    rhs = np.asarray(rhs, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")

    if matrix.shape[0] == 0:
        raise ValueError("matrix must not be empty.")

    if rhs.ndim != 1 or rhs.size != matrix.shape[0]:
        raise ValueError("rhs must be a 1D vector matching the matrix size.")

    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("matrix must contain only finite values.")

    if permc_spec is not None and permc_spec not in PERMC_SPECS:
        raise ValueError(f"permc_spec must be one of {PERMC_SPECS} or None.")

    if not np.all(np.isfinite(rhs)):
        raise ValueError("rhs must contain only finite values.")

    condition_estimate = None

    if estimate_condition:
        try:
            lu = splu(matrix, permc_spec=permc_spec) if permc_spec else splu(matrix)
            solution = lu.solve(rhs)

            inverse_operator = LinearOperator(
                matrix.shape,
                matvec=lu.solve,
                rmatvec=lambda vector: lu.solve(vector, trans="T"),
                dtype=matrix.dtype,
            )

            condition_estimate = float(
                sparse_norm(matrix, ord=1) * onenormest(inverse_operator)
            )

        except RuntimeError as exc:
            raise RuntimeError(
                "The linear system is singular or factorization failed."
            ) from exc

    else:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                if permc_spec:
                    solution = splu(matrix, permc_spec=permc_spec).solve(rhs)
                else:
                    solution = spsolve(matrix, rhs)

        except MatrixRankWarning as exc:
            raise RuntimeError("The linear system is singular.") from exc

    if not np.all(np.isfinite(solution)):
        raise RuntimeError("The solver produced a non-finite solution.")

    residual = matrix @ solution - rhs
    residual_norm = float(np.linalg.norm(residual))

    denominator = float(sparse_norm(matrix)) * float(np.linalg.norm(solution)) + float(
        np.linalg.norm(rhs)
    )

    relative_residual = residual_norm / denominator if denominator > 0.0 else 0.0

    return LinearSolveResult(
        solution=solution,
        residual_norm=residual_norm,
        relative_residual=relative_residual,
        condition_estimate=condition_estimate,
    )
