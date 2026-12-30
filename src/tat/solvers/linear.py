from dataclasses import dataclass

import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import (
    LinearOperator,
    onenormest,
    splu,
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


def validate_permc_spec(permc_spec):
    """Validate a SuperLU column-ordering choice, returning it unchanged.

    ``None`` (the caller's mesh-dependent default) and the names in
    :data:`PERMC_SPECS` are accepted; anything else raises ``ValueError``
    with the toolkit's message, instead of surfacing as a raw SciPy
    error from ``splu`` or being silently ignored on driver paths that
    factorise directly rather than going through
    :func:`solve_sparse_direct`.
    """
    if permc_spec is not None and (
        not isinstance(permc_spec, str) or permc_spec not in PERMC_SPECS
    ):
        raise ValueError(f"permc_spec must be one of {PERMC_SPECS} or None.")
    return permc_spec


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


def _raise_if_singular_factor(factor) -> None:
    """Raise ``RuntimeError`` when a SuperLU factorisation is singular.

    SuperLU only aborts when a pivot is *exactly* zero.  A structurally
    singular system (the canonical example is a pure-Neumann steady
    conduction operator, whose nullspace is the constant field) usually
    survives factorisation with a last pivot at rounding level
    (``min|U_ii| / max|U_ii| ~ 1e-16``) and then "solves" to a huge
    nullspace component with a deceptively tiny relative residual.
    Well-posed conduction systems sit orders of magnitude above that
    ratio (≥ ~1e-9 even at a 1e8 conductivity contrast), so a pivot at
    ``n * eps`` relative size is treated as exactly singular.
    """
    diagonal = np.abs(factor.U.diagonal())
    if diagonal.size == 0:
        return
    threshold = diagonal.size * np.finfo(float).eps * float(diagonal.max())
    if float(diagonal.min()) <= threshold:
        raise RuntimeError("The linear system is singular.")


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

    Raises ``RuntimeError`` for a singular system, including the
    structurally singular case (e.g. a pure-Neumann steady operator)
    where SuperLU would otherwise return a huge nullspace component
    through a rounding-level pivot; see ``_raise_if_singular_factor``.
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

    validate_permc_spec(permc_spec)

    if not np.all(np.isfinite(rhs)):
        raise ValueError("rhs must contain only finite values.")

    condition_estimate = None

    # One factorisation path for both branches (``permc_spec=None`` is
    # SciPy's default ordering, exactly what ``spsolve`` used), so the
    # singularity check below applies however the caller configured
    # the solve.  ``splu`` itself only aborts on an exactly-zero pivot;
    # ``_raise_if_singular_factor`` catches the rounding-level pivots
    # of structurally singular systems.
    try:
        factor = splu(matrix, permc_spec=permc_spec)
        _raise_if_singular_factor(factor)
        solution = factor.solve(rhs)
    except RuntimeError as exc:
        if "singular" in str(exc):
            raise
        raise RuntimeError(
            "The linear system is singular or factorization failed."
        ) from exc

    if estimate_condition:
        inverse_operator = LinearOperator(
            matrix.shape,
            matvec=factor.solve,
            rmatvec=lambda vector: factor.solve(vector, trans="T"),
            dtype=matrix.dtype,
        )

        condition_estimate = float(
            sparse_norm(matrix, ord=1) * onenormest(inverse_operator)
        )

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
