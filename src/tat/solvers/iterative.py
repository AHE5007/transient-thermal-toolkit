"""Iterative sparse linear-system solvers backed by :mod:`scipy.sparse.linalg`.

The module deliberately delegates Krylov iterations to SciPy. It adds a
consistent result object, input validation, iteration accounting, residual
reporting, and lightweight preconditioner factories for the thermal toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import (
    LinearOperator,
    bicgstab,
    cg,
    gmres,
    minres,
    spilu,
)


@dataclass
class IterativeSolveResult:
    """Result and convergence diagnostics from an iterative linear solve."""

    solution: np.ndarray
    method: str
    converged: bool
    info: int
    iterations: int
    residual_norm: float
    relative_residual: float
    residual_history: np.ndarray


def _validate_system(matrix, rhs):
    if not (issparse(matrix) or isinstance(matrix, LinearOperator)):
        raise TypeError("matrix must be a SciPy sparse matrix or LinearOperator.")

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if matrix.shape[0] == 0:
        raise ValueError("matrix must not be empty.")

    rhs = np.asarray(rhs, dtype=float)
    if rhs.ndim != 1 or rhs.size != matrix.shape[0]:
        raise ValueError("rhs must be a 1D vector matching the matrix size.")
    if not np.all(np.isfinite(rhs)):
        raise ValueError("rhs must contain only finite values.")

    if issparse(matrix) and not np.all(np.isfinite(matrix.data)):
        raise ValueError("matrix must contain only finite values.")
    return rhs


def make_jacobi_preconditioner(matrix):
    """Return the inverse-diagonal (Jacobi) preconditioner as a LinearOperator."""
    if not issparse(matrix):
        raise TypeError("Jacobi preconditioning requires a SciPy sparse matrix.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")

    diagonal = np.asarray(matrix.diagonal(), dtype=float)
    if not np.all(np.isfinite(diagonal)) or np.any(diagonal == 0.0):
        raise ValueError("matrix diagonal must be finite and nonzero.")

    inverse_diagonal = 1.0 / diagonal
    return LinearOperator(
        matrix.shape,
        matvec=lambda x: inverse_diagonal * x,
        rmatvec=lambda x: inverse_diagonal * x,
        dtype=np.result_type(matrix.dtype, float),
    )


def make_ilu_preconditioner(matrix, *, drop_tol=1e-4, fill_factor=10.0):
    """Build an ILU preconditioner using SciPy's ``spilu`` factorization.

    ILU is generally useful with GMRES/BiCGSTAB. It is not guaranteed to be
    symmetric positive definite, so it should not be used with CG or MINRES
    unless its mathematical requirements are independently satisfied.
    """
    if not issparse(matrix):
        raise TypeError("ILU preconditioning requires a SciPy sparse matrix.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if not np.isfinite(drop_tol) or drop_tol < 0.0:
        raise ValueError("drop_tol must be finite and non-negative.")
    if not np.isfinite(fill_factor) or fill_factor <= 0.0:
        raise ValueError("fill_factor must be finite and positive.")

    factor = spilu(matrix.tocsc(), drop_tol=float(drop_tol),
                   fill_factor=float(fill_factor))
    return LinearOperator(
        matrix.shape, matvec=factor.solve, rmatvec=factor.solve,
        dtype=np.result_type(matrix.dtype, float),
    )


def make_amg_preconditioner(
    matrix, *, strength=None, max_levels=None, max_coarse=None, cycle="V"
):
    """Build an algebraic-multigrid preconditioner using PyAMG.

    Smoothed-aggregation AMG (``pyamg.smoothed_aggregation_solver``) used
    as one ``cycle`` (default V-cycle) preconditioner.  Requires the
    optional PyAMG dependency: ``pip install tat[amg]``.  AMG is designed
    for the elliptic M-matrices of conduction systems, where it gives
    mesh-independent Krylov iteration counts; the hierarchy setup cost is
    paid once per matrix.

    With CG the system should be symmetric positive definite (constant
    properties); for non-symmetric systems (e.g. a temperature-dependent
    Jacobian) prefer GMRES or BiCGSTAB.

    ``strength``, ``max_levels`` and ``max_coarse`` are passed through to
    ``pyamg.smoothed_aggregation_solver`` when given.
    """
    if not issparse(matrix):
        raise TypeError("AMG preconditioning requires a SciPy sparse matrix.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if matrix.shape[0] == 0:
        raise ValueError("matrix must not be empty.")
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("matrix must contain only finite values.")
    if cycle not in ("V", "W", "F"):
        raise ValueError("cycle must be 'V', 'W' or 'F'.")

    try:
        import pyamg
    except ImportError as exc:
        raise ImportError(
            "AMG preconditioning requires PyAMG; install it with "
            "'pip install pyamg' or 'pip install tat[amg]'."
        ) from exc

    kwargs = {}
    if strength is not None:
        kwargs["strength"] = strength
    if max_levels is not None:
        kwargs["max_levels"] = max_levels
    if max_coarse is not None:
        kwargs["max_coarse"] = max_coarse

    hierarchy = pyamg.smoothed_aggregation_solver(matrix.tocsr(), **kwargs)
    return hierarchy.aspreconditioner(cycle=cycle)


def make_preconditioner(name, matrix):
    """Build a named preconditioner: ``"jacobi"``, ``"ilu"`` or ``"amg"``."""
    factories = {
        "jacobi": make_jacobi_preconditioner,
        "ilu": make_ilu_preconditioner,
        "amg": make_amg_preconditioner,
    }
    key = str(name).lower()
    if key not in factories:
        raise ValueError(
            f"preconditioner must be one of {sorted(factories)}; got {name!r}."
        )
    return factories[key](matrix)


def resolve_preconditioner(solver_options, matrix):
    """Split driver ``solver_options`` into ``(options, preconditioner)``.

    Accepts either an explicit ``"M"`` preconditioner (passed through
    unchanged, for backward compatibility) or a ``"preconditioner"`` name
    understood by :func:`make_preconditioner`; supplying both is an error.
    The returned options contain neither key, and the caller's dict is not
    modified.
    """
    options = dict(solver_options or {})
    name = options.pop("preconditioner", None)
    explicit = options.pop("M", None)
    if name is not None and explicit is not None:
        raise ValueError(
            "Pass only one of the 'M' and 'preconditioner' solver options."
        )
    if name is not None:
        return options, make_preconditioner(name, matrix)
    return options, explicit


def solve_iterative(
    matrix,
    rhs,
    *,
    method="cg",
    x0=None,
    rtol=1e-8,
    atol=0.0,
    maxiter=None,
    M=None,
    restart=None,
    track_residual_history=False,
):
    """Solve ``matrix @ x = rhs`` using a SciPy Krylov solver.

    Parameters
    ----------
    matrix : scipy.sparse matrix or scipy.sparse.linalg.LinearOperator
        The system matrix/operator.
    rhs : array_like
        Right-hand-side vector.
    method : {"cg", "gmres", "bicgstab", "minres"}
        SciPy iterative method. CG requires a Hermitian positive-definite
        matrix; MINRES requires a Hermitian matrix.
    x0 : array_like, optional
        Initial guess.
    rtol, atol : float
        SciPy convergence tolerances. MINRES in SciPy accepts only ``rtol``,
        so ``atol`` is ignored when method is "minres".
    maxiter : int, optional
        Maximum iteration count (SciPy's method-specific definition). A
        GMRES restart counts as one outer cycle, so the recorded iteration
        count for GMRES is the number of inner Arnoldi steps.
    M : LinearOperator, optional
        Preconditioner approximating the inverse of the matrix.
    restart : int, optional
        GMRES restart parameter; ignored by the other methods.
    track_residual_history : bool, optional
        Record the true residual norm ``||rhs - A x_k||`` at every iteration
        of CG, BiCGSTAB and MINRES.  Each recorded value costs one extra
        sparse matrix-vector product per iteration, which roughly doubles
        the cost of the solve, so the history is off by default and the
        ``residual_history`` field is empty.  The final residual norm,
        the iteration count and the convergence flag are always exact
        regardless of this switch.  GMRES is unaffected: its callback
        receives SciPy's own preconditioned residual estimates, which are
        recorded either way at no extra cost.

    Returns
    -------
    IterativeSolveResult
        Includes SciPy's ``info`` code and the true final residual norm.
        For GMRES, residual_history contains SciPy's preconditioned residual
        estimates (one entry per inner iteration).  For the other methods it
        contains true residual norms evaluated at callback iterates when
        ``track_residual_history=True``, and is empty otherwise.
    """
    rhs = _validate_system(matrix, rhs)
    method = str(method).lower()
    methods = {"cg", "gmres", "bicgstab", "minres"}
    if method not in methods:
        raise ValueError(f"method must be one of {sorted(methods)}.")

    if not np.isfinite(rtol) or rtol < 0.0:
        raise ValueError("rtol must be finite and non-negative.")
    if not np.isfinite(atol) or atol < 0.0:
        raise ValueError("atol must be finite and non-negative.")
    if maxiter is not None and (
        isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer))
        or maxiter <= 0
    ):
        raise ValueError("maxiter must be a positive integer or None.")
    if x0 is not None:
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != rhs.shape or not np.all(np.isfinite(x0)):
            raise ValueError("x0 must be finite and have the same shape as rhs.")

    if not isinstance(track_residual_history, (bool, np.bool_)):
        raise TypeError("track_residual_history must be a boolean.")
    track_residual_history = bool(track_residual_history)

    history = []
    iteration_count = 0

    if method == "gmres":
        if restart is not None and (
            isinstance(restart, bool) or not isinstance(restart, (int, np.integer))
            or restart <= 0
        ):
            raise ValueError("restart must be a positive integer or None.")

        # SciPy hands its preconditioned residual estimate to the callback,
        # so recording the GMRES history costs nothing extra.
        def callback(value):
            nonlocal iteration_count
            iteration_count += 1
            history.append(float(value))

        solution, info = gmres(
            matrix, rhs, x0=x0, rtol=rtol, atol=atol, maxiter=maxiter,
            M=M, restart=restart, callback=callback, callback_type="pr_norm",
        )
    else:
        if track_residual_history:
            def callback(iterate):
                nonlocal iteration_count
                iteration_count += 1
                residual = rhs - matrix @ iterate
                history.append(float(np.linalg.norm(residual)))
        else:
            def callback(iterate):
                # Counting only: no extra matrix-vector product per
                # iteration, so a solve costs what SciPy's own solver costs.
                nonlocal iteration_count
                iteration_count += 1

        solver = {"cg": cg, "bicgstab": bicgstab, "minres": minres}[method]
        kwargs = dict(x0=x0, maxiter=maxiter, M=M, callback=callback, rtol=rtol)
        if method != "minres":
            # SciPy's MINRES has no absolute tolerance argument.
            kwargs["atol"] = atol
        solution, info = solver(matrix, rhs, **kwargs)

    solution = np.asarray(solution, dtype=float)
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("The iterative solver produced a non-finite solution.")

    residual = rhs - matrix @ solution
    residual_norm = float(np.linalg.norm(residual))
    rhs_norm = float(np.linalg.norm(rhs))
    relative_residual = residual_norm / rhs_norm if rhs_norm > 0.0 else residual_norm

    # When a run stops early, SciPy reports the iteration count in ``info``.
    # For a converged run the callback count is all we have: CG, BiCGSTAB
    # and MINRES call it once per iteration, GMRES once per inner step.
    iterations = iteration_count if iteration_count else max(int(info), 0)

    return IterativeSolveResult(
        solution=solution,
        method=method,
        converged=(info == 0),
        info=int(info),
        iterations=iterations,
        residual_norm=residual_norm,
        relative_residual=relative_residual,
        residual_history=np.asarray(history, dtype=float),
    )


__all__ = [
    "IterativeSolveResult",
    "make_amg_preconditioner",
    "make_ilu_preconditioner",
    "make_jacobi_preconditioner",
    "make_preconditioner",
    "resolve_preconditioner",
    "solve_iterative",
]
