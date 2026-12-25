"""Reusable helpers for the linear-solver scalability benchmark.

The benchmark script in ``examples/`` measures solver behaviour; the
numerical helpers it needs (error metrics, solver configurations,
preconditioner factories) live here so they can be tested without
importing an executable script.
"""

from __future__ import annotations

import numpy as np

from tat.solvers.iterative import (
    make_amg_preconditioner,
    make_ilu_preconditioner,
    make_jacobi_preconditioner,
)


def calculate_error_metrics(numerical, reference):
    """Return MAE, RMSE and maximum absolute error against a reference."""
    numerical = np.asarray(numerical, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if numerical.shape != reference.shape:
        raise ValueError("numerical and reference must have the same shape.")

    error = numerical - reference
    squared = error**2

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(squared))),
        "max_abs_error": float(np.max(np.abs(error))),
    }


def solver_configurations():
    """Return the solver configurations compared by the benchmark.

    Each entry carries its name, the ``linear_solver`` name accepted by the
    toolkit, a label for the preconditioner, the SciPy solver options, and
    either a preconditioner factory or ``None``.
    """
    return [
        {
            "name": "direct",
            "linear_solver": "direct",
            "preconditioner": "none",
            "options": {},
            "preconditioner_factory": None,
        },
        {
            "name": "cg",
            "linear_solver": "cg",
            "preconditioner": "none",
            "options": {"rtol": 1e-8, "atol": 0.0},
            "preconditioner_factory": None,
        },
        {
            "name": "cg_jacobi",
            "linear_solver": "cg",
            "preconditioner": "jacobi",
            "options": {"rtol": 1e-8, "atol": 0.0},
            "preconditioner_factory": make_jacobi_preconditioner,
        },
        {
            "name": "gmres_ilu",
            "linear_solver": "gmres",
            "preconditioner": "ilu",
            "options": {"rtol": 1e-8, "atol": 0.0, "restart": 50},
            "preconditioner_factory": lambda matrix: make_ilu_preconditioner(
                matrix, drop_tol=1e-4, fill_factor=10.0
            ),
        },
        {
            "name": "cg_amg",
            "linear_solver": "cg",
            "preconditioner": "amg",
            "options": {"rtol": 1e-8, "atol": 0.0},
            "preconditioner_factory": make_amg_preconditioner,
        },
    ]


__all__ = [
    "calculate_error_metrics",
    "solver_configurations",
]
