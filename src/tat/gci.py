"""Grid-convergence analysis: Richardson extrapolation and the Grid
Convergence Index (GCI).

The procedure follows Roache (1998) and the ASME V&V 20 / Celik et al.
(2008) three-grid scheme.  It takes a fine, medium and coarse solution of
the same scalar quantity with refinement factors ``r21 = h_medium /
h_fine`` and ``r32 = h_coarse / h_medium`` and returns the observed order
of accuracy ``p``, the Richardson-extrapolated value and the GCI of the
fine grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_finite(name, value):
    value = np.asarray(value, dtype=float)
    if value.ndim != 0 or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar.")
    return float(value)


def _validate_refinement_factor(name, value):
    value = _as_finite(name, value)
    if value <= 1.0:
        raise ValueError(f"{name} must exceed 1.")
    return value


def observed_order(fine, medium, coarse, r21=2.0, r32=None):
    """Observed order of accuracy ``p`` from a grid refinement study.

    Parameters
    ----------
    fine, medium, coarse : float
        The same scalar quantity on three grids.
    r21, r32 : float
        Refinement factors ``h_medium / h_fine`` and ``h_coarse /
        h_medium``; ``r32`` defaults to ``r21`` (grid halving).
    """
    fine = _as_finite("fine", fine)
    medium = _as_finite("medium", medium)
    coarse = _as_finite("coarse", coarse)
    r21 = _validate_refinement_factor("r21", r21)
    r32 = r21 if r32 is None else _validate_refinement_factor("r32", r32)

    e21 = medium - fine
    e32 = coarse - medium

    if e21 == 0.0 or e32 == 0.0:
        raise ValueError(
            "The solutions must differ between grids; the observed order "
            "is undefined."
        )
    if e21 * e32 <= 0.0:
        raise ValueError(
            "The solutions are not monotonic under refinement; the observed "
            "order is undefined."
        )

    if np.isclose(r21, r32):
        return float(abs(np.log(e32 / e21)) / np.log(r21))

    # Non-uniform refinement: Celik (2008) fixed-point iteration.
    p = abs(np.log(abs(e32 / e21))) / np.log(r21)

    for _ in range(100):
        q = np.log((r21**p - 1.0) / (r32**p - 1.0))
        updated = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
        if abs(updated - p) < 1e-12:
            p = updated
            break
        p = updated

    return float(p)


def richardson_extrapolation(fine, coarse, order, r=2.0):
    """Richardson-extrapolated fine-grid limit.

    ``value = fine + (fine - coarse) / (r**order - 1)``.
    """
    fine = _as_finite("fine", fine)
    coarse = _as_finite("coarse", coarse)
    order = _as_finite("order", order)
    r = _validate_refinement_factor("r", r)

    if order <= 0.0:
        raise ValueError("order must be positive.")

    return float(fine + (fine - coarse) / (r**order - 1.0))


@dataclass
class GridConvergenceResult:
    """Outcome of a three-grid convergence study."""

    observed_order: float
    extrapolated: float
    gci_fine: float
    gci_medium: float
    asymptotic_ratio: float
    refinement_fine: float
    refinement_coarse: float


def grid_convergence_index(
    fine,
    medium,
    coarse,
    *,
    r21=2.0,
    r32=None,
    safety_factor=1.25,
):
    """Grid Convergence Index for a three-grid refinement study.

    ``safety_factor`` is 1.25 when three or more grids are used (Roache) and
    3.0 for a two-grid estimate.  The GCI values are relative (fractions of
    the corresponding grid value); the extrapolated value is in the units
    of the input.
    """
    fine = _as_finite("fine", fine)
    medium = _as_finite("medium", medium)
    coarse = _as_finite("coarse", coarse)
    r21 = _validate_refinement_factor("r21", r21)
    r32 = r21 if r32 is None else _validate_refinement_factor("r32", r32)
    safety_factor = _as_finite("safety_factor", safety_factor)

    if safety_factor <= 0.0:
        raise ValueError("safety_factor must be positive.")

    order = observed_order(fine, medium, coarse, r21=r21, r32=r32)
    extrapolated = richardson_extrapolation(fine, medium, order, r=r21)

    if fine == 0.0 or medium == 0.0:
        raise ValueError(
            "The fine and medium values must be non-zero; a relative GCI is "
            "undefined."
        )

    gci_fine = safety_factor * abs(medium - fine) / abs(fine) / (r21**order - 1.0)
    gci_medium = (
        safety_factor * abs(coarse - medium) / abs(medium) / (r32**order - 1.0)
    )
    asymptotic_ratio = gci_medium / (r21**order * gci_fine)

    return GridConvergenceResult(
        observed_order=float(order),
        extrapolated=float(extrapolated),
        gci_fine=float(gci_fine),
        gci_medium=float(gci_medium),
        asymptotic_ratio=float(asymptotic_ratio),
        refinement_fine=float(r21),
        refinement_coarse=float(r32),
    )


__all__ = [
    "GridConvergenceResult",
    "grid_convergence_index",
    "observed_order",
    "richardson_extrapolation",
]
