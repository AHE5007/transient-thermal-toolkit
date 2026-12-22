"""Finite-volume discretisation of the conduction equation."""

from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import (
    TransientSolveResult,
    TransientTimeSeriesResult,
    solve_transient_conduction,
    solve_transient_conduction_steps,
)

__all__ = [
    "ControlVolume",
    "TransientSolveResult",
    "TransientTimeSeriesResult",
    "solve_transient_conduction",
    "solve_transient_conduction_steps",
]
