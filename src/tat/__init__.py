"""Transient Thermal Analysis Toolkit.

A small finite-volume solver for transient heat conduction on structured
orthogonal meshes (Cartesian, cylindrical and spherical).
"""

from tat import gci
from tat.boundary_conditions import (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
)
from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import (
    TransientSolveResult,
    TransientTimeSeriesResult,
    solve_transient_conduction,
    solve_transient_conduction_steps,
)
from tat.mesh.structured import (
    AxisymmetricMesh,
    CartesianMesh,
    CylindricalMesh,
    SphericalMesh,
)
from tat.models import AdaptiveTimeSeriesResult, ConductionProblem, PicardResult

__version__ = "0.3.4"

__all__ = [
    "AxisymmetricMesh",
    "CartesianMesh",
    "ConductionProblem",
    "Convection",
    "HeatFlux",
    "Insulated",
    "PrescribedTemperature",
    "Radiation",
    "AdaptiveTimeSeriesResult",
    "PicardResult",
    "ControlVolume",
    "CylindricalMesh",
    "SphericalMesh",
    "TransientSolveResult",
    "TransientTimeSeriesResult",
    "solve_transient_conduction",
    "solve_transient_conduction_steps",
    "gci",
    "__version__",
]
