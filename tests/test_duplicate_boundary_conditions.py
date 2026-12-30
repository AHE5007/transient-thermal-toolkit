"""Duplicate boundary conditions are rejected in any order,
Insulated conditions included.
"""


import numpy as np
import pytest

from tat.boundary_conditions import Insulated, PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.properties import CallableProperty


def _slab(cells=20, conductivity=15.0, boundary_conditions=None, **kwargs):
    mesh = CartesianMesh(bounds=((0.0, 0.1),), cells=(cells,))
    cv = ControlVolume(mesh)
    if boundary_conditions is None:
        boundary_conditions = [
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ]
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=boundary_conditions,
        **kwargs,
    )
    return cv, problem


def _k_of_t_slab(cells=40):
    return _slab(
        cells=cells,
        conductivity=CallableProperty(
            lambda T: 15.0 + 0.05 * (T - 300.0),
            derivative=lambda T: np.full_like(np.asarray(T, dtype=float), 0.05),
        ),
    )


@pytest.mark.parametrize(
    "conditions",
    [
        [Insulated(0, "lower"), PrescribedTemperature(0, "lower", 400.0)],
        [PrescribedTemperature(0, "lower", 400.0), Insulated(0, "lower")],
        [Insulated(0, "lower"), Insulated(0, "lower")],
    ],
)
def test_duplicate_boundary_condition_rejected_in_any_order(conditions):
    _, problem = _slab(boundary_conditions=conditions)
    with pytest.raises(ValueError, match="already set"):
        problem.solve_steady()
