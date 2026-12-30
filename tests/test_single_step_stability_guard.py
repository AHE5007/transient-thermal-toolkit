"""The single-step transient API applies the explicit-stability guard
for theta < 0.5, matching the multi-step driver.
"""


import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import internal_face_conductance
from tat.fvm.solver import (
    solve_transient_conduction,
)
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


def test_single_step_explicit_guard():
    cv, _ = _slab()
    old = np.linspace(300.0, 400.0, cv.shape[0]).reshape(cv.shape)
    with pytest.raises(ValueError, match="explicit stability"):
        solve_transient_conduction(
            cv,
            density=7800.0,
            specific_heat=500.0,
            dt=1e6,
            old_temperature=old,
            internal_conductances={0: internal_face_conductance(cv, 15.0, 0)},
            theta=0.0,
        )
