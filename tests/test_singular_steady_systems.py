"""Singular (pure-Neumann) steady systems raise RuntimeError
instead of returning huge nullspace components.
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


@pytest.mark.parametrize("cells", [5, 10, 20, 40])
@pytest.mark.parametrize("generation", [0.0, 1.0e5])
def test_pure_neumann_steady_is_singular_at_every_size(cells, generation):
    """Compatible and incompatible pure-Neumann steady problems raise.

    Before the fix this returned |T| ~ 1e16 at most sizes because the
    last SuperLU pivot was at rounding level rather than exactly zero.
    """
    _, problem = _slab(
        cells=cells,
        boundary_conditions=[Insulated(0, "lower"), Insulated(0, "upper")],
        volumetric_heat_generation=generation,
    )
    with pytest.raises(RuntimeError, match="singular"):
        problem.solve_steady()


def test_well_posed_steady_still_solves():
    _, problem = _slab()
    temperature = problem.solve_steady()
    assert temperature.min() >= 300.0 - 1e-9
    assert temperature.max() <= 400.0 + 1e-9
