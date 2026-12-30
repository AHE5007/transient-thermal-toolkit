"""Shared linear-solver and permc_spec validation across all drivers:
direct-solver options and unknown orderings raise early.
"""


import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import (
    solve_transient_conduction_steps,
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


def test_advance_direct_rejects_solver_options():
    _, problem = _slab()
    with pytest.raises(ValueError, match="only used by iterative"):
        problem.advance(
            np.linspace(0.0, 2.0, 3),
            300.0,
            linear_solver="direct",
            solver_options={"rtol": 1e-6},
        )


def test_advance_nonlinear_direct_rejects_solver_options():
    _, problem = _slab(
        conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0))
    )
    with pytest.raises(ValueError, match="only used by iterative"):
        problem.advance(
            np.linspace(0.0, 2.0, 3),
            300.0,
            linear_solver="direct",
            solver_options={"bogus": 1},
        )


@pytest.mark.parametrize("permc_spec", ["BOGUS", 3, ["COLAMD"]])
def test_advance_rejects_bogus_permc_spec(permc_spec):
    _, problem = _slab()
    with pytest.raises(ValueError, match="permc_spec must be one of"):
        problem.advance(np.linspace(0.0, 2.0, 3), 300.0, permc_spec=permc_spec)


def test_solve_rejects_bogus_permc_spec_on_both_paths():
    _, linear = _slab()
    with pytest.raises(ValueError, match="permc_spec must be one of"):
        linear.solve(
            dt=1.0, n_steps=2, initial_temperature=300.0, permc_spec="BOGUS"
        )

    _, nonlinear = _slab(
        conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0))
    )
    with pytest.raises(ValueError, match="permc_spec must be one of"):
        nonlinear.solve(
            dt=1.0, n_steps=2, initial_temperature=300.0, permc_spec="BOGUS"
        )
    with pytest.raises(ValueError, match="permc_spec must be one of"):
        nonlinear.solve_steady(permc_spec="BOGUS")


def test_low_level_steps_reject_bogus_permc_spec():
    cv, _ = _slab()
    with pytest.raises(ValueError, match="permc_spec must be one of"):
        solve_transient_conduction_steps(
            cv,
            density=7800.0,
            specific_heat=500.0,
            dt=1.0,
            initial_temperature=np.full(cv.shape, 300.0),
            n_steps=2,
            permc_spec="BOGUS",
        )
