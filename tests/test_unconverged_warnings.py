"""Unconverged steps in multi-step transient drivers warn visibly
instead of silently propagating unconverged iterates.
"""

import warnings

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import internal_face_conductance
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


def test_unconverged_nonlinear_advance_warns():
    _, problem = _slab(
        conductivity=CallableProperty(lambda T: 15.0 + 0.5 * (T - 300.0))
    )
    with pytest.warns(UserWarning, match="did not converge"):
        result = problem.advance(
            np.linspace(0.0, 10.0, 11),
            300.0,
            nonlinear_solver="picard",
            picard_max_iterations=1,
            picard_tolerance=1e-12,
        )
    assert not result.converged.any()


def test_unconverged_nonlinear_solve_warns():
    _, problem = _slab(
        conductivity=CallableProperty(lambda T: 15.0 + 0.5 * (T - 300.0))
    )
    with pytest.warns(UserWarning, match="did not converge"):
        result = problem.solve(
            dt=1.0,
            n_steps=10,
            initial_temperature=300.0,
            nonlinear_solver="picard",
            picard_max_iterations=1,
            picard_tolerance=1e-12,
        )
    assert not result.converged.any()


def test_unconverged_iterative_advance_warns():
    _, problem = _slab()
    with pytest.warns(UserWarning, match="did not converge"):
        result = problem.advance(
            np.linspace(0.0, 10.0, 11),
            300.0,
            linear_solver="cg",
            solver_options={"maxiter": 1, "rtol": 1e-14},
        )
    assert not result.converged.any()


def test_unconverged_iterative_steps_warn():
    cv, _ = _slab()
    with pytest.warns(UserWarning, match="did not converge"):
        result = solve_transient_conduction_steps(
            cv,
            density=7800.0,
            specific_heat=500.0,
            dt=1.0,
            initial_temperature=np.full(cv.shape, 300.0),
            n_steps=5,
            internal_conductances={0: internal_face_conductance(cv, 15.0, 0)},
            linear_solver="cg",
            solver_options={"maxiter": 1, "rtol": 1e-14},
        )
    assert not result.converged.any()


def test_converged_runs_do_not_warn():
    _, problem = _slab()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        problem.advance(np.linspace(0.0, 2.0, 3), 300.0)
        problem.solve(dt=1.0, n_steps=2, initial_temperature=300.0)
