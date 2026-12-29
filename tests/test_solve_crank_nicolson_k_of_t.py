"""Crank-Nicolson in solve() with temperature-dependent conductivity:
the explicit theta term uses K(T_old), giving second-order accuracy.
"""


import numpy as np

from tat.boundary_conditions import PrescribedTemperature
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


def test_solve_crank_nicolson_k_of_t_is_second_order():
    """``solve(theta=0.5)`` with k(T) must match ``advance``'s order.

    Before the fix the explicit half used K at the new-level guess and
    the observed order was 1.00; ``advance`` (which carries K_old over)
    has always been second order.
    """
    _, problem = _k_of_t_slab()
    reference = problem.advance(
        np.linspace(0.0, 10.0, 2001), 300.0, theta=0.5
    ).final_temperature

    errors = []
    for steps in (20, 40, 80):
        temperature = problem.solve(
            dt=10.0 / steps, n_steps=steps, initial_temperature=300.0, theta=0.5
        ).final_temperature
        errors.append(float(np.max(np.abs(temperature - reference))))

    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.mean(orders) > 1.85, (errors, orders)


def test_solve_and_advance_solve_the_same_theta_equation():
    """With identical data the two drivers must agree step for step."""
    _, problem = _k_of_t_slab(cells=20)
    common = dict(
        theta=0.5,
        nonlinear_solver="picard",
        picard_tolerance=1e-11,
        picard_max_iterations=500,
    )
    via_solve = problem.solve(dt=0.5, n_steps=20, initial_temperature=300.0, **common)
    via_advance = problem.advance(np.linspace(0.0, 10.0, 21), 300.0, **common)
    assert np.max(np.abs(via_solve.temperatures - via_advance.temperatures)) < 1e-8
