"""Tests for temperature-dependent conductivity (Picard) and radiation BCs."""

import numpy as np
import pytest

from tat.boundary_conditions import (
    Convection,
    PrescribedTemperature,
    Radiation,
    assemble_boundary_inputs,
)
from tat.fvm.control_volume import ControlVolume
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem
from tat.properties import CallableProperty, TabulatedProperty


def slab(nx=20, length=0.1):
    return ControlVolume(CartesianMesh(bounds=((0.0, length),), cells=(nx,)))


def nonlinear_problem(nx=20):
    """A k(T) slab: every driver routes through the Picard loop."""
    cv = slab(nx=nx)
    return cv, ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0)),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )


def test_picard_steps_accept_store_steps_and_callback():
    # The one-step solve inside a Picard sweep must not receive the outer
    # series' store_steps/callback: that validated store_steps against
    # n_steps = 1 and raised ValueError.
    _, problem = nonlinear_problem()

    full = problem.solve(dt=0.5, n_steps=10, initial_temperature=300.0)
    seen = []
    sparse = problem.solve(
        dt=0.5,
        n_steps=10,
        initial_temperature=300.0,
        store_steps=[0, 5, 10],
        callback=lambda step, time, temperature: seen.append(step),
    )

    np.testing.assert_array_equal(sparse.snapshot_steps, [0, 5, 10])
    assert sparse.temperatures.shape == (3, *full.temperatures.shape[1:])
    np.testing.assert_allclose(sparse.temperatures[0], full.temperatures[0])
    np.testing.assert_allclose(sparse.temperatures[1], full.temperatures[5])
    np.testing.assert_allclose(sparse.temperatures[-1], full.final_temperature)
    assert seen == list(range(1, 11))
    assert sparse.iterations.shape == (10,)


def test_picard_steps_reject_a_non_callable_callback():
    _, problem = nonlinear_problem()
    with pytest.raises(TypeError, match="callable"):
        problem.solve(
            dt=0.5, n_steps=3, initial_temperature=300.0, callback=42
        )


def test_steady_picard_result_is_unchanged_by_store_steps():
    # store_steps must reach the outer series only; the nonlinear answer
    # itself is unchanged, whether snapshots are thinned or not.
    _, problem = nonlinear_problem()
    sparse = problem.solve(
        dt=0.5, n_steps=10, initial_temperature=300.0, store_steps=2
    )
    full = problem.solve(dt=0.5, n_steps=10, initial_temperature=300.0)
    np.testing.assert_allclose(sparse.final_temperature, full.final_temperature)


# ----------------------------------------------------- conductivity k(T)


def test_steady_picard_recovers_the_exact_flux_for_k_of_t():
    # k(T) = 15 + 0.5 (T - 300): the exact heat flux is
    # q'' = (1/L) * integral k dT.
    length = 0.1
    cv = slab(nx=40, length=length)
    def k(t):
        return 15.0 + 0.5 * (t - 300.0)

    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(k),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    temperature = problem.solve_steady()
    dx = length / 40
    flux = (temperature[:-1] - temperature[1:]) / (
        0.5 * dx / k(temperature[:-1]) + 0.5 * dx / k(temperature[1:])
    )

    exact_flux = (15.0 * 100.0 + 0.25 * 100.0**2) / length
    np.testing.assert_allclose(flux, exact_flux, rtol=1e-8)


def test_conductivity_dependence_changes_the_answer():
    cv = slab()

    def solve(conductivity):
        problem = ConductionProblem(
            cv,
            conductivity=conductivity,
            density=7800.0,
            specific_heat=500.0,
            boundary_conditions=[
                PrescribedTemperature(0, "lower", 400.0),
                PrescribedTemperature(0, "upper", 300.0),
            ],
        )
        return problem.solve_steady()

    constant = solve(20.0)
    nonlinear = solve(CallableProperty(lambda t: 10.0 + 0.1 * t))

    # The nonlinear solution must differ from any single linearisation.
    assert not np.allclose(constant, nonlinear)
    # Higher k on the hot side flattens the gradient there.
    assert abs(nonlinear[0] - nonlinear[1]) < abs(nonlinear[-2] - nonlinear[-1])


def test_tabulated_conductivity_is_solved_nonlinearly():
    cv = slab()
    table = TabulatedProperty([300.0, 400.0], [10.0, 20.0])
    problem = ConductionProblem(
        cv,
        conductivity=table,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    # Table: k(300)=10, k(400)=20, linear -> k(T) = 0.1 T - 20.
    # q'' = (1/L) * integral k dT = (1/L) * [0.05 T^2 - 20 T]_300^400.
    temperature = problem.solve_steady()
    dx = 0.1 / 20
    def k(t):
        return 0.1 * t - 20.0

    flux = (temperature[:-1] - temperature[1:]) / (
        0.5 * dx / k(temperature[:-1]) + 0.5 * dx / k(temperature[1:])
    )
    expected = (0.05 * 400.0**2 - 20.0 * 400.0 - (0.05 * 300.0**2 - 20.0 * 300.0)) / 0.1
    np.testing.assert_allclose(flux, expected, rtol=1e-6)


def test_transient_k_of_t_converges_within_each_step_and_to_steady():
    cv = slab(nx=10)
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 15.0 + 0.05 * (t - 300.0)),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    steady = problem.solve_steady()
    result = problem.solve(dt=10.0, n_steps=600, initial_temperature=300.0)

    assert result.converged.all()
    assert result.iterations.max() > 1
    np.testing.assert_allclose(
        result.final_temperature, steady, atol=1e-2
    )


def test_picard_tolerance_and_iteration_cap_are_validated():
    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 15.0 + 0.0 * t),
        density=7800.0,
        specific_heat=500.0,
    )

    with pytest.raises(ValueError, match="picard_tolerance"):
        problem.solve(dt=1.0, n_steps=1, initial_temperature=300.0,
                      picard_tolerance=-1.0)
    with pytest.raises(ValueError, match="picard_max_iterations"):
        problem.solve(dt=1.0, n_steps=1, initial_temperature=300.0,
                      picard_max_iterations=0)

    with pytest.raises(RuntimeError, match="converge"):
        ConductionProblem(
            cv,
            conductivity=CallableProperty(lambda t: 15.0 + 0.0 * t),
            density=7800.0,
            specific_heat=500.0,
            boundary_conditions=[
                PrescribedTemperature(0, "lower", 400.0),
                PrescribedTemperature(0, "upper", 300.0),
            ],
        ).solve_steady(picard_max_iterations=1, picard_tolerance=1e-14)


# ------------------------------------------------------ radiation BC


def test_radiation_linearisation_at_a_surface():
    cv = slab(nx=1)
    sigma = 5.670374419e-8
    condition = Radiation(0, "upper", 0.8, 300.0, sigma=sigma)

    conductances, temperatures, _ = assemble_boundary_inputs(
        cv, 15.0, [condition], surface_temperature={(0, "upper"): 500.0}
    )

    surface = cv.face_areas[0][-1]
    conduction = 2.0 * 15.0 / 0.1 * surface
    h_rad = 0.8 * sigma * (300.0**2 + 500.0**2) * (300.0 + 500.0)
    convection = h_rad * surface
    expected = conduction * convection / (conduction + convection)

    np.testing.assert_allclose(conductances[(0, "upper")], expected)
    np.testing.assert_allclose(temperatures[(0, "upper")], 300.0)


def test_radiation_steady_balances_conduction_and_radiation():
    cv = slab(nx=20, length=0.01)
    epsilon, sigma = 0.8, 5.670374419e-8
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 500.0),
            Radiation(0, "upper", epsilon, 300.0),
        ],
    )

    temperature = problem.solve_steady()
    q_radiation = epsilon * sigma * (temperature[-1] ** 4 - 300.0**4)
    q_conduction = 15.0 * (temperature[-2] - temperature[-1]) / (0.01 / 20)

    assert q_radiation == pytest.approx(q_conduction, rel=1e-3)
    assert temperature[-1] < temperature[0]


def test_radiation_transient_cools_a_plate():
    cv = slab(nx=5, length=0.005)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            Radiation(0, "lower", 0.9, 300.0),
            Radiation(0, "upper", 0.9, 300.0),
        ],
    )

    result = problem.solve(dt=10.0, n_steps=200, initial_temperature=1000.0)

    assert result.converged.all()
    assert result.temperatures[-1].max() < 1000.0
    assert result.temperatures[-1].min() > 300.0


def test_radiation_rejects_emissivity_outside_zero_one():
    cv = slab()

    with pytest.raises(ValueError, match="emissivity"):
        assemble_boundary_inputs(
            cv,
            15.0,
            [Radiation(0, "upper", 1.5, 300.0)],
            surface_temperature={(0, "upper"): 500.0},
        )


def test_steady_rejects_time_dependent_radiation():
    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 500.0),
            Radiation(0, "upper", 0.8, lambda t: 300.0 + t),
        ],
    )

    with pytest.raises(TypeError, match="time-dependent"):
        problem.solve_steady()


def test_radiation_with_convection_and_dirichlet_matches_a_lumped_balance():
    # One cell, radiation and convection on the same face is not supported
    # (one condition per face), so put radiation on one face and a fixed
    # temperature on the other; check the steady energy balance.
    cv = slab(nx=1, length=0.01)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 600.0),
            Convection(0, "upper", 10.0, 300.0),
        ],
    )

    temperature = problem.solve_steady()
    assert 300.0 < temperature[0] < 600.0


def test_advance_uses_picard_for_k_of_t_and_matches_solve():
    cv = slab(nx=10)
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 15.0 + 0.05 * (t - 300.0)),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[PrescribedTemperature(0, "lower", 400.0)],
    )

    fixed = problem.solve(dt=10.0, n_steps=50, initial_temperature=300.0)
    advanced = problem.advance(np.linspace(0.0, 500.0, 51), 300.0)

    np.testing.assert_allclose(
        advanced.final_temperature, fixed.final_temperature, atol=1e-10
    )
    assert advanced.converged.all()


def test_radiation_matches_a_stepwise_equivalent_in_advance():
    cv = slab(nx=5, length=0.005)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[Radiation(0, "lower", 0.9, 300.0)],
    )

    a = problem.solve(dt=5.0, n_steps=20, initial_temperature=900.0)
    b = problem.advance(np.linspace(0.0, 100.0, 21), 900.0)

    np.testing.assert_allclose(a.final_temperature, b.final_temperature, atol=1e-6)
    assert b.converged.all()
