"""Tests for adaptive time stepping (backward-Euler/Crank-Nicolson pair)."""

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem


def lumped_problem():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(1,)))
    # Conductance 2 k A / dx = 4 W/K; C = rho cp V = 6 J/K.
    return ConductionProblem(
        cv,
        conductivity=2.0,
        density=2.0,
        specific_heat=3.0,
        boundary_conditions=[PrescribedTemperature(0, "lower", 300.0)],
    )


def lumped_exact(t):
    return 300.0 + 100.0 * np.exp(-(4.0 / 6.0) * t)


def test_adaptive_reaches_the_end_time_and_the_exact_solution():
    result = lumped_problem().advance_adaptive(3.0, 400.0, rtol=1e-3)

    assert result.times[0] == 0.0
    assert result.times[-1] == pytest.approx(3.0)
    assert result.temperatures.shape == (result.n_steps + 1, 1)
    assert np.isclose(result.final_temperature[0], lumped_exact(3.0), atol=0.05)
    assert np.all(np.diff(result.times) > 0.0)
    assert result.step_sizes.shape == (result.n_steps,)
    assert result.error_estimates.shape == (result.n_steps,)
    assert np.all(result.error_estimates <= 1.0)


def test_adaptive_refines_with_tolerance_and_is_more_efficient_than_fixed():
    coarse = lumped_problem().advance_adaptive(3.0, 400.0, rtol=1e-2)
    fine = lumped_problem().advance_adaptive(3.0, 400.0, rtol=1e-5)

    assert fine.n_steps > coarse.n_steps
    assert abs(fine.final_temperature[0] - lumped_exact(3.0)) < abs(
        coarse.final_temperature[0] - lumped_exact(3.0)
    )


def test_adaptive_grows_the_step_where_the_solution_is_smooth():
    # A ramp that turns on: early steps need to be small, late steps may grow.
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(20,)))
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 300.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
        volumetric_heat_generation=lambda cv, t: 5e6 * np.sin(np.pi * t / 2.0),
    )

    result = problem.advance_adaptive(10.0, 300.0, rtol=1e-4, dt0=0.01)

    assert result.times[-1] == pytest.approx(10.0)
    assert result.final_temperature.max() > 300.1
    assert result.step_sizes[-1] > result.step_sizes[0]


def test_adaptive_rejects_and_retries_a_too_large_initial_step():
    result = lumped_problem().advance_adaptive(
        3.0, 400.0, dt0=3.0, rtol=1e-6, atol=1e-8
    )

    assert result.rejected_steps > 0
    assert result.times[-1] == pytest.approx(3.0)
    assert np.isclose(result.final_temperature[0], lumped_exact(3.0), atol=1e-3)


def test_adaptive_with_time_dependent_boundary_data():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(1,)))
    problem = ConductionProblem(
        cv,
        conductivity=2.0,
        density=2.0,
        specific_heat=3.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", lambda t: 300.0 + 10.0 * t)
        ],
    )

    result = problem.advance_adaptive(
        5.0, 300.0, rtol=1e-4, atol=1e-8, dt0=0.05
    )

    assert result.times[-1] == pytest.approx(5.0)
    assert np.all(np.isfinite(result.temperatures))
    assert result.final_temperature[0] > 300.0


def test_adaptive_respects_dt_max_and_dt_min():
    result = lumped_problem().advance_adaptive(3.0, 400.0, dt0=1.0, dt_max=0.5)
    assert np.all(result.step_sizes <= 0.5 + 1e-12)

    with pytest.raises(RuntimeError, match="dt_min"):
        lumped_problem().advance_adaptive(
            3.0, 400.0, dt0=3.0, dt_min=2.9, rtol=1e-9, atol=1e-12
        )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"t_end": 0.0}, "t_end"),
        ({"t_end": -1.0}, "t_end"),
        ({"rtol": -1.0}, "rtol"),
        ({"atol": -1.0}, "atol"),
        ({"safety": 1.5}, "safety"),
        ({"dt_min": 1.0, "dt_max": 0.5}, "dt_min"),
        ({"dt0": 0.0}, "dt0"),
        ({"max_steps": 0}, "max_steps"),
    ],
)
def test_adaptive_validates_its_options(kwargs, message):
    options = dict(rtol=1e-3)
    options.update(kwargs)
    t_end = options.pop("t_end", 1.0)

    with pytest.raises(ValueError, match=message):
        lumped_problem().advance_adaptive(t_end, 400.0, **options)


def test_adaptive_max_steps_is_enforced():
    with pytest.raises(RuntimeError, match="max_steps"):
        lumped_problem().advance_adaptive(
            10000.0, 400.0, max_steps=2, dt0=0.001, rtol=1e-8, atol=1e-12
        )


# ------------------------------------------------- nonlinear k(T), radiation


def test_adaptive_uses_picard_for_a_temperature_dependent_conductivity():
    # k(T) = 15 + 0.45 (T - 300) rises from 15 to 60 W/(m K) as the slab
    # heats.  With k frozen at the initial state the long-time adaptive
    # solution is ~15 K off the steady state; the Picard adaptive path
    # must converge to the Picard steady solution.
    from tat.properties import CallableProperty

    cv = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(20,)))
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 15.0 + 0.45 * (t - 300.0)),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    steady = problem.solve_steady()
    adaptive = problem.advance_adaptive(5000.0, 300.0, rtol=1e-6, dt_max=5.0)
    assert np.all(np.isfinite(adaptive.final_temperature))
    np.testing.assert_allclose(adaptive.final_temperature, steady, atol=0.01)


def test_adaptive_nonlinear_iteration_for_radiation():
    # A Radiation boundary is linearised about the surface temperature, so
    # the adaptive step must run the same nonlinear iteration as
    # advance()/solve().  Capping it at one iteration must fail to
    # converge (old behaviour: the option was ignored and the surface
    # stayed frozen).
    from tat.boundary_conditions import Radiation

    cv = ControlVolume(CartesianMesh(bounds=((0.0, 0.05),), cells=(5,)))
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 1500.0),
            Radiation(0, "upper", 1.0, 300.0),
        ],
    )

    converged = problem.advance_adaptive(400.0, 300.0, rtol=1e-4, dt_max=100.0)
    assert np.all(np.isfinite(converged.final_temperature))

    with pytest.raises(RuntimeError, match="nonlinear iteration did not converge"):
        problem.advance_adaptive(
            400.0, 300.0, rtol=1e-4, dt_max=100.0, picard_max_iterations=1
        )


def test_adaptive_picard_options_are_validated():
    with pytest.raises(ValueError, match="picard_tolerance"):
        lumped_problem().advance_adaptive(1.0, 400.0, picard_tolerance=0.0)
    with pytest.raises(ValueError, match="picard_max_iterations"):
        lumped_problem().advance_adaptive(1.0, 400.0, picard_max_iterations=0)


# ---------------------------------------------------------------------
# Assembly and factorisation hoisting in advance_adaptive
# ---------------------------------------------------------------------

def _counting(monkeypatch, module, name):
    calls = [0]
    original = getattr(module, name)

    def counted(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_adaptive_picard_factorises_once_per_picard_iteration(monkeypatch):
    # Backward Euler takes no part in the Picard iteration and is
    # factorised once per trial from the converged state.  Every Picard
    # iteration and every post-convergence backward-Euler solve evaluates
    # the conductivity exactly once, so splu calls must be one fewer than
    # conductivity evaluations.  (Before the hoist each iteration
    # factorised both systems and this invariant failed by ~2x.)
    import tat.adaptive as adaptive_module
    from tat.properties import CallableProperty

    cv = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(8,)))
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

    factorisations = _counting(monkeypatch, adaptive_module, "splu")
    evaluations = _counting(
        monkeypatch, ConductionProblem, "_conductivity"
    )

    result = problem.advance_adaptive(
        20.0, 300.0, rtol=1e-4, atol=1e-7, dt_max=2.0,
        nonlinear_solver="picard",
    )

    assert np.all(np.isfinite(result.temperatures))
    # One initial conductivity evaluation precedes the loop; afterwards
    # every evaluation is followed by exactly one factorisation.
    assert factorisations[0] == evaluations[0] - 1


def test_adaptive_constant_data_assembles_the_operator_once(monkeypatch):

    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(20,)))
    problem = ConductionProblem(
        cv,
        conductivity=10.0,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    assemblies = _counting(
        monkeypatch, ConductionProblem, "_step_assembly"
    )
    cached = problem.advance_adaptive(5.0, 300.0, rtol=1e-6, dt_max=0.5)
    assert assemblies[0] == 1
    assert cached.n_steps > 5

    monkeypatch.undo()
    # The cached run is bit-for-bit the uncached one.
    original = ConductionProblem._boundary_and_source_are_constant
    ConductionProblem._boundary_and_source_are_constant = lambda self: False
    try:
        uncached = problem.advance_adaptive(5.0, 300.0, rtol=1e-6, dt_max=0.5)
    finally:
        ConductionProblem._boundary_and_source_are_constant = original

    np.testing.assert_array_equal(cached.times, uncached.times)
    np.testing.assert_array_equal(cached.temperatures, uncached.temperatures)
    np.testing.assert_array_equal(
        cached.error_estimates, uncached.error_estimates
    )
