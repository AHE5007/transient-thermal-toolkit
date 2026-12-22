"""Tests for the store_steps snapshot option on the step driver."""

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import solve_transient_conduction_steps
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem, internal_conductances


def slab_problem(nx=10):
    return ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(nx,)))


def run(cv, **kwargs):
    k = 15.0
    return solve_transient_conduction_steps(
        cv,
        density=7800.0,
        specific_heat=500.0,
        dt=1.0,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=20,
        internal_conductances=internal_conductances(cv, k),
        boundary_conductances={(0, "lower"): np.array(150.0)},
        boundary_temperatures={(0, "lower"): np.array(400.0)},
        **kwargs,
    )


def test_store_steps_all_is_the_default_and_stores_every_step():
    cv = slab_problem()
    default = run(cv)
    explicit = run(cv, store_steps="all")

    assert default.temperatures.shape == (21, *cv.shape)
    assert default.snapshot_steps is None
    np.testing.assert_allclose(default.temperatures, explicit.temperatures)
    assert default.final_temperature.shape == cv.shape
    assert default.temperature_at_step(20) is not None


def test_store_steps_integer_keeps_that_many_snapshots_including_ends():
    cv = slab_problem()
    full = run(cv)
    sparse = run(cv, store_steps=3)

    np.testing.assert_array_equal(sparse.snapshot_steps, [0, 10, 20])
    assert sparse.temperatures.shape == (3, *cv.shape)
    np.testing.assert_allclose(sparse.temperatures[0], full.temperatures[0])
    np.testing.assert_allclose(sparse.temperatures[1], full.temperatures[10])
    np.testing.assert_allclose(sparse.temperatures[-1], full.temperatures[-1])
    # Diagnostics still cover every step.
    assert sparse.residual_norms.shape == (20,)
    np.testing.assert_allclose(sparse.residual_norms, full.residual_norms)


def test_temperature_at_step_reports_unstored_steps():
    cv = slab_problem()
    sparse = run(cv, store_steps=3)

    np.testing.assert_allclose(sparse.temperature_at_step(10), sparse.temperatures[1])
    with pytest.raises(ValueError, match="not stored"):
        sparse.temperature_at_step(7)
    with pytest.raises(IndexError):
        sparse.temperature_at_step(21)


def test_store_steps_sequence_is_used_verbatim():
    cv = slab_problem()
    full = run(cv)
    sparse = run(cv, store_steps=[0, 4, 18, 20])

    np.testing.assert_array_equal(sparse.snapshot_steps, [0, 4, 18, 20])
    assert sparse.temperatures.shape == (4, *cv.shape)
    for index, step in enumerate([0, 4, 18, 20]):
        np.testing.assert_allclose(sparse.temperatures[index], full.temperatures[step])


def test_store_steps_validation():
    cv = slab_problem()

    with pytest.raises(ValueError, match="at least 2"):
        run(cv, store_steps=1)
    with pytest.raises(ValueError, match="exceeds"):
        run(cv, store_steps=100)
    with pytest.raises(ValueError, match="include 0 and the final step"):
        run(cv, store_steps=[0, 5])
    with pytest.raises(ValueError, match="include 0 and the final step"):
        run(cv, store_steps=[2, 20])
    with pytest.raises(ValueError, match="strictly increasing"):
        run(cv, store_steps=[0, 10, 10, 20])
    with pytest.raises(ValueError, match="integers"):
        run(cv, store_steps=[0.0, 10.5, 20.0])
    with pytest.raises(TypeError, match="boolean"):
        run(cv, store_steps=True)
    with pytest.raises(ValueError, match="'all'"):
        run(cv, store_steps="last")
    with pytest.raises(ValueError, match="non-empty"):
        run(cv, store_steps=[])


def test_conduction_problem_passes_store_steps_through():
    cv = slab_problem()
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    result = problem.solve(
        dt=1.0, n_steps=10, initial_temperature=300.0, store_steps=2
    )

    assert result.temperatures.shape == (2, *cv.shape)
    np.testing.assert_array_equal(result.snapshot_steps, [0, 10])
    assert result.n_snapshots == 2
    assert result.final_temperature.shape == cv.shape
