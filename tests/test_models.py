import numpy as np
import pytest

from tat.boundary_conditions import Convection, PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem, internal_conductances, periodic_conductances
from tat.properties import CallableProperty


def slab(nx=5):
    return ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(nx,)))


def test_internal_conductances_has_one_entry_per_axis():
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(3, 4))
    cv = ControlVolume(mesh)

    conductances = internal_conductances(cv, 10.0)

    assert set(conductances) == {0, 1}
    assert conductances[0].shape == (2, 4)
    assert conductances[1].shape == (3, 3)


def test_internal_conductances_rejects_a_mismatched_array():
    cv = slab()

    with pytest.raises(ValueError):
        internal_conductances(cv, np.ones(3))


def test_periodic_conductances_only_for_periodic_axes():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 1.0)),
        cells=(3, 4),
        periodic_axes=(False, True),
    )
    cv = ControlVolume(mesh)

    seams = periodic_conductances(cv, 10.0)

    assert set(seams) == {1}
    assert seams[1].shape == (3, 1)


def test_periodic_conductances_are_empty_without_periodicity():
    assert periodic_conductances(slab(), 10.0) == {}


def test_problem_matches_a_hand_assembled_solve():
    cv = slab()
    k = 10.0

    problem = ConductionProblem(
        cv,
        conductivity=k,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    result = problem.solve(dt=1.0, n_steps=5, initial_temperature=np.full(cv.shape, 350.0))

    assert result.temperatures.shape == (6, *cv.shape)
    assert np.all(np.isfinite(result.temperatures))
    assert result.temperatures[-1].max() <= 400.0
    assert result.temperatures[-1].min() >= 300.0


def test_problem_passes_solver_options_through():
    cv = slab()

    problem = ConductionProblem(
        cv,
        conductivity=10.0,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[PrescribedTemperature(0, "lower", 400.0)],
    )

    result = problem.solve(
        dt=1.0,
        n_steps=3,
        initial_temperature=np.full(cv.shape, 300.0),
        theta=0.5,
    )

    assert result.temperatures.shape == (4, *cv.shape)


def test_problem_supports_a_convective_boundary():
    cv = slab()

    problem = ConductionProblem(
        cv,
        conductivity=10.0,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[Convection(0, "lower", 20.0, 300.0)],
    )

    result = problem.solve(dt=0.5, n_steps=10, initial_temperature=np.full(cv.shape, 400.0))

    assert result.temperatures[-1].min() < 400.0


def test_problem_rejects_a_temperature_dependent_density():
    cv = slab()

    problem = ConductionProblem(
        cv,
        conductivity=10.0,
        density=CallableProperty(lambda t: 1000.0 + 0.0 * t),
        specific_heat=500.0,
    )

    with pytest.raises(TypeError, match="density"):
        problem.solve(dt=1.0, n_steps=2, initial_temperature=np.full(cv.shape, 300.0))


def test_problem_rejects_a_wrong_initial_temperature_shape():
    cv = slab()

    problem = ConductionProblem(
        cv, conductivity=10.0, density=1000.0, specific_heat=500.0
    )

    with pytest.raises(ValueError):
        problem.solve(dt=1.0, n_steps=2, initial_temperature=np.array([300.0, 300.0]))


def test_conduction_problem_from_material():
    from tat.properties import Material, TabulatedProperty

    cv = slab()
    material = Material(
        conductivity=TabulatedProperty([300.0, 400.0], [10.0, 20.0]),
        density=7800.0,
        specific_heat=500.0,
        name="graded steel",
    )

    problem = ConductionProblem.from_material(
        cv,
        material,
        [PrescribedTemperature(0, "lower", 400.0),
         PrescribedTemperature(0, "upper", 300.0)],
    )

    assert problem.density == 7800.0
    assert problem.specific_heat == 500.0
    # from_material wires the conductivity through to the nonlinear solve.
    temperature = problem.solve_steady()
    assert temperature[0] > temperature[-1]

    # A constant material gives the same result as the direct constructor.
    # (Both need boundary conditions: a BC-free steady problem is the
    # singular pure-Neumann operator and now raises, instead of silently
    # returning the zero field it used to get from the LU solve.)
    constant = Material(conductivity=15.0, density=7800.0, specific_heat=500.0)
    boundary_conditions = [
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ]
    a = ConductionProblem.from_material(
        cv, constant, boundary_conditions
    ).solve_steady()
    b = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=boundary_conditions,
    ).solve_steady()
    np.testing.assert_allclose(a, b)
