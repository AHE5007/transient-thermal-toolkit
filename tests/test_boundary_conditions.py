import numpy as np
import pytest

from tat.boundary_conditions import (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    assemble_boundary_inputs,
)
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import boundary_face_conductance
from tat.fvm.solver import solve_transient_conduction
from tat.mesh.structured import CartesianMesh


def slab(nx=4):
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(nx,))
    return ControlVolume(mesh)


def test_prescribed_temperature_uses_the_conduction_conductance():
    cv = slab()

    condition = PrescribedTemperature(0, "lower", 350.0)
    conductances, temperatures, fluxes = assemble_boundary_inputs(cv, 12.0, [condition])

    np.testing.assert_allclose(
        conductances[(0, "lower")],
        boundary_face_conductance(cv, 12.0, axis=0, side="lower"),
    )
    np.testing.assert_allclose(temperatures[(0, "lower")], [350.0])
    assert fluxes == {}


def plate():
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 0.5)), cells=(4, 3))
    return ControlVolume(mesh)


def test_prescribed_temperature_accepts_a_face_field():
    cv = plate()

    field = np.array([[300.0, 310.0, 320.0]])

    conductances, temperatures, _ = assemble_boundary_inputs(
        cv, 10.0, [PrescribedTemperature(0, "upper", field)]
    )

    np.testing.assert_allclose(temperatures[(0, "upper")], field)


def test_prescribed_temperature_rejects_a_wrongly_shaped_field():
    cv = plate()

    condition = PrescribedTemperature(0, "lower", np.array([300.0, 310.0]))

    with pytest.raises(ValueError):
        assemble_boundary_inputs(cv, 10.0, [condition])


def test_convection_conductance_is_the_series_of_conduction_and_convection():
    cv = slab()
    h = 15.0
    area = cv.face_areas[0][0]

    conductances, temperatures, _ = assemble_boundary_inputs(
        cv, 10.0, [Convection(0, "lower", h, 293.0)]
    )

    conduction = boundary_face_conductance(cv, 10.0, axis=0, side="lower")
    expected = conduction * h * area / (conduction + h * area)

    np.testing.assert_allclose(conductances[(0, "lower")], expected)
    np.testing.assert_allclose(temperatures[(0, "lower")], [293.0])


def test_convection_rejects_a_negative_coefficient():
    cv = slab()

    with pytest.raises(ValueError):
        assemble_boundary_inputs(cv, 10.0, [Convection(0, "lower", -1.0, 293.0)])


def test_heat_flux_is_returned_as_a_flux_and_not_a_conductance():
    cv = slab()

    conductances, temperatures, fluxes = assemble_boundary_inputs(
        cv, 10.0, [HeatFlux(0, "lower", 250.0)]
    )

    assert conductances == {}
    assert temperatures == {}
    np.testing.assert_allclose(fluxes[(0, "lower")], [250.0])


def test_insulated_condition_contributes_nothing():
    cv = slab()

    conductances, temperatures, fluxes = assemble_boundary_inputs(
        cv, 10.0, [Insulated(0, "lower")]
    )

    assert conductances == {}
    assert temperatures == {}
    assert fluxes == {}


def test_duplicate_conditions_on_one_side_are_rejected():
    cv = slab()

    conditions = [
        PrescribedTemperature(0, "lower", 300.0),
        HeatFlux(0, "lower", 100.0),
    ]

    with pytest.raises(ValueError):
        assemble_boundary_inputs(cv, 10.0, conditions)


def test_invalid_side_is_rejected():
    with pytest.raises(ValueError):
        PrescribedTemperature(0, "left", 300.0)


def test_solve_with_assembled_boundary_conditions():
    cv = slab(nx=4)

    conductances, temperatures, fluxes = assemble_boundary_inputs(
        cv,
        10.0,
        [
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    result = solve_transient_conduction(
        cv,
        density=1000.0,
        specific_heat=500.0,
        dt=10.0,
        old_temperature=np.full(cv.shape, 350.0),
        internal_conductances={0: np.full(3, 10.0 * 0.25 / 0.25)},
        boundary_conductances=conductances,
        boundary_temperatures=temperatures,
    )

    assert result.converged
    assert np.all(result.temperature >= 300.0)
    assert np.all(result.temperature <= 400.0)


def test_convective_boundary_approaches_the_ambient_temperature():
    cv = slab(nx=3)
    h = 500.0
    ambient = 300.0

    conductances, temperatures, _ = assemble_boundary_inputs(
        cv, 10.0, [Convection(0, "lower", h, ambient)]
    )

    result = solve_transient_conduction(
        cv,
        density=1000.0,
        specific_heat=500.0,
        dt=1.0,
        old_temperature=np.full(cv.shape, 400.0),
        internal_conductances={0: np.full(2, 10.0 / (1.0 / 3.0))},
        boundary_conductances=conductances,
        boundary_temperatures=temperatures,
    )

    assert result.temperature.min() < 400.0
    assert result.temperature[0] < result.temperature[-1]
