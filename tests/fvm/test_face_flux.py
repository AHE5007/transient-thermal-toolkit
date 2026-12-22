import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    internal_face_conductance,
    internal_face_heat_rate,
)
from tat.mesh.structured import CartesianMesh


def make_cv():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(2,),
    )
    return ControlVolume(mesh)


def test_uniform_conductivity_conductance():
    cv = make_cv()

    conductance = internal_face_conductance(
        cv,
        conductivity=10.0,
        axis=0,
    )

    np.testing.assert_allclose(conductance, [20.0])


def test_spatially_varying_conductivity():
    cv = make_cv()

    conductance = internal_face_conductance(
        cv,
        conductivity=np.array([10.0, 20.0]),
        axis=0,
    )

    expected = 1.0 / (0.25 / 10.0 + 0.25 / 20.0)

    np.testing.assert_allclose(conductance, [expected])


def test_heat_rate_direction():
    cv = make_cv()

    rate = internal_face_heat_rate(
        cv,
        temperature=np.array([400.0, 300.0]),
        conductivity=10.0,
        axis=0,
    )

    assert rate[0] > 0.0


def test_heat_rate_reverses_with_temperature():
    cv = make_cv()

    rate = internal_face_heat_rate(
        cv,
        temperature=np.array([300.0, 400.0]),
        conductivity=10.0,
        axis=0,
    )

    assert rate[0] < 0.0


@pytest.mark.parametrize(
    "conductivity",
    [0.0, -1.0, np.nan, np.inf],
)
def test_invalid_conductivity(conductivity):
    cv = make_cv()

    with pytest.raises(ValueError):
        internal_face_conductance(cv, conductivity, axis=0)


def test_invalid_conductivity_shape():
    cv = make_cv()

    with pytest.raises(ValueError):
        internal_face_conductance(
            cv,
            np.array([10.0, 20.0, 30.0]),
            axis=0,
        )


def test_invalid_temperature_shape():
    cv = make_cv()

    with pytest.raises(ValueError):
        internal_face_heat_rate(
            cv,
            np.array([400.0, 300.0, 200.0]),
            10.0,
            axis=0,
        )
