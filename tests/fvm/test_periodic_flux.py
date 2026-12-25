import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    periodic_face_conductance,
    periodic_face_heat_rate,
)
from tat.mesh.structured import CylindricalMesh, SphericalMesh


def make_cylindrical_mesh():
    return CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(2, 4, 2),
    )


def make_spherical_mesh():
    return SphericalMesh(
        bounds=(
            (1.0, 2.0),
            (0.2, 2.8),
            (0.0, 2.0 * np.pi),
        ),
        cells=(2, 2, 4),
    )


def test_cylindrical_periodic_theta_conductance():
    cv = ControlVolume(make_cylindrical_mesh())

    conductance = periodic_face_conductance(cv, conductivity=3.0, axis=1)

    assert conductance.shape == (2, 1, 2)
    assert np.all(conductance > 0.0)


def test_cylindrical_periodic_heat_rate():
    cv = ControlVolume(make_cylindrical_mesh())
    temperature = np.zeros(cv.shape)
    temperature[:, -1, :] = 20.0
    temperature[:, 0, :] = 10.0

    rate = periodic_face_heat_rate(cv, temperature, conductivity=3.0, axis=1)

    assert rate.shape == (2, 1, 2)
    assert np.all(rate > 0.0)


def test_periodic_heat_rate_sign_reversal():
    cv = ControlVolume(make_cylindrical_mesh())
    temperature = np.arange(np.prod(cv.shape), dtype=float).reshape(cv.shape)

    forward = periodic_face_heat_rate(cv, temperature, 3.0, axis=1)
    reverse = periodic_face_heat_rate(cv, -temperature, 3.0, axis=1)

    np.testing.assert_allclose(forward, -reverse)


def test_periodic_variable_conductivity():
    cv = ControlVolume(make_cylindrical_mesh())
    conductivity = np.full(cv.shape, 2.0)
    conductivity[:, -1, :] = 4.0

    conductance = periodic_face_conductance(cv, conductivity, axis=1)

    assert np.all(np.isfinite(conductance))
    assert np.all(conductance > 0.0)


def test_spherical_periodic_phi_conductance():
    cv = ControlVolume(make_spherical_mesh())

    conductance = periodic_face_conductance(cv, conductivity=5.0, axis=2)

    assert conductance.shape == (2, 2, 1)
    assert np.all(conductance > 0.0)


def test_nonperiodic_axis_rejected():
    cv = ControlVolume(make_cylindrical_mesh())

    with pytest.raises(ValueError):
        periodic_face_conductance(cv, conductivity=1.0, axis=0)


def test_invalid_periodic_temperature_shape():
    cv = ControlVolume(make_cylindrical_mesh())

    with pytest.raises(ValueError):
        periodic_face_heat_rate(cv, np.ones((2, 4)), 1.0, axis=1)
