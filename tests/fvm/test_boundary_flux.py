import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    boundary_face_conductance,
    boundary_face_heat_rate,
    boundary_heat_flux_rate,
)
from tat.mesh.structured import (
    CartesianMesh,
    CylindricalMesh,
    SphericalMesh,
)


def test_cartesian_boundary_conductance():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(2,))
    cv = ControlVolume(mesh)

    conductance = boundary_face_conductance(cv, conductivity=2.0, axis=0, side="lower")

    assert conductance == pytest.approx(8.0)


def test_cartesian_boundary_temperature_heat_rate():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(2,))
    cv = ControlVolume(mesh)
    temperature = np.array([20.0, 30.0])

    rate = boundary_face_heat_rate(
        cv,
        temperature,
        boundary_temperature=100.0,
        conductivity=2.0,
        axis=0,
        side="lower",
    )

    assert rate == pytest.approx(640.0)


def test_cartesian_boundary_heat_flux_rate():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(2,))
    cv = ControlVolume(mesh)

    rate = boundary_heat_flux_rate(cv, inward_heat_flux=10.0, axis=0, side="lower")

    assert rate == pytest.approx(10.0)


@pytest.mark.parametrize(
    "mesh_type",
    [CylindricalMesh, SphericalMesh],
)
def test_radial_boundary_conductance(mesh_type):
    mesh = mesh_type(
        bounds=((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)),
        cells=(2, 2, 2),
    )
    cv = ControlVolume(mesh)

    conductance = boundary_face_conductance(cv, conductivity=5.0, axis=0, side="lower")

    r_face = mesh.face_coordinates[0][0]
    r_center = (mesh.face_coordinates[0][0] + mesh.face_coordinates[0][1]) / 2
    lower_face = cv.boundary_face_slices(0, "lower")[1]
    area = cv.face_areas[0][lower_face]

    if mesh_type is CylindricalMesh:
        expected = 5.0 * area / (r_face * abs(np.log(r_face / r_center)))
    else:
        expected = 5.0 * area / (r_face**2 * abs(1.0 / r_center - 1.0 / r_face))

    np.testing.assert_allclose(conductance, expected)


def test_boundary_temperature_must_match_face_shape():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 1.0)),
        cells=(2, 2),
    )
    cv = ControlVolume(mesh)
    temperature = np.full(cv.shape, 20.0)

    with pytest.raises(ValueError):
        boundary_face_heat_rate(
            cv,
            temperature,
            boundary_temperature=np.ones((3,)),
            conductivity=1.0,
            axis=0,
            side="lower",
        )


def test_invalid_boundary_side():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(2,))
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError):
        boundary_face_conductance(cv, conductivity=1.0, axis=0, side="middle")
