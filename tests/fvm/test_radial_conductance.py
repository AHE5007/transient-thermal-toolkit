import numpy as np

from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import internal_face_conductance, internal_face_heat_rate
from tat.mesh.structured import CylindricalMesh, SphericalMesh


def test_cylindrical_radial_conductance():
    mesh = CylindricalMesh(
        bounds=(
            (1.0, 3.0),
            (0.0, 2.0 * np.pi),
            (0.0, 2.0),
        ),
        cells=(2, 4, 2),
    )
    cv = ControlVolume(mesh)

    conductance = internal_face_conductance(cv, conductivity=10.0, axis=0)

    rf = 2.0
    rp = 1.5
    rn = 2.5
    delta_theta = 2.0 * np.pi / 4
    delta_z = 1.0

    resistance = (np.log(rf / rp) + np.log(rn / rf)) / (10.0 * delta_theta * delta_z)

    np.testing.assert_allclose(
        conductance,
        np.full((1, 4, 2), 1.0 / resistance),
    )


def test_spherical_radial_conductance():
    mesh = SphericalMesh(
        bounds=(
            (1.0, 3.0),
            (0.0, np.pi),
            (0.0, 2.0 * np.pi),
        ),
        cells=(2, 2, 4),
    )
    cv = ControlVolume(mesh)

    conductance = internal_face_conductance(cv, conductivity=10.0, axis=0)

    rf = 2.0
    rp = 1.5
    rn = 2.5

    delta_solid_angle = (np.cos(0.0) - np.cos(np.pi / 2)) * (2.0 * np.pi / 4)

    resistance = ((1.0 / rp - 1.0 / rf) + (1.0 / rf - 1.0 / rn)) / (
        10.0 * delta_solid_angle
    )

    np.testing.assert_allclose(
        conductance,
        np.full((1, 2, 4), 1.0 / resistance),
    )


def test_cylindrical_radial_conductance_variable_k():
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(2, 2, 1),
    )
    cv = ControlVolume(mesh)

    k = np.empty(mesh.shape)
    k[0, :, :] = 10.0
    k[1, :, :] = 20.0

    conductance = internal_face_conductance(cv, k, axis=0)

    rf, rp, rn = 2.0, 1.5, 2.5
    delta_theta = np.pi
    delta_z = 1.0

    resistance = (np.log(rf / rp) / 10.0 + np.log(rn / rf) / 20.0) / (
        delta_theta * delta_z
    )

    np.testing.assert_allclose(
        conductance,
        np.full((1, 2, 1), 1.0 / resistance),
    )


def test_spherical_radial_heat_rate_matches_analytical_solution():
    k = 10.0
    t_inner = 400.0
    t_outer = 300.0

    mesh = SphericalMesh(
        bounds=((1.0, 3.0), (0.4, 1.2), (0.0, 0.7)),
        cells=(2, 1, 1),
    )
    cv = ControlVolume(mesh)

    r_centers = mesh.cell_centers[0]

    temperature = (
        t_inner
        + (t_outer - t_inner) * (1.0 / r_centers - 1.0 / 1.0) / (1.0 / 3.0 - 1.0 / 1.0)
    ).reshape(cv.shape)

    rate = internal_face_heat_rate(cv, temperature, k, axis=0)

    delta_omega = 0.7 * (np.cos(0.4) - np.cos(1.2))

    expected = k * delta_omega * (t_inner - t_outer) / (1.0 / 1.0 - 1.0 / 3.0)

    np.testing.assert_allclose(rate, expected, rtol=1e-12)
