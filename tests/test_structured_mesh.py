import numpy as np
import pytest

from tat.mesh import CartesianMesh, CylindricalMesh, SphericalMesh


def test_1d_mesh():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(4,),
    )

    assert mesh.ndim == 1
    assert mesh.shape == (4,)

    np.testing.assert_allclose(
        mesh.cell_centers[0],
        [0.25, 0.75, 1.25, 1.75],
    )

    np.testing.assert_allclose(
        mesh.cell_volumes,
        0.5,
    )

    assert mesh.face_areas[0].shape == (5,)
    np.testing.assert_allclose(mesh.face_areas[0], 1.0)

    np.testing.assert_allclose(
        mesh.face_distances[0],
        [0.25, 0.5, 0.5, 0.5, 0.25],
    )


def test_2d_mesh():
    mesh = CartesianMesh(
        bounds=((0.0, 0.10), (0.0, 0.05)),
        cells=(10, 5),
    )

    assert mesh.ndim == 2
    assert mesh.shape == (10, 5)

    assert mesh.cell_volumes.shape == (10, 5)
    np.testing.assert_allclose(mesh.cell_volumes, 1e-4)

    np.testing.assert_allclose(
        mesh.cell_centers[0],
        np.arange(0.005, 0.10, 0.01),
    )

    np.testing.assert_allclose(
        mesh.cell_centers[1],
        np.arange(0.005, 0.05, 0.01),
    )

    assert mesh.face_areas[0].shape == (11, 5)
    assert mesh.face_areas[1].shape == (10, 6)

    np.testing.assert_allclose(mesh.face_areas[0], 0.01)
    np.testing.assert_allclose(mesh.face_areas[1], 0.01)

    dx = mesh.face_distances[0]
    dy = mesh.face_distances[1]

    np.testing.assert_allclose(dx[0, :], 0.005)
    np.testing.assert_allclose(dx[1:-1, :], 0.01)
    np.testing.assert_allclose(dx[-1, :], 0.005)

    np.testing.assert_allclose(dy[:, 0], 0.005)
    np.testing.assert_allclose(dy[:, 1:-1], 0.01)
    np.testing.assert_allclose(dy[:, -1], 0.005)


def test_3d_mesh():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 2.0), (0.0, 3.0)),
        cells=(10, 20, 30),
    )

    assert mesh.ndim == 3
    assert mesh.shape == (10, 20, 30)

    assert mesh.cell_volumes.shape == (10, 20, 30)

    for axis, expected_shape in enumerate([(11, 20, 30), (10, 21, 30), (10, 20, 31)]):
        assert mesh.face_areas[axis].shape == expected_shape
        assert mesh.face_distances[axis].shape == expected_shape

    np.testing.assert_allclose(mesh.cell_volumes, 0.001)

    for area in mesh.face_areas:
        np.testing.assert_allclose(area, 0.01)


def test_total_domain_volume():
    cases = [
        (((0.0, 2.0),), (10,), 2.0),
        (((0.0, 2.0), (0.0, 3.0)), (10, 15), 6.0),
        (
            ((0.0, 2.0), (0.0, 3.0), (0.0, 4.0)),
            (10, 15, 20),
            24.0,
        ),
    ]

    for bounds, cells, expected_volume in cases:
        mesh = CartesianMesh(bounds, cells)

        assert np.isclose(
            np.sum(mesh.cell_volumes),
            expected_volume,
        )


@pytest.mark.parametrize(
    "bounds, cells",
    [
        (((0.0, 1.0),), (0,)),
        (((0.0, 1.0),), (-2,)),
        (((0.0, 1.0),), (2.5,)),
        (((0.0, 1.0),), (True,)),
        (((1.0, 0.0),), (10,)),
        (((0.0, float("inf")),), (10,)),
        (((0.0, 1.0), (0.0, 1.0)), (10,)),
        (((0.0, 1.0, 2.0),), (10,)),
        ((), ()),
    ],
)
def test_invalid_mesh_input(bounds, cells):
    with pytest.raises(ValueError):
        CartesianMesh(bounds, cells)


def test_cylindrical_mesh_shape_and_dimension():
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, np.pi / 2), (0.0, 2.0)),
        cells=(2, 4, 3),
    )

    assert mesh.ndim == 3
    assert mesh.shape == (2, 4, 3)
    assert mesh.cell_volumes.shape == (2, 4, 3)

    assert mesh.face_areas[0].shape == (3, 4, 3)
    assert mesh.face_areas[1].shape == (2, 5, 3)
    assert mesh.face_areas[2].shape == (2, 4, 4)

    assert mesh.face_distances[0].shape == (3, 4, 3)
    assert mesh.face_distances[1].shape == (2, 5, 3)
    assert mesh.face_distances[2].shape == (2, 4, 4)


def test_cylindrical_cell_centers():
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, 2.0), (0.0, 6.0)),
        cells=(2, 2, 3),
    )

    r, theta, z = mesh.cell_centers

    np.testing.assert_allclose(r, [1.5, 2.5])
    np.testing.assert_allclose(theta, [0.5, 1.5])
    np.testing.assert_allclose(z, [1.0, 3.0, 5.0])


def test_cylindrical_cell_volumes():
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, np.pi / 2), (0.0, 2.0)),
        cells=(2, 4, 3),
    )

    expected_total = 0.5 * (3.0**2 - 1.0**2) * (np.pi / 2) * 2.0

    assert mesh.cell_volumes.sum() == pytest.approx(expected_total)


def test_cylindrical_face_areas():
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(2, 2, 2),
    )

    radial_areas, angular_areas, axial_areas = mesh.face_areas

    # Radial face area: r * delta_theta * delta_z
    assert radial_areas[1, 0, 0] == pytest.approx(2.0 * 1.0 * 2.0)

    # Angular face area: delta_r * delta_z
    assert angular_areas[0, 1, 0] == pytest.approx(1.0 * 2.0)

    # Axial face area: 0.5 * (r_e^2 - r_w^2) * delta_theta
    expected_axial_area = 0.5 * (2.0**2 - 1.0**2) * 1.0
    assert axial_areas[0, 0, 1] == pytest.approx(expected_axial_area)


def test_cylindrical_face_distances():
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(2, 2, 2),
    )

    radial, angular, axial = mesh.face_distances

    assert radial[0, 0, 0] == pytest.approx(0.5)
    assert radial[1, 0, 0] == pytest.approx(1.0)
    assert radial[2, 0, 0] == pytest.approx(0.5)

    # Angular distances depend on the radial cell-center coordinate.
    assert angular[0, 0, 0] == pytest.approx(1.5 * 0.5)
    assert angular[0, 1, 0] == pytest.approx(1.5 * 1.0)
    assert angular[0, 2, 0] == pytest.approx(1.5 * 0.5)

    assert axial[0, 0, 0] == pytest.approx(1.0)
    assert axial[0, 0, 1] == pytest.approx(2.0)
    assert axial[0, 0, 2] == pytest.approx(1.0)


def test_cylindrical_mesh_includes_axis():
    mesh = CylindricalMesh(
        bounds=((0.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(2, 4, 2),
    )

    radial_areas = mesh.face_areas[0]

    assert np.all(radial_areas[0, :, :] == 0.0)


def test_cylindrical_axisymmetric_limit():
    mesh = CylindricalMesh(
        bounds=((0.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(5, 1, 4),
    )

    assert mesh.shape == (5, 1, 4)
    assert mesh.cell_volumes.shape == (5, 1, 4)


@pytest.mark.parametrize(
    "bounds, cells, error",
    [
        (((-1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), (2, 2, 2), ValueError),
        (((1.0, 2.0), (0.0, 7.0), (0.0, 1.0)), (2, 2, 2), ValueError),
        (((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), (2, 0, 2), ValueError),
        (((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)), (2, 2.5, 2), TypeError),
    ],
)
def test_cylindrical_mesh_rejects_invalid_input(bounds, cells, error):
    with pytest.raises(error):
        CylindricalMesh(bounds, cells)


def test_spherical_mesh_shape_and_dimension():
    mesh = SphericalMesh(
        bounds=(
            (1.0, 3.0),
            (0.0, np.pi / 2),
            (0.0, np.pi),
        ),
        cells=(2, 4, 3),
    )

    assert mesh.ndim == 3
    assert mesh.shape == (2, 4, 3)
    assert mesh.cell_volumes.shape == (2, 4, 3)

    assert mesh.face_areas[0].shape == (3, 4, 3)
    assert mesh.face_areas[1].shape == (2, 5, 3)
    assert mesh.face_areas[2].shape == (2, 4, 4)

    assert mesh.face_distances[0].shape == (3, 4, 3)
    assert mesh.face_distances[1].shape == (2, 5, 3)
    assert mesh.face_distances[2].shape == (2, 4, 4)


def test_spherical_cell_centers():
    mesh = SphericalMesh(
        bounds=((1.0, 3.0), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(2, 2, 4),
    )

    r, theta, phi = mesh.cell_centers

    np.testing.assert_allclose(r, [1.5, 2.5])
    np.testing.assert_allclose(theta, [np.pi / 4, 3 * np.pi / 4])
    np.testing.assert_allclose(
        phi,
        [np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4],
    )


def test_spherical_total_volume():
    bounds = (
        (1.0, 3.0),
        (0.0, np.pi / 2),
        (0.0, np.pi),
    )

    mesh = SphericalMesh(bounds=bounds, cells=(3, 4, 5))

    expected = (3.0**3 - 1.0**3) / 3.0 * (np.cos(0.0) - np.cos(np.pi / 2)) * np.pi

    assert mesh.cell_volumes.sum() == pytest.approx(expected)


def test_full_sphere_volume():
    radius = 2.0

    mesh = SphericalMesh(
        bounds=(
            (0.0, radius),
            (0.0, np.pi),
            (0.0, 2.0 * np.pi),
        ),
        cells=(4, 6, 8),
    )

    expected = 4.0 / 3.0 * np.pi * radius**3

    assert mesh.cell_volumes.sum() == pytest.approx(expected)


def test_spherical_face_areas():
    mesh = SphericalMesh(
        bounds=(
            (1.0, 3.0),
            (0.0, np.pi),
            (0.0, np.pi),
        ),
        cells=(2, 2, 2),
    )

    radial_areas, theta_areas, phi_areas = mesh.face_areas

    # Radial face.
    expected_radial = 2.0**2 * (np.cos(0.0) - np.cos(np.pi / 2)) * (np.pi / 2)

    assert radial_areas[1, 0, 0] == pytest.approx(expected_radial)

    # Polar face.
    expected_theta = 0.5 * (2.0**2 - 1.0**2) * np.sin(np.pi / 2) * (np.pi / 2)

    assert theta_areas[0, 1, 0] == pytest.approx(expected_theta)

    # Azimuthal face.
    expected_phi = 0.5 * (2.0**2 - 1.0**2) * (np.pi / 2)

    assert phi_areas[0, 0, 1] == pytest.approx(expected_phi)


def test_spherical_face_distances():
    mesh = SphericalMesh(
        bounds=(
            (1.0, 3.0),
            (0.0, np.pi),
            (0.0, 2.0 * np.pi),
        ),
        cells=(2, 2, 2),
    )

    radial, theta, phi = mesh.face_distances

    # Radial distances.
    assert radial[0, 0, 0] == pytest.approx(0.5)
    assert radial[1, 0, 0] == pytest.approx(1.0)
    assert radial[2, 0, 0] == pytest.approx(0.5)

    # Polar distances: r * delta_theta.
    assert theta[0, 0, 0] == pytest.approx(1.5 * np.pi / 4)
    assert theta[0, 1, 0] == pytest.approx(1.5 * np.pi / 2)

    # Azimuthal distances: r * sin(theta) * delta_phi.
    expected = 1.5 * np.sin(np.pi / 4) * np.pi
    assert phi[0, 0, 1] == pytest.approx(expected)


def test_spherical_polar_face_areas_vanish_at_poles():
    mesh = SphericalMesh(
        bounds=(
            (0.0, 2.0),
            (0.0, np.pi),
            (0.0, 2.0 * np.pi),
        ),
        cells=(2, 4, 3),
    )

    theta_areas = mesh.face_areas[1]

    np.testing.assert_allclose(theta_areas[:, 0, :], 0.0, atol=1e-14)
    np.testing.assert_allclose(theta_areas[:, -1, :], 0.0, atol=1e-14)


@pytest.mark.parametrize(
    "bounds, cells, error",
    [
        (((-1.0, 2.0), (0.0, np.pi), (0.0, 1.0)), (2, 2, 2), ValueError),
        (((1.0, 2.0), (-0.1, np.pi), (0.0, 1.0)), (2, 2, 2), ValueError),
        (((1.0, 2.0), (0.0, np.pi + 0.1), (0.0, 1.0)), (2, 2, 2), ValueError),
        (((1.0, 2.0), (0.0, np.pi), (0.0, 7.0)), (2, 2, 2), ValueError),
        (((1.0, 2.0), (0.0, np.pi), (0.0, 1.0)), (2, 0, 2), ValueError),
        (((1.0, 2.0), (0.0, np.pi), (0.0, 1.0)), (2, 2.5, 2), TypeError),
    ],
)
def test_spherical_mesh_rejects_invalid_input(bounds, cells, error):
    with pytest.raises(error):
        SphericalMesh(bounds, cells)


def test_cartesian_total_volume_conservation():
    mesh = CartesianMesh(
        bounds=((1.0, 4.0), (-2.0, 3.0), (0.0, 2.0)),
        cells=(5, 6, 4),
    )

    expected_volume = 3.0 * 5.0 * 2.0

    assert np.isclose(
        np.sum(mesh.cell_volumes),
        expected_volume,
    )


def test_cylindrical_total_volume_conservation():
    r_min, r_max = 1.0, 3.0
    theta_min, theta_max = 0.5, 2.5
    z_min, z_max = -1.0, 4.0

    mesh = CylindricalMesh(
        bounds=(
            (r_min, r_max),
            (theta_min, theta_max),
            (z_min, z_max),
        ),
        cells=(8, 12, 10),
    )

    expected_volume = (
        0.5 * (r_max**2 - r_min**2) * (theta_max - theta_min) * (z_max - z_min)
    )

    assert np.isclose(
        np.sum(mesh.cell_volumes),
        expected_volume,
    )


def test_spherical_total_volume_conservation():
    r_min, r_max = 1.0, 3.0
    theta_min, theta_max = 0.2, 2.4
    phi_min, phi_max = 0.3, 5.0

    mesh = SphericalMesh(
        bounds=(
            (r_min, r_max),
            (theta_min, theta_max),
            (phi_min, phi_max),
        ),
        cells=(8, 12, 16),
    )

    expected_volume = (
        (r_max**3 - r_min**3)
        / 3.0
        * (np.cos(theta_min) - np.cos(theta_max))
        * (phi_max - phi_min)
    )

    assert np.isclose(
        np.sum(mesh.cell_volumes),
        expected_volume,
    )


def test_mesh_geometry_array_shapes():
    meshes = [
        CartesianMesh(
            bounds=((0.0, 2.0), (-1.0, 1.0)),
            cells=(4, 6),
        ),
        CylindricalMesh(
            bounds=(
                (0.0, 2.0),
                (0.0, 2.0 * np.pi),
                (0.0, 3.0),
            ),
            cells=(4, 6, 5),
        ),
        SphericalMesh(
            bounds=(
                (0.0, 2.0),
                (0.0, np.pi),
                (0.0, 2.0 * np.pi),
            ),
            cells=(4, 6, 8),
        ),
    ]

    for mesh in meshes:
        assert mesh.cell_volumes.shape == mesh.shape
        assert len(mesh.cell_centers) == mesh.ndim
        assert len(mesh.face_areas) == mesh.ndim
        assert len(mesh.face_distances) == mesh.ndim

        for axis in range(mesh.ndim):
            expected_shape = list(mesh.shape)
            expected_shape[axis] += 1
            expected_shape = tuple(expected_shape)

            assert mesh.face_areas[axis].shape == expected_shape
            assert mesh.face_distances[axis].shape == expected_shape

def test_cartesian_mesh_supports_periodic_axes():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
        periodic_axes=(True, False),
    )

    assert mesh.periodic_axes == (True, False)

def test_cartesian_mesh_axes_are_nonperiodic_by_default():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
    )

    assert mesh.periodic_axes == (False,)
