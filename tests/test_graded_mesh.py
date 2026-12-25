"""Tests for graded (non-uniform) meshes.

``face_positions`` supplies explicit face coordinates on any axis.  Geometry
(volumes, areas, face distances) and the assembled operators must still be
exact on a graded mesh, and a graded mesh must converge at second order to
the same analytical solution as a uniform mesh.
"""

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.assembly import assemble_steady_conduction_system
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import internal_face_conductance
from tat.mesh import (
    AxisymmetricMesh,
    CartesianMesh,
    CylindricalMesh,
    SphericalMesh,
)
from tat.models import ConductionProblem
from tat.properties import CallableProperty


def graded_faces(lower, upper, n, ratio=1.5):
    """Face positions whose cell widths grow linearly from lower to upper.

    The first cell is ``ratio`` times wider than the last, a mild stretch
    that keeps the local mesh quality reasonable at every resolution.
    """
    widths = np.linspace(ratio, 1.0, n)
    return lower + (upper - lower) * np.cumsum(
        np.concatenate(([0.0], widths))
    ) / widths.sum()


def slab_series(x, t, alpha, length, n_modes=200):
    value = np.zeros_like(x)
    for mode in range(1, n_modes, 2):
        value += (
            4.0
            / (mode * np.pi)
            * np.sin(mode * np.pi * x / length)
            * np.exp(-alpha * (mode * np.pi / length) ** 2 * t)
        )
    return value


# ------------------------------------------------------------ geometry


def test_uniform_face_positions_reproduce_the_uniform_mesh():
    plain = CartesianMesh(bounds=((0.0, 1.0), (0.0, 2.0)), cells=(4, 6))
    faces = tuple(
        np.linspace(lo, hi, n + 1)
        for (lo, hi), n in zip(((0.0, 1.0), (0.0, 2.0)), (4, 6))
    )
    explicit = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 2.0)), cells=(4, 6), face_positions=faces
    )

    for a, b in zip(plain.cell_centers, explicit.cell_centers):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(plain.cell_volumes, explicit.cell_volumes)
    for a, b in zip(plain.face_areas, explicit.face_areas):
        np.testing.assert_allclose(a, b)
    for a, b in zip(plain.face_distances, explicit.face_distances):
        np.testing.assert_allclose(a, b)


def test_graded_1d_geometry():
    faces = graded_faces(0.0, 1.0, 5)
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(5,), face_positions=(faces,))

    centers = 0.5 * (faces[:-1] + faces[1:])
    widths = np.diff(faces)

    np.testing.assert_allclose(mesh.face_coordinates[0], faces)
    np.testing.assert_allclose(mesh.cell_centers[0], centers)
    np.testing.assert_allclose(mesh.cell_volumes, widths)
    np.testing.assert_allclose(mesh.face_areas[0], 1.0)

    # Interior faces carry the distance between neighbouring centres;
    # boundary faces carry half the adjacent cell width.
    expected = np.concatenate(
        ([0.5 * widths[0]], centers[1:] - centers[:-1], [0.5 * widths[-1]])
    )
    np.testing.assert_allclose(mesh.face_distances[0], expected)
    assert np.isclose(np.sum(mesh.cell_volumes), 1.0)


def test_graded_2d_geometry_and_no_axis_is_graded():
    x_faces = graded_faces(0.0, 1.0, 4)
    mesh = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 2.0)),
        cells=(4, 3),
        face_positions=(x_faces, None),
    )

    dx = np.diff(x_faces)
    dy = 2.0 / 3.0

    np.testing.assert_allclose(mesh.cell_volumes, dx[:, None] * np.full((1, 3), dy))
    np.testing.assert_allclose(mesh.face_areas[0], np.full((5, 3), dy))
    np.testing.assert_allclose(
        mesh.face_areas[1], np.broadcast_to(dx[:, None], (4, 4))
    )
    np.testing.assert_allclose(mesh.face_distances[0][0, :], 0.5 * dx[0])
    np.testing.assert_allclose(mesh.face_distances[1][:, 3], 0.5 * dy)
    assert np.isclose(np.sum(mesh.cell_volumes), 2.0)


def test_graded_cylindrical_volume_is_exact():
    r_faces = graded_faces(0.01, 0.05, 4)
    mesh = CylindricalMesh(
        bounds=((0.01, 0.05), (0.0, 2.0 * np.pi), (0.0, 0.2)),
        cells=(4, 8, 3),
        face_positions=(r_faces, None, None),
    )

    expected = np.pi * (0.05**2 - 0.01**2) * 0.2
    assert np.isclose(np.sum(mesh.cell_volumes), expected)
    np.testing.assert_allclose(mesh.face_coordinates[0], r_faces)


def test_graded_spherical_volume_is_exact():
    r_faces = graded_faces(0.2, 0.5, 5)
    mesh = SphericalMesh(
        bounds=((0.2, 0.5), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(5, 4, 6),
        face_positions=(r_faces, None, None),
    )

    expected = 4.0 / 3.0 * np.pi * (0.5**3 - 0.2**3)
    assert np.isclose(np.sum(mesh.cell_volumes), expected)


def test_graded_axisymmetric_volume_is_exact():
    r_faces = graded_faces(0.01, 0.05, 6)
    mesh = AxisymmetricMesh(
        bounds=((0.01, 0.05), (0.0, 0.4)),
        cells=(6, 3),
        face_positions=(r_faces, None),
    )

    expected = 0.5 * (0.05**2 - 0.01**2) * 0.4  # per radian
    assert np.isclose(np.sum(mesh.cell_volumes), expected)


# ------------------------------------------------------------ validation


@pytest.mark.parametrize(
    "face_positions, message",
    [
        ((np.array([0.0, 0.5]),), "3 values"),
        ((np.array([0.0, 0.5, 0.5]),), "strictly increasing"),
        ((np.array([0.0, 0.5, 1.1]),), "must start at"),
        ((np.array([0.1, 0.5, 1.0]),), "must start at"),
        ((np.array([0.0, np.nan, 1.0]),), "finite"),
        ((np.array([[0.0, 0.5, 1.0]]),), "one-dimensional"),
    ],
)
def test_invalid_face_positions_are_rejected(face_positions, message):
    with pytest.raises(ValueError, match=message):
        CartesianMesh(
            bounds=((0.0, 1.0),), cells=(2,), face_positions=face_positions
        )


def test_face_positions_must_match_axis_count():
    with pytest.raises(ValueError, match="one entry per axis"):
        CartesianMesh(
            bounds=((0.0, 1.0), (0.0, 1.0)), cells=(2, 2),
            face_positions=(np.array([0.0, 0.5, 1.0]),),
        )


def test_face_positions_must_be_a_sequence():
    with pytest.raises(ValueError, match="sequence"):
        CartesianMesh(bounds=((0.0, 1.0),), cells=(2,), face_positions=3.0)


# ------------------------------------------------------------ numerics


def test_graded_conductance_matches_two_point_resistance():
    faces = graded_faces(0.0, 1.0, 4)
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(4,), face_positions=(faces,))
    cv = ControlVolume(mesh)

    k = 12.0
    conductance = internal_face_conductance(cv, k, 0)
    centers = cv.mesh.cell_centers[0]
    expected = k / (centers[1:] - centers[:-1])

    np.testing.assert_allclose(conductance, expected)


def test_graded_steady_slab_matches_linear_profile():
    faces = graded_faces(0.0, 0.1, 12)
    mesh = CartesianMesh(bounds=((0.0, 0.1),), cells=(12,), face_positions=(faces,))
    cv = ControlVolume(mesh)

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

    temperature = problem.solve_steady()
    expected = 400.0 - 1000.0 * mesh.cell_centers[0]
    np.testing.assert_allclose(temperature, expected, atol=1e-10)


def test_graded_steady_operator_is_conservative():
    faces = graded_faces(0.0, 1.0, 5)
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(5,), face_positions=(faces,))
    cv = ControlVolume(mesh)

    matrix, _ = assemble_steady_conduction_system(
        cv,
        internal_conductances={0: internal_face_conductance(cv, 10.0, 0)},
    )
    # A constant temperature must be a null vector of the conduction operator.
    np.testing.assert_allclose(matrix @ np.ones(5), 0.0, atol=1e-12)


def test_graded_transient_slab_converges_at_second_order():
    length = 0.1
    conductivity = 15.0
    density = 7800.0
    specific_heat = 500.0
    alpha = conductivity / (density * specific_heat)
    initial = 300.0
    boundary = 400.0
    final_time = 20.0
    dt = 0.02

    errors = []

    for n in (10, 20, 40):
        faces = graded_faces(0.0, length, n)
        mesh = CartesianMesh(
            bounds=((0.0, length),), cells=(n,), face_positions=(faces,)
        )
        cv = ControlVolume(mesh)

        problem = ConductionProblem(
            cv,
            conductivity=conductivity,
            density=density,
            specific_heat=specific_heat,
            boundary_conditions=[
                PrescribedTemperature(0, "lower", boundary),
                PrescribedTemperature(0, "upper", boundary),
            ],
        )
        result = problem.solve(
            dt=dt, n_steps=int(round(final_time / dt)),
            initial_temperature=initial, theta=0.5,
        )

        analytic = boundary - (boundary - initial) * slab_series(
            mesh.cell_centers[0], final_time, alpha, length
        )
        errors.append(float(np.max(np.abs(result.final_temperature - analytic))))

    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.mean(orders) > 1.9, (errors, orders)


def test_graded_conductance_uses_the_exact_face_to_centre_distances():
    # The two-point resistance splits the centre-to-centre distance at the
    # face, not in the middle.  With k_p != k_n the distinction matters.
    faces = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(4,), face_positions=(faces,))
    cv = ControlVolume(mesh)

    k = np.array([1.0, 2.0, 4.0, 8.0])
    conductance = internal_face_conductance(cv, k, 0)

    centers = mesh.cell_centers[0]
    expected = 1.0 / (
        (faces[1:-1] - centers[:-1]) / k[:-1]
        + (centers[1:] - faces[1:-1]) / k[1:]
    )

    np.testing.assert_allclose(conductance, expected)


def test_graded_interface_problem_is_exact():
    # Steady slab, discontinuous conductivity aligned with a face, graded
    # mesh on both sides.  The exact solution is piecewise linear and the
    # two-point discretisation must reproduce it to machine precision.
    n = 40
    left = graded_faces(0.0, 0.5, n // 2)
    right = graded_faces(0.5, 1.0, n // 2)
    faces = np.concatenate([left[:-1], right])
    assert np.isclose(faces[n // 2], 0.5)

    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(n,), face_positions=(faces,))
    cv = ControlVolume(mesh)
    x = mesh.cell_centers[0]

    problem = ConductionProblem(
        cv,
        conductivity=np.where(x < 0.5, 1.0, 10.0),
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    temperature = problem.solve_steady()

    flux = 100.0 / (0.5 / 1.0 + 0.5 / 10.0)
    exact = np.where(x < 0.5, 400.0 - flux * x, 300.0 + flux * (1.0 - x) / 10.0)

    np.testing.assert_allclose(temperature, exact, atol=1e-9)


def test_graded_mesh_with_k_of_t_keeps_the_exact_steady_flux():
    # On a graded mesh with k(T) the conductivity differs across every
    # internal face, so this pins the exact two-point weighting for a
    # nonlinear problem as well.
    length = 0.1
    faces = graded_faces(0.0, length, 20, ratio=2.0)
    mesh = CartesianMesh(
        bounds=((0.0, length),), cells=(20,), face_positions=(faces,)
    )
    cv = ControlVolume(mesh)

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
    centers = mesh.cell_centers[0]

    # The face flux is computed from the exact per-side distances; with the
    # correct conductances it must equal the analytic (1/L) * integral k dT.
    faces_x = mesh.face_coordinates[0]
    d_pf = faces_x[1:-1] - centers[:-1]
    d_fn = centers[1:] - faces_x[1:-1]
    flux = (temperature[:-1] - temperature[1:]) / (
        d_pf / k(temperature[:-1]) + d_fn / k(temperature[1:])
    )
    exact_flux = (15.0 * 100.0 + 0.25 * 100.0**2) / length

    np.testing.assert_allclose(flux, exact_flux, rtol=1e-8)
