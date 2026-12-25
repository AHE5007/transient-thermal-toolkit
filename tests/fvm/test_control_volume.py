import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh, CylindricalMesh


def test_geometry_is_referenced_without_copying():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 2.0)),
        cells=(2, 3),
    )
    cv = ControlVolume(mesh)

    assert cv.mesh is mesh
    assert cv.cell_volumes is mesh.cell_volumes
    assert cv.face_areas is mesh.face_areas
    assert cv.face_distances is mesh.face_distances


def test_internal_face_slices_1d():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))

    p, n, face = cv.internal_face_slices(0)

    values = np.array([10, 20, 30, 40])

    np.testing.assert_array_equal(values[p], [10, 20, 30])
    np.testing.assert_array_equal(values[n], [20, 30, 40])
    assert cv.face_areas[0][face].shape == (3,)


def test_boundary_face_slices():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))

    lower_cell, lower_face = cv.boundary_face_slices(0, "lower")
    upper_cell, upper_face = cv.boundary_face_slices(0, "upper")

    # Kept-axis group layout: every face group keeps its own dimension as a
    # length-1 slice, so selected cells and faces match the shape of the
    # mesh with 1 on the axis.
    assert lower_cell == (slice(None, 1),)
    assert lower_face == (slice(None, 1),)
    assert upper_cell == (slice(-1, None),)
    assert upper_face == (slice(-1, None),)


def test_periodic_face_slices():
    mesh = CylindricalMesh(
        bounds=(
            (0.1, 1.0),
            (0.0, 2.0 * np.pi),
            (0.0, 1.0),
        ),
        cells=(2, 8, 3),
    )
    cv = ControlVolume(mesh)

    last_cell, first_cell, lower_face, upper_face = cv.periodic_face_slices(1)

    assert last_cell[1] == slice(-1, None)
    assert first_cell[1] == slice(None, 1)
    assert lower_face[1] == slice(None, 1)
    assert upper_face[1] == slice(-1, None)


def test_nonperiodic_axis_rejected():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))

    with pytest.raises(ValueError):
        cv.periodic_face_slices(0)


@pytest.mark.parametrize("axis", [-1, 1, 2])
def test_invalid_axis_rejected(axis):
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))

    with pytest.raises(ValueError):
        cv.internal_face_slices(axis)


def test_invalid_axis_type_rejected():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))

    with pytest.raises(TypeError):
        cv.internal_face_slices(0.5)


def test_invalid_boundary_side_rejected():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))

    with pytest.raises(ValueError):
        cv.boundary_face_slices(0, "middle")


def test_face_coordinates_are_exposed():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(4,),
    )
    cv = ControlVolume(mesh)

    assert cv.face_coordinates is mesh.face_coordinates
    np.testing.assert_allclose(
        cv.face_coordinates[0],
        [0.0, 0.25, 0.5, 0.75, 1.0],
    )


def test_cell_ids_are_cached_and_correct():
    cv = ControlVolume(
        CartesianMesh(bounds=((0.0, 1.0), (0.0, 2.0)), cells=(2, 3))
    )

    # The index array is built once and shared between calls.
    assert cv.cell_ids is cv.cell_ids
    np.testing.assert_array_equal(
        cv.cell_ids, np.arange(6).reshape(2, 3)
    )
