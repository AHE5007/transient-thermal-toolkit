"""Hand-derivable checks that every face group has one layout.

The two layout conventions that existed before the fix (boundary slices
dropped the face's own dimension while areas, distances and returned
conductances kept it as a length-1 dimension) meant values could land on
the wrong cell of a mesh with a single-cell transverse axis.  These cases
are all checkable by hand: a known area, a known distance and a known
 conductance, and an explicitly known cell distribution.
"""

import numpy as np
import pytest

from tat.boundary_conditions import (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
    assemble_boundary_inputs,
)
from tat.fvm.assembly import assemble_temperature_boundaries
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    boundary_face_conductance,
    boundary_face_heat_rate,
    cell_heat_balance,
    internal_face_conductance,
)
from tat.mesh.structured import (
    AxisymmetricMesh,
    CartesianMesh,
    CylindricalMesh,
    SphericalMesh,
)


def test_boundary_slice_shapes_on_3d_cylinder():
    cv = ControlVolume(
        CylindricalMesh(
            bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            cells=(2, 3, 2),
        )
    )

    for side, expected_slice in (("lower", slice(None, 1)), ("upper", slice(-1, None))):
        cell, face = cv.boundary_face_slices(0, side)
        assert cell[0] == expected_slice
        assert face[0] == expected_slice
        assert cell[1:] == (slice(None), slice(None))
        # the selected cells and faces are both shape (1, 3, 2): the mesh
        # shape with the radial axis of length 1
        assert cell[0] == face[0]
        assert cv.face_areas[0][face].shape == (1, 3, 2)

    # periodic seam slices also keep the axis as a length-1 slice
    last, first, lower, upper = cv.periodic_face_slices(1)
    assert last[1] == slice(-1, None)
    assert first[1] == slice(None, 1)
    assert lower[1] == slice(None, 1)
    assert upper[1] == slice(-1, None)
    assert cv.face_areas[1][lower].shape == (2, 1, 2)


def test_conductance_equals_hand_calculated_value_3d():
    # r = 2, axial cell centre, cells=(1, 2, 2): the lower radial boundary
    # face is at r = 1.0 with area = 2*pi*r_f * dz = 2*pi*1.0*0.5 = pi.
    # distance from face to the one radial cell centre: dr = 0.5.
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(1, 1, 2),
    )
    cv = ControlVolume(mesh)
    r_face = mesh.face_coordinates[0][0]
    r_centre = mesh.cell_centers[0][0]
    area = cv.face_areas[0][cv.boundary_face_slices(0, "lower")[1]]

    # area per cell of the (theta, z) face = 2*pi*r_face*dz with 1 cell
    assert np.isclose(area.ravel()[0], 2.0 * np.pi * r_face * 0.5)

    g = boundary_face_conductance(cv, 5.0, axis=0, side="lower")
    # conductance = k * area / (r_f*log(r_f/r_centre)) ... verify via the
    # documented cylinder radial law (2D radial) per the hand formula
    _r_inner, r_centre_value = r_face, r_centre
    expected = 5.0 * area / (r_face * abs(np.log(r_face / r_centre_value)))
    np.testing.assert_allclose(g, expected, rtol=1e-12)


def test_single_cell_transverse_axis_keeps_value_on_the_right_cell():
    # one radial cell, three theta cells, one z cell: the boundary group
    # has shape (1, 3, 1), one face per theta cell.  A per-theta-cell Dirichlet
    # temperature field must land on the correct theta cell.
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(1, 3, 1),
    )
    cv = ControlVolume(mesh)
    _, face = cv.boundary_face_slices(0, "lower")

    g = np.full_like(cv.face_areas[0][face], 10.0)
    temperature = np.array([[[400.0], [370.0], [340.0]]])

    matrix, rhs = assemble_temperature_boundaries(
        cv,
        boundary_conductances={(0, "lower"): g},
        boundary_temperatures={(0, "lower"): temperature},
    )

    # hand-check: rhs[i] = sum over boundary faces into cell i
    np.testing.assert_allclose(
        rhs, [10.0 * 400.0, 10.0 * 370.0, 10.0 * 340.0], atol=1e-12
    )


def test_heat_rate_1d_returns_length_1_array():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(4,)))
    temperature = np.linspace(300.0, 400.0, 4)
    rate = boundary_face_heat_rate(cv, temperature, 350.0, 15.0, axis=0, side="lower")

    assert rate.shape == (1,)


def test_heat_rate_distribution_on_1_cell_transverse_axes():
    # cells (1, 3, 1): 3 theta cells sharing one radial cell.
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(1, 3, 1),
    )
    cv = ControlVolume(mesh)

    rates = np.array([[[1.0], [2.0], [3.0]]])
    balance = cell_heat_balance(cv, boundary_heat_rates={(0, "lower"): rates})

    np.testing.assert_allclose(balance.ravel(), [1.0, 2.0, 3.0])


def test_internal_conductance_hand_value_1d():
    # two-cell slab, k = 10, face at the middle of 2 cells over [0, 1]:
    # cell centres at 1/4 and 3/4, face at 1/2, A = 1 m^2.
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(2,)))
    internal = internal_face_conductance(cv, 10.0, axis=0)
    expected = 10.0 * 1.0 / (0.25 + 0.25)   # k A / (dP + dN)
    np.testing.assert_allclose(internal, [expected], rtol=1e-12)


def test_scalar_broadcast_and_wrong_shape_rejected():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(2, 2)))

    # 0-d scalar is broadcast across the group
    matrix_a, rhs_a = assemble_temperature_boundaries(
        cv,
        boundary_conductances={(0, "lower"): 5.0},
        boundary_temperatures={(0, "lower"): 300.0},
    )
    # any other shape is rejected
    with pytest.raises(ValueError):
        assemble_temperature_boundaries(
            cv,
            boundary_conductances={(0, "lower"): np.ones(2)},
            boundary_temperatures={(0, "lower"): 300.0},
        )


def test_zero_area_face_rejects_prescribed_data_loudly():
    # solid sphere: r = 0 face (axis 0 lower) and the pole caps (axis 1)
    # are dropped to zero area by the geometry.
    cv = ControlVolume(
        SphericalMesh(
            bounds=((0.0, 1.0), (0.0, np.pi), (0.0, 2.0 * np.pi)),
            cells=(2, 1, 1),
        )
    )
    assert np.all(cv.face_areas[0][cv.boundary_face_slices(0, "lower")[1]] == 0.0)
    assert np.all(cv.face_areas[1][cv.boundary_face_slices(1, "lower")[1]] == 0.0)

    for condition in (
        PrescribedTemperature(0, "lower", 300.0),
        PrescribedTemperature(1, "lower", 300.0),
        HeatFlux(0, "lower", 1.0),
        Convection(1, "lower", 10.0, 300.0),
        Radiation(1, "lower", 0.9, 300.0),
    ):
        with pytest.raises(ValueError, match="zero"):
            assemble_boundary_inputs(cv, 15.0, [condition])

    # Insulated remains valid there
    conductances, temperatures, fluxes = assemble_boundary_inputs(
        cv, 15.0, [Insulated(0, "lower"), Insulated(1, "lower")]
    )
    assert conductances == {} and temperatures == {} and fluxes == {}


def test_boundary_group_shape_matches_returned_conductance():
    # curved meshes: boundary conductance has the face-group layout
    for mesh in (
        CylindricalMesh(bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)), cells=(2, 2, 2)),
        SphericalMesh(bounds=((1.0, 2.0), (0.4, 2.7), (0.0, 2.0 * np.pi)), cells=(2, 2, 2)),
        AxisymmetricMesh(bounds=((1.0, 2.0), (0.0, 1.0)), cells=(2, 2)),
    ):
        cv = ControlVolume(mesh)
        for axis in range(cv.ndim):
            if cv.periodic_axes[axis]:
                continue
            for side in ("lower", "upper"):
                face = cv.boundary_face_slices(axis, side)[1]
                expected = cv.face_areas[axis][face].shape
                g = boundary_face_conductance(cv, 5.0, axis=axis, side=side)
                assert g.shape == expected
