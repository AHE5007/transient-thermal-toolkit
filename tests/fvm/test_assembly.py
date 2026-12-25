from types import SimpleNamespace

import numpy as np
import pytest

from tat.fvm.assembly import (
    assemble_heat_flux_boundaries,
    assemble_heat_generation,
    assemble_internal_conduction,
    assemble_periodic_conduction,
    assemble_steady_conduction_system,
    assemble_temperature_boundaries,
    assemble_transient_conduction_system,
    cell_thermal_capacitance,
    cell_transient_coefficient,
    cell_transient_source,
)
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import internal_face_conductance
from tat.mesh.structured import CartesianMesh, CylindricalMesh, SphericalMesh
from tat.solvers import solve_sparse_direct


def test_internal_conduction_1d():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
    )
    cv = ControlVolume(mesh)

    matrix = assemble_internal_conduction(
        cv,
        {0: np.array([2.0, 3.0])},
    )

    expected = np.array(
        [
            [2.0, -2.0, 0.0],
            [-2.0, 5.0, -3.0],
            [0.0, -3.0, 3.0],
        ]
    )

    np.testing.assert_allclose(matrix.toarray(), expected)


def test_internal_conduction_matrix_is_symmetric():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0), (0.0, 3.0)),
        cells=(2, 3),
    )
    cv = ControlVolume(mesh)

    conductances = {
        0: np.full(cv.face_areas[0][1:-1, :].shape, 2.0),
        1: np.full(cv.face_areas[1][:, 1:-1].shape, 3.0),
    }

    matrix = assemble_internal_conduction(cv, conductances)

    np.testing.assert_allclose(
        matrix.toarray(),
        matrix.toarray().T,
    )

    np.testing.assert_allclose(
        matrix @ np.ones(np.prod(cv.shape)),
        0.0,
        atol=1e-12,
    )


def test_internal_conduction_rejects_negative_conductance():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError):
        assemble_internal_conduction(
            cv,
            {0: np.array([-1.0])},
        )


def test_temperature_boundary_assembly_1d():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    matrix, rhs = assemble_temperature_boundaries(
        cv,
        boundary_conductances={
            (0, "lower"): np.array(4.0),
            (0, "upper"): np.array(2.0),
        },
        boundary_temperatures={
            (0, "lower"): np.array(400.0),
            (0, "upper"): np.array(300.0),
        },
    )

    expected_matrix = np.diag([4.0, 2.0])
    expected_rhs = np.array([1600.0, 600.0])

    np.testing.assert_allclose(matrix.toarray(), expected_matrix)
    np.testing.assert_allclose(rhs, expected_rhs)


def test_temperature_boundary_rejects_negative_conductance():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError):
        assemble_temperature_boundaries(
            cv,
            {(0, "lower"): np.array(-1.0)},
            {(0, "lower"): np.array(300.0)},
        )


def test_heat_flux_boundary_assembly_1d():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    rhs = assemble_heat_flux_boundaries(
        cv,
        {
            (0, "lower"): np.array(10.0),
            (0, "upper"): np.array(-5.0),
        },
    )

    np.testing.assert_allclose(rhs, [10.0, -5.0])


def test_heat_flux_boundary_assembly_2d():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0), (0.0, 3.0)),
        cells=(2, 3),
    )
    cv = ControlVolume(mesh)

    rhs = assemble_heat_flux_boundaries(
        cv,
        {(0, "lower"): np.full((1, 3), 4.0)},
    )

    expected = np.zeros(cv.shape)
    expected[0, :] = 4.0 * cv.face_areas[0][0, :]

    np.testing.assert_allclose(rhs.reshape(cv.shape), expected)


def test_uniform_heat_generation_1d():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    rhs = assemble_heat_generation(cv, 5.0)

    np.testing.assert_allclose(rhs, [5.0, 5.0])


def test_nonuniform_heat_generation_2d():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0), (0.0, 3.0)),
        cells=(2, 3),
    )
    cv = ControlVolume(mesh)

    generation = np.arange(1.0, 7.0).reshape(cv.shape)
    rhs = assemble_heat_generation(cv, generation)

    np.testing.assert_allclose(
        rhs,
        (generation * cv.cell_volumes).ravel(),
    )


def test_heat_generation_rejects_invalid_shape():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError):
        assemble_heat_generation(cv, np.ones(3))


def test_periodic_conduction_assembly():
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(1, 3, 1),
    )
    cv = ControlVolume(mesh)

    matrix = assemble_periodic_conduction(
        cv,
        {1: np.array([[[4.0]]])},
    )

    expected = np.array(
        [
            [4.0, 0.0, -4.0],
            [0.0, 0.0, 0.0],
            [-4.0, 0.0, 4.0],
        ]
    )

    np.testing.assert_allclose(matrix.toarray(), expected)


def test_periodic_assembly_rejects_nonperiodic_axis():
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(1, 3, 1),
    )
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError):
        assemble_periodic_conduction(
            cv,
            {0: np.array([[1.0]])},
        )


def test_combined_steady_conduction_assembly():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        internal_conductances={0: np.array([3.0])},
        boundary_conductances={
            (0, "lower"): np.array(2.0),
            (0, "upper"): np.array(4.0),
        },
        boundary_temperatures={
            (0, "lower"): np.array(400.0),
            (0, "upper"): np.array(300.0),
        },
        inward_heat_fluxes={
            (0, "lower"): np.array(5.0),
            (0, "upper"): np.array(-2.0),
        },
        volumetric_heat_generation=10.0,
    )

    expected_matrix = np.array(
        [
            [5.0, -3.0],
            [-3.0, 7.0],
        ]
    )

    expected_rhs = np.array([815.0, 1208.0])

    np.testing.assert_allclose(matrix.toarray(), expected_matrix)
    np.testing.assert_allclose(rhs, expected_rhs)


def test_empty_steady_conduction_assembly():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    matrix, rhs = assemble_steady_conduction_system(cv)

    assert matrix.shape == (2, 2)
    assert matrix.nnz == 0
    np.testing.assert_allclose(rhs, [0.0, 0.0])


def test_combined_conduction_matrix_symmetry_and_conservation():
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(2, 4, 1),
    )
    cv = ControlVolume(mesh)

    internal = {
        axis: np.full(
            cv.face_areas[axis][cv.internal_face_slices(axis)[2]].shape,
            2.0,
        )
        for axis in range(cv.ndim)
        if cv.face_areas[axis][cv.internal_face_slices(axis)[2]].size
    }

    periodic = {1: np.full((2, 1, 1), 3.0)}

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        internal_conductances=internal,
        periodic_conductances=periodic,
    )

    dense = matrix.toarray()

    np.testing.assert_allclose(dense, dense.T, atol=1e-12)
    np.testing.assert_allclose(
        matrix @ np.ones(np.prod(cv.shape)),
        0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(rhs, 0.0, atol=1e-12)


def test_analytical_1d_steady_conduction():
    length = 1.0
    area = 1.0
    k = 10.0
    t_left = 400.0
    t_right = 300.0
    n_cells = 5

    mesh = CartesianMesh(
        bounds=((0.0, length),),
        cells=(n_cells,),
    )
    cv = ControlVolume(mesh)

    internal_g = np.full(n_cells - 1, k * area / (length / n_cells))
    boundary_g = {
        (0, "lower"): np.array(k * area / (length / (2 * n_cells))),
        (0, "upper"): np.array(k * area / (length / (2 * n_cells))),
    }

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        internal_conductances={0: internal_g},
        boundary_conductances=boundary_g,
        boundary_temperatures={
            (0, "lower"): np.array(t_left),
            (0, "upper"): np.array(t_right),
        },
    )

    result = solve_sparse_direct(matrix, rhs)
    temperature = result.solution

    expected = np.linspace(
        t_left - (t_left - t_right) / (2 * n_cells),
        t_right + (t_left - t_right) / (2 * n_cells),
        n_cells,
    )

    np.testing.assert_allclose(temperature, expected, rtol=1e-12)
    assert result.relative_residual < 1e-12


def test_analytical_cylindrical_radial_conduction():
    k = 10.0
    r_inner = 1.0
    r_outer = 3.0
    t_inner = 400.0
    t_outer = 300.0

    mesh = CylindricalMesh(
        bounds=((r_inner, r_outer), (0.0, 1.0), (0.0, 1.0)),
        cells=(4, 1, 1),
    )
    cv = ControlVolume(mesh)

    r = mesh.cell_centers[0]

    temperature_expected = t_inner + (t_outer - t_inner) * np.log(r / r_inner) / np.log(
        r_outer / r_inner
    )

    internal_g = internal_face_conductance(cv, k, axis=0)

    lower_g = k / np.log(r[0] / r_inner)
    upper_g = k / np.log(r_outer / r[-1])

    _, lower_face = cv.boundary_face_slices(0, "lower")
    _, upper_face = cv.boundary_face_slices(0, "upper")

    lower_shape = cv.face_areas[0][lower_face].shape
    upper_shape = cv.face_areas[0][upper_face].shape

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        internal_conductances={0: internal_g},
        boundary_conductances={
            (0, "lower"): np.full(lower_shape, lower_g),
            (0, "upper"): np.full(upper_shape, upper_g),
        },
        boundary_temperatures={
            (0, "lower"): np.full(lower_shape, t_inner),
            (0, "upper"): np.full(upper_shape, t_outer),
        },
    )

    result = solve_sparse_direct(matrix, rhs)
    temperature = result.solution.reshape(cv.shape)

    assert result.relative_residual < 1e-12

    np.testing.assert_allclose(
        temperature[:, 0, 0],
        temperature_expected,
        rtol=1e-12,
    )


def test_analytical_spherical_radial_conduction():
    k = 10.0
    r_inner = 1.0
    r_outer = 3.0
    t_inner = 400.0
    t_outer = 300.0

    mesh = SphericalMesh(
        bounds=((r_inner, r_outer), (0.4, 1.2), (0.0, 0.7)),
        cells=(4, 1, 1),
    )
    cv = ControlVolume(mesh)

    r = mesh.cell_centers[0]

    temperature_expected = t_inner + (t_outer - t_inner) * (1.0 / r_inner - 1.0 / r) / (
        1.0 / r_inner - 1.0 / r_outer
    )

    internal_g = internal_face_conductance(cv, k, axis=0)

    delta_omega = 0.7 * (np.cos(0.4) - np.cos(1.2))

    lower_g = k * delta_omega / (1.0 / r_inner - 1.0 / r[0])
    upper_g = k * delta_omega / (1.0 / r[-1] - 1.0 / r_outer)

    _, lower_face = cv.boundary_face_slices(0, "lower")
    _, upper_face = cv.boundary_face_slices(0, "upper")

    lower_shape = cv.face_areas[0][lower_face].shape
    upper_shape = cv.face_areas[0][upper_face].shape

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        internal_conductances={0: internal_g},
        boundary_conductances={
            (0, "lower"): np.full(lower_shape, lower_g),
            (0, "upper"): np.full(upper_shape, upper_g),
        },
        boundary_temperatures={
            (0, "lower"): np.full(lower_shape, t_inner),
            (0, "upper"): np.full(upper_shape, t_outer),
        },
    )

    result = solve_sparse_direct(matrix, rhs)
    temperature = result.solution.reshape(cv.shape)

    assert result.relative_residual < 1e-12

    np.testing.assert_allclose(
        temperature[:, 0, 0],
        temperature_expected,
        rtol=1e-12,
    )


def test_periodic_connections_in_steady_system():
    mesh = CylindricalMesh(
        bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(1, 4, 1),
    )
    cv = ControlVolume(mesh)

    periodic_g = np.array([[[3.0]]])

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        periodic_conductances={1: periodic_g},
    )

    dense = matrix.toarray()

    # Flattened cell ordering: first and last angular cells.
    assert dense[0, 3] == pytest.approx(-3.0)
    assert dense[3, 0] == pytest.approx(-3.0)
    assert dense[0, 0] == pytest.approx(3.0)
    assert dense[3, 3] == pytest.approx(3.0)

    np.testing.assert_allclose(rhs, 0.0)
    np.testing.assert_allclose(
        matrix @ np.ones(4),
        0.0,
        atol=1e-12,
    )


def test_zero_internal_conductance():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(3,),
    )
    cv = ControlVolume(mesh)

    matrix, rhs = assemble_steady_conduction_system(
        cv,
        internal_conductances={0: np.array([2.0, 0.0])},
    )

    expected = np.array(
        [
            [2.0, -2.0, 0.0],
            [-2.0, 2.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    np.testing.assert_allclose(matrix.toarray(), expected)
    np.testing.assert_allclose(rhs, 0.0)


def test_zero_area_radial_boundary_conductance():
    mesh = SphericalMesh(
        bounds=((0.0, 1.0), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(2, 2, 2),
    )
    cv = ControlVolume(mesh)

    from tat.fvm.face_flux import boundary_face_conductance

    conductance = boundary_face_conductance(cv, 10.0, axis=0, side="lower")

    np.testing.assert_allclose(conductance, 0.0)
    assert np.all(np.isfinite(conductance))


@pytest.fixture
def cv():
    return SimpleNamespace(
        shape=(2, 3),
        cell_volumes=np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]),
    )


def test_thermal_capacitance_uniform_properties(cv):
    rho = 1000.0
    cp = 4180.0

    result = cell_thermal_capacitance(cv, rho, cp)

    expected = rho * cp * cv.cell_volumes

    np.testing.assert_allclose(result, expected)
    assert result.shape == cv.shape


def test_thermal_capacitance_variable_density(cv):
    rho = np.array([
        [800.0, 900.0, 1000.0],
        [1100.0, 1200.0, 1300.0],
    ])

    cp = 1000.0

    result = cell_thermal_capacitance(cv, rho, cp)

    expected = rho * cp * cv.cell_volumes

    np.testing.assert_allclose(result, expected)


def test_thermal_capacitance_variable_specific_heat(cv):
    rho = 1000.0

    cp = np.array([
        [1000.0, 1100.0, 1200.0],
        [1300.0, 1400.0, 1500.0],
    ])

    result = cell_thermal_capacitance(cv, rho, cp)

    expected = rho * cp * cv.cell_volumes

    np.testing.assert_allclose(result, expected)


def test_thermal_capacitance_both_properties_variable(cv):
    rho = np.full(cv.shape, 1000.0)
    cp = np.full(cv.shape, 2000.0)

    result = cell_thermal_capacitance(cv, rho, cp)

    expected = rho * cp * cv.cell_volumes

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("density", [0.0, -1.0, np.nan, np.inf])
def test_thermal_capacitance_rejects_invalid_density(cv, density):
    with pytest.raises(ValueError):
        cell_thermal_capacitance(cv, density, 1000.0)


@pytest.mark.parametrize("specific_heat", [0.0, -1.0, np.nan, np.inf])
def test_thermal_capacitance_rejects_invalid_specific_heat(
    cv, specific_heat
):
    with pytest.raises(ValueError):
        cell_thermal_capacitance(cv, 1000.0, specific_heat)


def test_thermal_capacitance_rejects_wrong_density_shape(cv):
    with pytest.raises(ValueError):
        cell_thermal_capacitance(cv, np.ones((2, 2)), 1000.0)


def test_thermal_capacitance_rejects_wrong_specific_heat_shape(cv):
    with pytest.raises(ValueError):
        cell_thermal_capacitance(cv, 1000.0, np.ones((3, 2)))


def test_thermal_capacitance_conservation(cv):
    rho = 1000.0
    cp = 2000.0

    result = cell_thermal_capacitance(cv, rho, cp)

    expected_total = rho * cp * np.sum(cv.cell_volumes)

    assert np.sum(result) == pytest.approx(expected_total)


def test_thermal_capacitance_rejects_invalid_cell_volumes():
    invalid_cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, np.nan]),
    )

    with pytest.raises(ValueError):
        cell_thermal_capacitance(invalid_cv, 1000.0, 1000.0)

def test_transient_coefficient_uniform_properties(cv):
    rho = 1000.0
    cp = 4180.0
    dt = 2.0

    result = cell_transient_coefficient(cv, rho, cp, dt)

    expected = rho * cp * cv.cell_volumes / dt

    np.testing.assert_allclose(result, expected)
    assert result.shape == cv.shape


def test_transient_coefficient_variable_properties(cv):
    rho = np.array([
        [800.0, 900.0, 1000.0],
        [1100.0, 1200.0, 1300.0],
    ])

    cp = np.array([
        [1000.0, 1100.0, 1200.0],
        [1300.0, 1400.0, 1500.0],
    ])

    dt = 0.5

    result = cell_transient_coefficient(cv, rho, cp, dt)

    expected = rho * cp * cv.cell_volumes / dt

    np.testing.assert_allclose(result, expected)


def test_transient_coefficient_consistency(cv):
    rho = 1000.0
    cp = 2000.0
    dt = 4.0

    capacitance = cell_thermal_capacitance(cv, rho, cp)

    coefficient = cell_transient_coefficient(
        cv, rho, cp, dt
    )

    np.testing.assert_allclose(
        coefficient * dt, capacitance
    )


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_transient_coefficient_rejects_invalid_dt(cv, dt):
    with pytest.raises(ValueError):
        cell_transient_coefficient(
            cv, 1000.0, 1000.0, dt
        )

def test_transient_source_uniform_properties(cv):
    rho = 1000.0
    cp = 2000.0
    dt = 2.0
    old_temperature = np.full(cv.shape, 300.0)

    result = cell_transient_source(
        cv, rho, cp, dt, old_temperature
    )

    expected = rho * cp * cv.cell_volumes * old_temperature / dt

    np.testing.assert_allclose(result, expected)
    assert result.shape == cv.shape


def test_transient_source_nonuniform_temperature(cv):
    old_temperature = np.array([
        [300.0, 310.0, 320.0],
        [330.0, 340.0, 350.0],
    ])

    result = cell_transient_source(
        cv, 1000.0, 2000.0, 2.0, old_temperature
    )

    expected = (
        1000.0 * 2000.0 * cv.cell_volumes
        * old_temperature / 2.0
    )

    np.testing.assert_allclose(result, expected)


def test_transient_source_nonuniform_properties(cv):
    rho = np.array([
        [800.0, 900.0, 1000.0],
        [1100.0, 1200.0, 1300.0],
    ])

    cp = np.array([
        [1000.0, 1100.0, 1200.0],
        [1300.0, 1400.0, 1500.0],
    ])

    old_temperature = np.full(cv.shape, 300.0)

    result = cell_transient_source(
        cv, rho, cp, 1.5, old_temperature
    )

    expected = rho * cp * cv.cell_volumes * old_temperature / 1.5

    np.testing.assert_allclose(result, expected)


def test_transient_source_accepts_scalar_temperature(cv):
    result = cell_transient_source(
        cv, 1000.0, 2000.0, 2.0,
        np.asarray(300.0) * np.ones(cv.shape)
    )

    assert result.shape == cv.shape


def test_transient_source_rejects_wrong_temperature_shape(cv):
    with pytest.raises(ValueError):
        cell_transient_source(
            cv, 1000.0, 2000.0, 2.0,
            np.ones((2, 2))
        )


@pytest.mark.parametrize(
    "temperature",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_transient_source_rejects_nonfinite_temperature(
    cv, temperature
):
    old_temperature = np.full(cv.shape, 300.0)
    old_temperature[0, 0] = temperature

    with pytest.raises(ValueError):
        cell_transient_source(
            cv, 1000.0, 2000.0, 2.0, old_temperature
        )


def test_transient_source_consistency(cv):
    old_temperature = np.full(cv.shape, 300.0)

    coefficient = cell_transient_coefficient(
        cv, 1000.0, 2000.0, 2.0
    )

    source = cell_transient_source(
        cv, 1000.0, 2000.0, 2.0, old_temperature
    )

    np.testing.assert_allclose(
        source, coefficient * old_temperature
    )

def test_transient_assembly_storage_only():
    cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, 2.0]),
    )

    rho = 1000.0
    cp = 2000.0
    dt = 2.0
    old_temperature = np.array([300.0, 400.0])

    matrix, rhs = assemble_transient_conduction_system(
        cv, rho, cp, dt, old_temperature
    )

    expected_coefficient = rho * cp * cv.cell_volumes / dt

    np.testing.assert_allclose(
        matrix.toarray(),
        np.diag(expected_coefficient),
    )

    np.testing.assert_allclose(
        rhs,
        expected_coefficient * old_temperature,
    )


def test_transient_assembly_adds_to_steady_system():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    internal = {0: np.array([2.0])}

    steady_matrix, steady_rhs = assemble_steady_conduction_system(
        cv, internal_conductances=internal
    )

    rho = 1000.0
    cp = 2000.0
    dt = 2.0
    old_temperature = np.array([300.0, 400.0])

    matrix, rhs = assemble_transient_conduction_system(
        cv, rho, cp, dt, old_temperature, internal_conductances=internal
    )

    coefficient = rho * cp * cv.cell_volumes / dt

    expected_matrix = steady_matrix.toarray() + np.diag(coefficient)
    expected_rhs = steady_rhs + coefficient * old_temperature

    np.testing.assert_allclose(matrix.toarray(), expected_matrix)
    np.testing.assert_allclose(rhs, expected_rhs)

def test_transient_assembly_matrix_is_symmetric():
    cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, 2.0]),
    )

    matrix, _ = assemble_transient_conduction_system(
        cv,
        1000.0,
        2000.0,
        1.0,
        np.array([300.0, 400.0]),
    )

    np.testing.assert_allclose(
        matrix.toarray(),
        matrix.toarray().T,
    )


def test_transient_assembly_positive_diagonal():
    cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, 2.0]),
    )

    matrix, _ = assemble_transient_conduction_system(
        cv,
        1000.0,
        2000.0,
        1.0,
        np.array([300.0, 400.0]),
    )

    assert np.all(matrix.diagonal() > 0.0)


def test_transient_assembly_preserves_old_temperature_source():
    cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, 2.0]),
    )

    old_temperature = np.array([300.0, 400.0])

    _, rhs = assemble_transient_conduction_system(
        cv, 1000.0, 2000.0, 2.0, old_temperature
    )

    expected = (
        1000.0 * 2000.0 * cv.cell_volumes
        * old_temperature / 2.0
    )

    np.testing.assert_allclose(rhs, expected)


def test_transient_assembly_rejects_invalid_dt():
    cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, 2.0]),
    )

    with pytest.raises(ValueError):
        assemble_transient_conduction_system(
            cv, 1000.0, 2000.0, 0.0,
            np.array([300.0, 400.0]),
        )


def test_transient_assembly_rejects_invalid_temperature_shape():
    cv = SimpleNamespace(
        shape=(2,),
        cell_volumes=np.array([1.0, 2.0]),
    )

    with pytest.raises(ValueError):
        assemble_transient_conduction_system(
            cv, 1000.0, 2000.0, 1.0,
            np.array([300.0, 400.0, 500.0]),
        )

def test_transient_assembly_conserves_internal_energy():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
    )
    cv = ControlVolume(mesh)

    density = 1000.0
    specific_heat = 2000.0
    dt = 0.5

    old_temperature = np.array([400.0, 300.0, 350.0])

    internal_conductances = {
        0: np.array([2.0, 3.0]),
    }

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        internal_conductances=internal_conductances,
    )

    result = solve_sparse_direct(matrix, rhs)
    new_temperature = result.solution.reshape(cv.shape)

    capacitance = (
        density * specific_heat * cv.cell_volumes
    )

    energy_change = np.sum(
        capacitance * (new_temperature - old_temperature)
    )

    assert result.relative_residual < 1e-12

    assert abs(energy_change) < 1e-8

    assert np.max(np.abs(new_temperature - old_temperature)) > 1e-6

def test_transient_assembly_conserves_energy_with_temperature_boundaries():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    density = 1.0
    specific_heat = 1.0
    dt = 0.5

    old_temperature = np.array([350.0, 350.0])

    internal_conductances = {
        0: np.array([3.0]),
    }

    boundary_conductances = {
        (0, "lower"): np.array(2.0),
        (0, "upper"): np.array(4.0),
    }

    boundary_temperatures = {
        (0, "lower"): np.array(400.0),
        (0, "upper"): np.array(300.0),
    }

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
    )

    result = solve_sparse_direct(matrix, rhs)
    new_temperature = result.solution.reshape(cv.shape)

    capacitance = (
        density * specific_heat * cv.cell_volumes
    )

    energy_change = np.sum(
        capacitance * (new_temperature - old_temperature)
    )

    boundary_energy = dt * (
        2.0 * (400.0 - new_temperature[0])
        + 4.0 * (300.0 - new_temperature[-1])
    )

    assert result.relative_residual < 1e-12

    assert energy_change == pytest.approx(
        boundary_energy,
        rel=1e-10,
        abs=1e-10,
    )

    assert abs(boundary_energy) > 1.0

    assert np.max(
        np.abs(new_temperature - old_temperature)
    ) > 1e-6

def test_transient_assembly_conserves_energy_with_heat_flux_boundaries():
    mesh = CartesianMesh(bounds=((0.0, 2.0),), cells=(2,))
    cv = ControlVolume(mesh)

    density = 1.0
    specific_heat = 1.0
    dt = 0.5
    old_temperature = np.array([350.0, 300.0])

    internal_conductances = {
        0: np.array([3.0]),
    }

    inward_heat_fluxes = {
        (0, "lower"): np.array(100.0),
        (0, "upper"): np.array(50.0),
    }

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        internal_conductances=internal_conductances,
        inward_heat_fluxes=inward_heat_fluxes,
    )

    result = solve_sparse_direct(matrix, rhs)
    new_temperature = result.solution.reshape(cv.shape)

    capacitance = density * specific_heat * cv.cell_volumes
    energy_change = np.sum(
        capacitance * (new_temperature - old_temperature)
    )

    _, lower_face = cv.boundary_face_slices(0, "lower")
    _, upper_face = cv.boundary_face_slices(0, "upper")

    boundary_energy = dt * (
        100.0 * np.sum(cv.face_areas[0][lower_face])
        + 50.0 * np.sum(cv.face_areas[0][upper_face])
    )

    assert result.relative_residual < 1e-12
    assert energy_change == pytest.approx(
        boundary_energy, rel=1e-10, abs=1e-10
    )
    assert boundary_energy > 0.0
    assert np.max(np.abs(new_temperature - old_temperature)) > 1e-6

def test_transient_assembly_conserves_energy_with_volumetric_generation():
    mesh = CartesianMesh(bounds=((0.0, 2.0),), cells=(2,))
    cv = ControlVolume(mesh)

    density = 1.0
    specific_heat = 1.0
    dt = 0.5

    old_temperature = np.array([300.0, 300.0])
    volumetric_heat_generation = np.array([100.0, 200.0])

    internal_conductances = {
        0: np.array([3.0]),
    }

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        internal_conductances=internal_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
    )

    result = solve_sparse_direct(matrix, rhs)
    new_temperature = result.solution.reshape(cv.shape)

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (new_temperature - old_temperature)
    )

    generated_energy = dt * np.sum(
        volumetric_heat_generation * cv.cell_volumes
    )

    assert result.relative_residual < 1e-12
    assert energy_change == pytest.approx(
        generated_energy, rel=1e-10, abs=1e-10
    )
    assert generated_energy > 0.0
    assert np.max(np.abs(new_temperature - old_temperature)) > 1e-6

def test_transient_assembly_conserves_energy_with_periodic_conduction():
    mesh = CartesianMesh(
    bounds=((0.0, 3.0),),
    cells=(3,),
    periodic_axes=(True,),
)
    cv = ControlVolume(mesh)

    density = 1.0
    specific_heat = 1.0
    dt = 0.5

    old_temperature = np.array([400.0, 300.0, 350.0])

    internal_conductances = {
        0: np.array([2.0, 3.0]),
    }

    periodic_conductances = {
        0: np.array(4.0),
    }

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        internal_conductances=internal_conductances,
        periodic_conductances=periodic_conductances,
    )

    result = solve_sparse_direct(matrix, rhs)
    new_temperature = result.solution.reshape(cv.shape)

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (new_temperature - old_temperature)
    )

    assert result.relative_residual < 1e-12
    assert energy_change == pytest.approx(0.0, abs=1e-10)
    assert np.max(np.abs(new_temperature - old_temperature)) > 1e-6

def test_transient_assembly_matches_backward_euler_solution():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    density = 2.0
    specific_heat = 3.0
    dt = 0.5

    old_temperature = np.array([400.0])

    conductance = 4.0
    ambient_temperature = 300.0

    boundary_conductances = {
        (0, "lower"): np.array(conductance),
    }

    boundary_temperatures = {
        (0, "lower"): np.array(ambient_temperature),
    }

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
    )

    result = solve_sparse_direct(matrix, rhs)

    capacitance = density * specific_heat * cv.cell_volumes[0]

    expected_temperature = (
        capacitance * old_temperature[0]
        + dt * conductance * ambient_temperature
    ) / (capacitance + dt * conductance)

    assert result.relative_residual < 1e-12
    assert result.solution[0] == pytest.approx(
        expected_temperature, rel=1e-12
    )


def test_steady_conduction_diagonal_matches_the_assembled_diagonal():
    from tat.fvm.assembly import steady_conduction_diagonal
    from tat.models import internal_conductances, periodic_conductances

    cv = ControlVolume(
        CartesianMesh(
            bounds=((0.0, 1.0), (0.0, 2.0)),
            cells=(6, 4),
            periodic_axes=(True, False),
        )
    )
    internal = internal_conductances(cv, 15.0)
    periodic = periodic_conductances(cv, 15.0)
    conductances = {
        (1, "lower"): np.full((6, 1), 30.0),
        (1, "upper"): np.full((6, 1), 45.0),
    }
    temperatures = {
        (1, "lower"): np.full((6, 1), 400.0),
        (1, "upper"): np.full((6, 1), 300.0),
    }

    matrix, _ = assemble_steady_conduction_system(
        cv,
        internal_conductances=internal,
        boundary_conductances=conductances,
        boundary_temperatures=temperatures,
        periodic_conductances=periodic,
    )
    diagonal = steady_conduction_diagonal(
        cv,
        internal_conductances=internal,
        boundary_conductances=conductances,
        boundary_temperatures=temperatures,
        periodic_conductances=periodic,
    )

    np.testing.assert_array_equal(matrix.diagonal(), diagonal)


def test_steady_conduction_diagonal_validates_like_the_assembly():
    from tat.fvm.assembly import steady_conduction_diagonal
    from tat.models import internal_conductances

    cv = ControlVolume(
        CartesianMesh(bounds=((0.0, 1.0),), cells=(4,))
    )

    # Boundary conductances without temperatures.
    with pytest.raises(ValueError, match="provided together"):
        steady_conduction_diagonal(
            cv, boundary_conductances={(0, "lower"): np.array([1.0])}
        )

    # Wrong internal-conduction shape.
    bad = internal_conductances(cv, 15.0)
    bad[0] = np.zeros(2)
    with pytest.raises(ValueError, match="must have shape"):
        steady_conduction_diagonal(cv, internal_conductances=bad)

    # Negative boundary conductance.
    with pytest.raises(ValueError, match="non-negative"):
        steady_conduction_diagonal(
            cv,
            boundary_conductances={(0, "lower"): np.array(-1.0)},
            boundary_temperatures={(0, "lower"): np.array(300.0)},
        )


def test_assembly_pattern_is_cached_on_the_control_volume():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0), (0.0, 3.0)),
        cells=(3, 4),
    )
    cv = ControlVolume(mesh)
    internal = {
        0: np.full(cv.face_areas[0][1:-1, :].shape, 2.0),
        1: np.full(cv.face_areas[1][:, 1:-1].shape, 3.0),
    }

    first = assemble_internal_conduction(cv, internal)
    patterns_after_first = dict(cv._assembly_patterns)

    second = assemble_internal_conduction(cv, internal)

    # The sparsity pattern is built once and reused across calls.
    assert patterns_after_first
    assert all(
        cv._assembly_patterns[key] is pattern
        for key, pattern in patterns_after_first.items()
    )
    assert np.array_equal(first.data, second.data)


def test_cached_pattern_results_are_independent():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(3,),
    )
    cv = ControlVolume(mesh)
    internal = {0: np.array([2.0, 3.0])}

    first = assemble_internal_conduction(cv, internal)
    first.data[:] = 0.0
    first.indices[0] = 0

    second = assemble_internal_conduction(cv, internal)

    expected = np.array(
        [
            [2.0, -2.0, 0.0],
            [-2.0, 5.0, -3.0],
            [0.0, -3.0, 3.0],
        ]
    )
    # Mutating a returned matrix must not corrupt the cached pattern
    # or later assemblies.
    np.testing.assert_allclose(second.toarray(), expected)
