import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    boundary_face_heat_rate,
    cell_heat_balance,
    internal_face_heat_rate,
    periodic_face_heat_rate,
)
from tat.mesh.structured import CartesianMesh, CylindricalMesh, SphericalMesh


def make_cv():
    return ControlVolume(
        CartesianMesh(
            bounds=((0.0, 3.0),),
            cells=(3,),
        )
    )


def test_internal_heat_balance_conservation():
    cv = make_cv()

    balance = cell_heat_balance(
        cv,
        internal_heat_rates={0: np.array([10.0, 20.0])},
    )

    np.testing.assert_allclose(balance, [-10.0, -10.0, 20.0])
    assert np.sum(balance) == pytest.approx(0.0)


def test_boundary_heat_rates_are_positive_inward():
    cv = make_cv()

    balance = cell_heat_balance(
        cv,
        boundary_heat_rates={
            (0, "lower"): 5.0,
            (0, "upper"): 8.0,
        },
    )

    np.testing.assert_allclose(balance, [5.0, 0.0, 8.0])


def test_periodic_heat_balance_conservation():
    mesh = CylindricalMesh(
        bounds=(
            (1.0, 2.0),
            (0.0, 2.0 * np.pi),
            (0.0, 1.0),
        ),
        cells=(1, 3, 1),
    )
    cv = ControlVolume(mesh)

    balance = cell_heat_balance(
        cv,
        periodic_heat_rates={1: np.array([[[12.0]]])},
    )

    np.testing.assert_allclose(
        balance.ravel(),
        [12.0, 0.0, -12.0],
    )
    assert np.sum(balance) == pytest.approx(0.0)


def test_combined_heat_balance_conservation():
    cv = make_cv()

    balance = cell_heat_balance(
        cv,
        internal_heat_rates={0: np.array([10.0, 20.0])},
        boundary_heat_rates={
            (0, "lower"): 5.0,
            (0, "upper"): 8.0,
        },
    )

    assert np.sum(balance) == pytest.approx(13.0)


def test_invalid_internal_heat_rate_shape():
    cv = make_cv()

    with pytest.raises(ValueError):
        cell_heat_balance(
            cv,
            internal_heat_rates={0: np.array([1.0, 2.0, 3.0])},
        )


def test_non_finite_heat_rates_rejected():
    cv = make_cv()

    with pytest.raises(ValueError):
        cell_heat_balance(
            cv,
            internal_heat_rates={0: np.array([1.0, np.nan])},
        )


def test_internal_face_global_conservation_2d():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0), (0.0, 3.0)),
        cells=(4, 5),
    )
    cv = ControlVolume(mesh)

    temperature = np.array(
        [
            [20.0, 25.0, 30.0, 35.0, 40.0],
            [22.0, 28.0, 33.0, 38.0, 43.0],
            [24.0, 31.0, 37.0, 42.0, 48.0],
            [26.0, 34.0, 40.0, 46.0, 52.0],
        ]
    )

    conductivity = np.array(
        [
            [1.0, 1.5, 2.0, 2.5, 3.0],
            [1.2, 1.7, 2.2, 2.7, 3.2],
            [1.4, 1.9, 2.4, 2.9, 3.4],
            [1.6, 2.1, 2.6, 3.1, 3.6],
        ]
    )

    rates = {
        axis: internal_face_heat_rate(cv, temperature, conductivity, axis)
        for axis in range(cv.ndim)
    }

    balance = cell_heat_balance(
        cv,
        internal_heat_rates=rates,
    )

    assert np.sum(balance) == pytest.approx(0.0, abs=1e-12)


def test_periodic_face_global_conservation():
    mesh = CylindricalMesh(
        bounds=(
            (1.0, 2.0),
            (0.0, 2.0 * np.pi),
            (0.0, 1.0),
        ),
        cells=(2, 4, 2),
    )
    cv = ControlVolume(mesh)

    temperature = np.arange(np.prod(cv.shape), dtype=float).reshape(cv.shape) + 20.0

    conductivity = np.linspace(1.0, 3.0, np.prod(cv.shape)).reshape(cv.shape)

    rates = periodic_face_heat_rate(cv, temperature, conductivity, axis=1)

    balance = cell_heat_balance(
        cv,
        periodic_heat_rates={1: rates},
    )

    assert np.sum(balance) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "mesh",
    [
        CartesianMesh(
            bounds=((0.0, 1.0), (0.0, 2.0)),
            cells=(3, 4),
        ),
        CylindricalMesh(
            bounds=((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
            cells=(3, 4, 2),
        ),
        SphericalMesh(
            bounds=((1.0, 2.0), (0.2, 2.8), (0.0, 2.0 * np.pi)),
            cells=(3, 4, 5),
        ),
    ],
)
def test_uniform_temperature_equilibrium(mesh):
    cv = ControlVolume(mesh)
    temperature = np.full(cv.shape, 350.0)
    conductivity = 15.0

    for axis in range(cv.ndim):
        internal_rate = internal_face_heat_rate(cv, temperature, conductivity, axis)
        np.testing.assert_allclose(internal_rate, 0.0)

        if cv.periodic_axes[axis]:
            periodic_rate = periodic_face_heat_rate(cv, temperature, conductivity, axis)
            np.testing.assert_allclose(periodic_rate, 0.0)

    for axis in range(cv.ndim):
        for side in ("lower", "upper"):
            boundary_rate = boundary_face_heat_rate(
                cv,
                temperature,
                boundary_temperature=350.0,
                conductivity=conductivity,
                axis=axis,
                side=side,
            )
            np.testing.assert_allclose(boundary_rate, 0.0)


def test_global_boundary_energy_accounting():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0), (0.0, 1.0)),
        cells=(3, 4),
    )
    cv = ControlVolume(mesh)

    temperature = np.arange(np.prod(cv.shape), dtype=float).reshape(cv.shape) + 300.0

    conductivity = 10.0

    internal_rates = {
        axis: internal_face_heat_rate(cv, temperature, conductivity, axis)
        for axis in range(cv.ndim)
    }

    boundary_rates = {
        (0, "lower"): np.full(
            cv.face_areas[0][cv.boundary_face_slices(0, "lower")[1]].shape, 5.0
        ),
        (0, "upper"): np.full(
            cv.face_areas[0][cv.boundary_face_slices(0, "upper")[1]].shape, -2.0
        ),
        (1, "lower"): np.full(
            cv.face_areas[1][cv.boundary_face_slices(1, "lower")[1]].shape, 3.0
        ),
        (1, "upper"): np.full(
            cv.face_areas[1][cv.boundary_face_slices(1, "upper")[1]].shape, -1.0
        ),
    }

    balance = cell_heat_balance(
        cv,
        internal_heat_rates=internal_rates,
        boundary_heat_rates=boundary_rates,
    )

    expected = sum(np.sum(rate) for rate in boundary_rates.values())

    assert np.sum(balance) == pytest.approx(expected, abs=1e-12)


def test_radial_heat_rate_matches_analytical_solution():
    from tat.fvm.control_volume import ControlVolume
    from tat.fvm.face_flux import internal_face_heat_rate

    k = 10.0
    t_inner = 400.0
    t_outer = 300.0

    # Cylindrical radial conduction, unit angular and axial extent.
    mesh = CylindricalMesh(
        bounds=((1.0, 3.0), (0.0, 1.0), (0.0, 1.0)),
        cells=(2, 1, 1),
    )
    cv = ControlVolume(mesh)

    r_centers = mesh.cell_centers[0]
    temperature = np.array(
        [
            t_inner
            + (t_outer - t_inner) * np.log(r_centers[0] / 1.0) / np.log(3.0 / 1.0),
            t_inner
            + (t_outer - t_inner) * np.log(r_centers[1] / 1.0) / np.log(3.0 / 1.0),
        ]
    ).reshape(cv.shape)

    rate = internal_face_heat_rate(cv, temperature, k, axis=0)

    expected = 2.0 * np.pi * k * (t_inner - t_outer) / np.log(3.0 / 1.0)

    # Angular extent is 1 radian, not 2*pi.
    expected /= 2.0 * np.pi

    np.testing.assert_allclose(rate, expected, rtol=1e-12)
