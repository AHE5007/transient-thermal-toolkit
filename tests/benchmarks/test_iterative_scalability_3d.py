"""Guards for the 3D scalability example's analytical reference.

The full benchmark is an example run, not a unit test; these checks
keep its separable-series reference honest (initial value, decay, and
the product structure the benchmark compares against).
"""

import numpy as np

from examples.benchmark_iterative_scalability_3d import (
    ALPHA,
    L,
    analytical_temperature,
    slab_factor,
)
from tat.mesh.structured import CartesianMesh


def test_slab_factor_is_one_at_initial_time():
    positions = np.linspace(0.01, 0.09, 9)
    np.testing.assert_allclose(slab_factor(positions, 0.0), 1.0)


def test_slab_factor_decays_and_vanishes_at_faces():
    positions = np.array([0.0, L / 2.0, L])
    values = slab_factor(positions, 300.0)
    np.testing.assert_allclose(values[[0, 2]], 0.0, atol=1e-12)
    # At t = 300 s (Fo ~ 0.115) the centre factor is ~0.41 of the
    # initial temperature difference.
    assert 0.35 < values[1] < 0.45


def test_slab_factor_matches_independent_series():
    positions = np.linspace(0.013, 0.087, 23)
    time_value = 137.0
    odd = np.arange(1, 82, 2, dtype=float)
    expected = np.sum(
        (4.0 / (np.pi * odd) * np.exp(-ALPHA * np.pi**2 * odd**2 * time_value / L**2))[
            :, None
        ]
        * np.sin(odd[:, None] * np.pi * positions[None, :] / L),
        axis=0,
    )
    np.testing.assert_allclose(
        slab_factor(positions, time_value), expected, rtol=1e-12
    )


def test_analytical_temperature_shape_bounds_and_symmetry():
    mesh = CartesianMesh(
        bounds=((0.0, L), (0.0, L), (0.0, L)), cells=(7, 7, 7)
    )
    temperature = analytical_temperature(mesh, 300.0)
    assert temperature.shape == (7, 7, 7)
    assert np.min(temperature) > 300.0
    assert np.max(temperature) < 400.0
    # Cube symmetry: centre value is the cube of the slab factor.
    centre_factor = slab_factor(np.array([L / 2.0]), 300.0)[0]
    expected_centre = 400.0 - 100.0 * centre_factor**3
    assert abs(temperature[3, 3, 3] - expected_centre) < 1e-9
