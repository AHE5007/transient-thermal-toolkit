"""Transient solutions compared against analytical series solutions.

Each test solves a conduction problem whose exact solution is known in
closed form, then checks that the finite-volume error falls at the
expected rate as the mesh is refined.
"""

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh, CylindricalMesh, SphericalMesh
from tat.models import ConductionProblem


def average_rate(errors):
    """Observed convergence order from a sequence of errors."""
    orders = [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    return float(np.mean(orders))


# ------------------------------------------------------------
# 1D slab: both faces held at T_boundary
# ------------------------------------------------------------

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


def slab_error(nx, final_time, dt):
    length = 0.1
    conductivity = 15.0
    density = 7800.0
    specific_heat = 500.0
    alpha = conductivity / (density * specific_heat)

    mesh = CartesianMesh(bounds=((0.0, length),), cells=(nx,))
    cv = ControlVolume(mesh)

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=density,
        specific_heat=specific_heat,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 400.0),
        ],
    )

    n_steps = round(final_time / dt)

    result = problem.solve(
        dt=dt,
        n_steps=n_steps,
        initial_temperature=np.full(cv.shape, 300.0),
        theta=0.5,
    )

    reference = 400.0 + (300.0 - 400.0) * slab_series(
        mesh.cell_centers[0], final_time, alpha, length
    )

    return float(np.max(np.abs(result.final_temperature - reference)))


def test_slab_transient_matches_the_fourier_series():
    errors = [slab_error(nx, 20.0, 0.02) for nx in (10, 20, 40, 80, 160)]

    assert errors[-1] < 0.02
    assert average_rate(errors) > 1.9


# ------------------------------------------------------------
# Hollow cylinder: inner face held hot, outer face held cold
# ------------------------------------------------------------

def test_cylindrical_radial_steady_matches_the_logarithmic_profile():
    # Steady conduction in a hollow cylinder has an exact log profile.
    r_i, r_o = 0.05, 0.2
    conductivity = 20.0
    t_inner, t_outer = 500.0, 300.0

    mesh = CylindricalMesh(
        bounds=((r_i, r_o), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(40, 4, 1),
    )
    cv = ControlVolume(mesh)

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", t_inner),
            PrescribedTemperature(0, "upper", t_outer),
        ],
    )

    result = problem.solve(
        dt=100.0,
        n_steps=200,
        initial_temperature=np.full(cv.shape, 400.0),
    )

    r = mesh.cell_centers[0]
    reference = t_inner + (t_outer - t_inner) * np.log(r / r_i) / np.log(r_o / r_i)

    numerical = result.final_temperature[:, 0, 0]

    assert np.max(np.abs(numerical - reference)) / (t_inner - t_outer) < 0.01


# ------------------------------------------------------------
# Solid sphere: uniform initial temperature, surface held fixed
# ------------------------------------------------------------

def sphere_series(r, t, alpha, radius, n_modes=200):
    value = np.zeros_like(r)

    for mode in range(1, n_modes + 1):
        mu = mode * np.pi
        value += (
            2.0
            * (-1.0) ** (mode + 1)
            * np.sin(mu * r / radius)
            / (mu * r / radius)
            * np.exp(-alpha * (mu / radius) ** 2 * t)
        )

    return value


def sphere_error(nr, final_time, dt):
    radius = 0.1
    conductivity = 15.0
    density = 7800.0
    specific_heat = 500.0
    alpha = conductivity / (density * specific_heat)

    mesh = SphericalMesh(
        bounds=((0.0, radius), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(nr, 4, 8),
    )
    cv = ControlVolume(mesh)

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=density,
        specific_heat=specific_heat,
        boundary_conditions=[
            PrescribedTemperature(0, "upper", 400.0),
        ],
    )

    n_steps = round(final_time / dt)

    result = problem.solve(
        dt=dt,
        n_steps=n_steps,
        initial_temperature=np.full(cv.shape, 300.0),
        theta=0.5,
    )

    r = mesh.cell_centers[0]

    with np.errstate(divide="ignore", invalid="ignore"):
        reference = 400.0 + (300.0 - 400.0) * sphere_series(
            r, final_time, alpha, radius
        )
    reference = np.where(r > 0.0, reference, 400.0)

    numerical = result.final_temperature[:, 0, 0]

    return float(np.max(np.abs(numerical - reference)))


def test_sphere_transient_matches_the_series_solution():
    errors = [sphere_error(nr, 20.0, 0.02) for nr in (10, 20, 40, 80)]

    assert errors[-1] < 0.08
    assert average_rate(errors) > 1.9


def test_periodic_domain_conserves_energy():
    """An insulated ring must keep its total thermal energy."""
    mesh = CylindricalMesh(
        bounds=((0.1, 0.2), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(6, 12, 2),
    )
    cv = ControlVolume(mesh)

    conductivity = 10.0
    density = 1000.0
    specific_heat = 500.0

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=density,
        specific_heat=specific_heat,
    )

    initial = 300.0 + 50.0 * np.cos(mesh.cell_centers[1])[None, :, None] * np.ones(cv.shape)

    result = problem.solve(dt=1.0, n_steps=50, initial_temperature=initial)

    capacity = density * specific_heat * cv.cell_volumes
    initial_energy = np.sum(initial * capacity)
    final_energy = np.sum(result.final_temperature * capacity)

    assert final_energy == pytest.approx(initial_energy, rel=1e-12)
    assert np.ptp(result.final_temperature) < np.ptp(initial)
