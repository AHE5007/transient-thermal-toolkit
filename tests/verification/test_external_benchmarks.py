"""Validation against published external benchmarks with known answers.

These are not self-derived exact solutions (those live in
``test_analytical_transient.py``): each case is a standard benchmark published
by a third party, with a reference value that this toolkit had no part in
producing.  That makes them a check on the whole assembly, not just on the
numerics we chose.

Two NAFEMS benchmark tests are used (Cameron, Casey & Simpson, *NAFEMS
Benchmark Tests for Thermal Analysis*, 1986; also published as P18):

* **T3** - one-dimensional transient conduction in a bar with a sinusoidal
  boundary temperature.  Reference: T = 36.6 degC at x = 0.08 m, t = 32 s.
* **T4** - two-dimensional steady conduction with convection.  Reference:
  T = 18.25 degC at (x, y) = (0.6, 0.2) m.

Reference values and problem definitions are the ones quoted by
Coreform/Abaqus, MOOSE and COMSOL in their own verification manuals.

The file also carries constructed NAFEMS-*type* 3D cases (no published
3D NAFEMS thermal target exists) checked against exact analytical
solutions: a steady convection cube in the style of T4 and a transient
cube heated on all faces.
"""

import numpy as np
import pytest

from tat.boundary_conditions import (
    Convection,
    Insulated,
    PrescribedTemperature,
)
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

# --------------------------------------------------------------------------
# NAFEMS T3: 1D transient conduction, sinusoidal boundary temperature
# --------------------------------------------------------------------------

NAFEMS_T3_REFERENCE = 36.6  # degC, at x = 0.08 m, t = 32 s


def nafems_t3(nx, dt=0.01, theta=0.5):
    """Bar 0.1 m long; T(0) = 0, T(L) = 100 sin(pi t / 40) degC; T(0)=0."""
    length = 0.1
    conductivity, density, specific_heat = 35.0, 7200.0, 440.5

    mesh = CartesianMesh(bounds=((0.0, length),), cells=(nx,))
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=density,
        specific_heat=specific_heat,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 0.0),
            PrescribedTemperature(
                0, "upper", lambda t: 100.0 * np.sin(np.pi * t / 40.0)
            ),
        ],
    )

    times = np.linspace(0.0, 32.0, int(round(32.0 / dt)) + 1)
    result = problem.advance(times, initial_temperature=0.0, theta=theta)

    return float(np.interp(0.08, mesh.cell_centers[0], result.final_temperature))


def test_nafems_t3_transient_reaches_the_published_temperature():
    # 40 cells already meets the 2 % NAFEMS acceptance band.
    temperature = nafems_t3(40)
    relative = abs(temperature - NAFEMS_T3_REFERENCE) / NAFEMS_T3_REFERENCE
    assert relative < 0.02, (temperature, relative)


def test_nafems_t3_converges_to_the_published_temperature():
    errors = [abs(nafems_t3(nx) - NAFEMS_T3_REFERENCE) for nx in (20, 40, 80)]

    # The error must shrink monotonically and end within 0.2 % of the target.
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] / NAFEMS_T3_REFERENCE < 0.002, errors


def test_nafems_t3_is_not_sensitive_to_the_time_step():
    # Crank-Nicolson at dt = 0.01 vs 0.005 must agree tightly.
    coarse = nafems_t3(80, dt=0.01)
    fine = nafems_t3(80, dt=0.005)

    assert abs(coarse - fine) < 0.01


# --------------------------------------------------------------------------
# NAFEMS T4: 2D steady conduction with convection
# --------------------------------------------------------------------------

NAFEMS_T4_REFERENCE = 18.25  # degC, at (x, y) = (0.6, 0.2) m


def nafems_t4(nx, ny):
    """0.6 x 1.0 m plate: bottom 100 C, left insulated, top/right h=750, T=0."""
    width, height = 0.6, 1.0
    conductivity, h, ambient, base = 52.0, 750.0, 0.0, 100.0

    mesh = CartesianMesh(
        bounds=((0.0, width), (0.0, height)), cells=(nx, ny)
    )
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(1, "lower", base),  # y = 0
            Insulated(0, "lower"),                    # x = 0
            Convection(0, "upper", h, ambient),       # x = 0.6
            Convection(1, "upper", h, ambient),       # y = 1.0
        ],
    )

    temperature = problem.solve_steady()

    # Surface temperature on the right edge from the convective balance.
    dx = width / nx
    surface = (
        conductivity * temperature[-1, :] / (dx / 2.0) + h * ambient
    ) / (conductivity / (dx / 2.0) + h)

    return float(
        np.interp(0.2, mesh.cell_centers[1], surface)
    )


def test_nafems_t4_steady_reaches_the_published_temperature():
    temperature = nafems_t4(60, 100)
    relative = abs(temperature - NAFEMS_T4_REFERENCE) / NAFEMS_T4_REFERENCE
    assert relative < 0.01, (temperature, relative)


def test_nafems_t4_refines_towards_the_published_temperature():
    values = [nafems_t4(nx, 2 * nx) for nx in (30, 60, 120, 240)]
    errors = [abs(value - NAFEMS_T4_REFERENCE) for value in values]

    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[-1] < 0.01


@pytest.mark.parametrize("ordering", ["COLAMD", "MMD_AT_PLUS_A"])
def test_nafems_t4_is_independent_of_the_direct_solver_ordering(ordering):
    # Same physical answer whichever SuperLU ordering is used.
    width, height = 0.6, 1.0
    mesh = CartesianMesh(bounds=((0.0, width), (0.0, height)), cells=(60, 100))
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=52.0,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(1, "lower", 100.0),
            Insulated(0, "lower"),
            Convection(0, "upper", 750.0, 0.0),
            Convection(1, "upper", 750.0, 0.0),
        ],
    )
    temperature = problem.solve_steady(permc_spec=ordering)
    dx = width / 60
    surface = (52.0 * temperature[-1, :] / (dx / 2.0)) / (
        52.0 / (dx / 2.0) + 750.0
    )
    value = float(np.interp(0.2, mesh.cell_centers[1], surface))

    assert abs(value - NAFEMS_T4_REFERENCE) / NAFEMS_T4_REFERENCE < 0.01


# --------------------------------------------------------------------------
# NAFEMS-type 3D benchmarks (constructed; exact analytical references)
#
# T3 and T4 above are published NAFEMS targets with reference values set
# by third parties.  There is no published 3D NAFEMS thermal target, so
# the cases below are NAFEMS-*type*: the same style of problem (T4's
# convection boundaries carried into 3D; a transient cube heated on all
# faces) checked against exact analytical solutions derived here, not
# against values produced by this toolkit.
# --------------------------------------------------------------------------

def nafems_type_3d_steady(n):
    """Cube with T4-style convection on the x faces, insulated elsewhere.

    Exact solution is one-dimensional in x: a linear profile whose slope
    is set by the series resistance 2/h + L/k.
    """
    length, conductivity, h = 0.5, 52.0, 750.0

    mesh = CartesianMesh(
        bounds=((0.0, length),) * 3, cells=(n, n, n)
    )
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            Convection(0, "lower", h, 100.0),
            Convection(0, "upper", h, 0.0),
            Insulated(1, "lower"),
            Insulated(1, "upper"),
            Insulated(2, "lower"),
            Insulated(2, "upper"),
        ],
    )

    temperature = problem.solve_steady()

    heat_flux = 100.0 / (2.0 / h + length / conductivity)
    profile = (100.0 - heat_flux / h) - heat_flux * mesh.cell_centers[0] / conductivity
    exact = np.broadcast_to(profile[:, None, None], temperature.shape)
    return temperature, exact


def test_nafems_type_3d_steady_convection_matches_exact_solution():
    # The discrete solution reproduces the exact linear profile at the
    # cell centres to solver precision (the profile is linear, so the
    # finite-volume balance is exact for it on a uniform grid).
    temperature, exact = nafems_type_3d_steady(16)
    assert np.max(np.abs(temperature - exact)) < 1e-8


def test_nafems_type_3d_steady_is_uniform_along_insulated_directions():
    temperature, _ = nafems_type_3d_steady(12)
    # No temperature variation along the insulated y/z directions.
    assert np.max(np.std(temperature, axis=(1, 2))) < 1e-9


def _slab_factor(positions, time_value, diffusivity, length, modes=81):
    """1D slab series: unit initial temperature, zero-temperature faces."""
    odd = np.arange(1, modes + 1, 2, dtype=float)
    coefficients = 4.0 / (np.pi * odd)
    decay = np.exp(
        -diffusivity * np.pi**2 * odd**2 * time_value / length**2
    )
    sines = np.sin(odd[:, None] * np.pi * np.asarray(positions)[None, :] / length)
    return np.sum((coefficients * decay)[:, None] * sines, axis=0)


def nafems_type_3d_transient(n, dt):
    """Cube initially at 300 K with every face suddenly held at 400 K.

    The normalised exact solution factorises into a product of three
    identical 1D slab factors.
    """
    length, conductivity, density, specific_heat = 0.10, 15.0, 7800.0, 500.0
    diffusivity = conductivity / (density * specific_heat)
    final_time = 300.0

    mesh = CartesianMesh(
        bounds=((0.0, length),) * 3, cells=(n, n, n)
    )
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=density,
        specific_heat=specific_heat,
        boundary_conditions=[
            PrescribedTemperature(axis, side, 400.0)
            for axis in (0, 1, 2)
            for side in ("lower", "upper")
        ],
    )

    times = np.linspace(0.0, final_time, int(round(final_time / dt)) + 1)
    result = problem.advance(
        times, initial_temperature=300.0, theta=0.5, rannacher_steps=2
    )
    temperature = result.final_temperature

    factor = _slab_factor(
        mesh.cell_centers[0], final_time, diffusivity, length
    )
    exact = 400.0 - 100.0 * (
        factor[:, None, None] * factor[None, :, None] * factor[None, None, :]
    )
    return temperature, exact


def test_nafems_type_3d_transient_centre_matches_series_solution():
    temperature, exact = nafems_type_3d_transient(24, dt=5.0)
    centre = 12
    error = abs(temperature[centre, centre, centre] - exact[centre, centre, centre])
    # CN + Rannacher at this resolution is accurate to ~0.05 K; assert
    # with a comfortable margin.
    assert error < 0.2
    assert np.max(np.abs(temperature - exact)) < 0.2


def test_nafems_type_3d_transient_respects_cube_symmetry():
    temperature, _ = nafems_type_3d_transient(12, dt=10.0)
    # Every face sees the same history, so the discrete field must be
    # invariant under axis permutations.
    assert np.max(np.abs(temperature - temperature.transpose(1, 0, 2))) < 1e-8
    assert np.max(np.abs(temperature - temperature.transpose(2, 1, 0))) < 1e-8


def test_nafems_type_3d_transient_refines_towards_series_solution():
    def centre_error(n, dt):
        temperature, exact = nafems_type_3d_transient(n, dt)
        centre = n // 2
        return abs(
            temperature[centre, centre, centre] - exact[centre, centre, centre]
        )

    coarse = centre_error(12, 10.0)
    fine = centre_error(24, 5.0)
    assert fine < coarse
    assert fine < 0.2
