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
