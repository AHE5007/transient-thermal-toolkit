"""Print the convergence tables quoted in VERIFICATION.md.

Run from the repository root:

    PYTHONPATH=src python tests/verification/verification_report.py
"""

import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem


def slab_series(x, t, alpha, length, n_modes=400):
    """Fourier solution for a slab at T_i with both faces at T_b."""
    value = np.zeros_like(x)

    for mode in range(1, n_modes, 2):
        value += (
            4.0
            / (mode * np.pi)
            * np.sin(mode * np.pi * x / length)
            * np.exp(-alpha * (mode * np.pi / length) ** 2 * t)
        )

    return value


def slab_case(nx, dt, final_time, theta):
    length = 0.1
    conductivity, density, specific_heat = 15.0, 7800.0, 500.0
    diffusivity = conductivity / (density * specific_heat)

    cv = ControlVolume(CartesianMesh(bounds=((0.0, length),), cells=(nx,)))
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

    result = problem.solve(
        dt=dt,
        n_steps=round(final_time / dt),
        initial_temperature=np.full(cv.shape, 300.0),
        theta=theta,
    )

    reference = 400.0 - 100.0 * slab_series(
        cv.mesh.cell_centers[0], final_time, diffusivity, length
    )

    return float(np.max(np.abs(result.final_temperature - reference)))


def lumped_case(dt, theta, final_time=1.0):
    """One-cell problem with an exact exponential solution."""
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(1,)))

    density, specific_heat = 2.0, 3.0
    conductance, ambient = 4.0, 300.0
    capacitance = density * specific_heat

    # boundary_face_conductance is 2 k A / dx = 2 k for this mesh, so
    # k = conductance / 2 gives the requested boundary conductance.
    problem = ConductionProblem(
        cv,
        conductivity=conductance / 2.0,
        density=density,
        specific_heat=specific_heat,
        boundary_conditions=[PrescribedTemperature(0, "lower", ambient)],
    )

    result = problem.solve(
        dt=dt,
        n_steps=round(final_time / dt),
        initial_temperature=np.array([400.0]),
        theta=theta,
    )

    exact = ambient + 100.0 * np.exp(-conductance * final_time / capacitance)

    return float(abs(result.final_temperature[0] - exact))


def print_table(title, column, rows):
    print(title)
    print(f"{column:>10} {'max error [K]':>16} {'order':>8}")

    previous = None

    for value, error in rows:
        rate = np.log2(previous / error) if previous else float("nan")
        print(f"{value:10g} {error:16.6e} {rate:8.2f}")
        previous = error

    print()


def main():
    print_table(
        "1D slab, theta = 0.5, dt = 0.02 s, T = 20 s (spatial refinement)",
        "nx",
        [(nx, slab_case(nx, 0.02, 20.0, 0.5)) for nx in (10, 20, 40, 80, 160, 320)],
    )

    print_table(
        "Lumped capacitance, theta = 1.0 (backward Euler), T = 1 s",
        "dt [s]",
        [(dt, lumped_case(dt, 1.0)) for dt in (0.2, 0.1, 0.05, 0.025, 0.0125)],
    )

    print_table(
        "Lumped capacitance, theta = 0.5 (Crank-Nicolson), T = 1 s",
        "dt [s]",
        [(dt, lumped_case(dt, 0.5)) for dt in (0.2, 0.1, 0.05, 0.025, 0.0125)],
    )


if __name__ == "__main__":
    main()
