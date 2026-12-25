"""Manufactured-solution (MMS) verification suite.

For every case an analytic temperature field ``T_m`` is prescribed, the
volumetric source that makes it an exact solution of

    rho cp dT/dt = div(k(T) grad T) + q

is derived analytically, and boundary conditions satisfied by ``T_m`` are
imposed.  The numerical error against ``T_m`` at the cell centres must then
fall at the design order of the discretisation under simultaneous
refinement: second order in space (wherever the geometry, grading,
temperature-dependent conductivity, convection or radiation enters) and,
for the theta scheme, second order in time under Crank-Nicolson and first
order under backward Euler.

Cases
-----
- 2-D Cartesian with a spatially varying source ``q(x, y)`` (steady) and
  ``q(x, y, t)`` (transient).
- 3-D Cartesian unit cube, source varying in all three directions
  (steady spatial order; transient spatial order and CN/BE temporal
  order).  Temporal sequences run at the finest affordable 3-D
  resolution, so the backward-Euler observed order sits in the
  pre-asymptotic band (see VERIFICATION.md §6.10).
- Graded 1-D Cartesian mesh.
- Axisymmetric (r, z) conduction with ``k(T)`` (steady) and cylindrical
  radial conduction with ``k(T)`` (transient).
- Spherical radial conduction with a convection boundary whose ``h`` is
  derived from the manufactured profile.
- 1-D conduction with a radiation boundary: the emissivity is derived from
  the exact surface balance (steady), and a two-mode manufactured field
  satisfies the nonlinear radiation condition at every instant
  (transient).

Errors are relative RMS values normalised by the manufactured amplitude.
"""

import numpy as np

from tat.boundary_conditions import (
    Convection,
    Insulated,
    PrescribedTemperature,
    Radiation,
)
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import (
    AxisymmetricMesh,
    CartesianMesh,
    CylindricalMesh,
    SphericalMesh,
)
from tat.models import ConductionProblem
from tat.properties import CallableProperty

SIGMA = 5.670374419e-8


def relative_rms_error(numerical, exact, amplitude):
    """RMS error against the manufactured field, normalised by amplitude."""
    difference = np.asarray(numerical, dtype=float) - np.asarray(
        exact, dtype=float
    )
    return float(np.sqrt(np.mean(difference**2)) / amplitude)


def observed_order(errors):
    """Mean observed order for a refinement sequence with ratio 2."""
    orders = [
        np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)
    ]
    return float(np.mean(orders))


def _phi(time, omega):
    """Smooth time modulation shared by the transient cases."""
    return 1.0 + 0.3 * np.sin(omega * time)


def _dphi(time, omega):
    return 0.3 * omega * np.cos(omega * time)


# ------------------------------------------------------------
# 2-D Cartesian, steady and transient sources q(x, y[, t])
# ------------------------------------------------------------

def _cartesian_2d_steady_error(n):
    conductivity, reference, amplitude = 10.0, 300.0, 25.0
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(n, n))
    cv = ControlVolume(mesh)
    x, y = mesh.cell_centers
    xx, yy = np.meshgrid(x, y, indexing="ij")
    shape = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    # -k laplacian(T_m) with T_m = T_ref + A sin(pi x) sin(pi y).
    source = conductivity * 2.0 * np.pi**2 * amplitude * shape
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(axis, side, reference)
            for axis in (0, 1)
            for side in ("lower", "upper")
        ],
        volumetric_heat_generation=source,
    )
    exact = reference + amplitude * shape
    return relative_rms_error(problem.solve_steady(), exact, amplitude)


def _cartesian_2d_transient_error(
    n, n_steps, *, theta, omega, final_time, trajectory=False
):
    reference, amplitude = 300.0, 25.0
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(n, n))
    cv = ControlVolume(mesh)
    x, y = mesh.cell_centers
    xx, yy = np.meshgrid(x, y, indexing="ij")
    shape = np.sin(np.pi * xx) * np.sin(np.pi * yy)

    def source(cv_, time):
        return shape * amplitude * (
            _dphi(time, omega) + 2.0 * np.pi**2 * _phi(time, omega)
        )

    problem = ConductionProblem(
        cv,
        conductivity=1.0,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(axis, side, reference)
            for axis in (0, 1)
            for side in ("lower", "upper")
        ],
        volumetric_heat_generation=source,
    )
    times = np.linspace(0.0, final_time, n_steps + 1)
    initial = reference + amplitude * shape * _phi(0.0, omega)
    result = problem.advance(times, initial, theta=theta)
    if trajectory:
        factors = np.array([_phi(t, omega) for t in times])
        exact = reference + amplitude * shape[None, :, :] * factors[:, None, None]
        return relative_rms_error(result.temperatures, exact, amplitude)
    exact = reference + amplitude * shape * _phi(final_time, omega)
    return relative_rms_error(result.final_temperature, exact, amplitude)


def test_cartesian_2d_steady_mms_spatial_order():
    errors = [_cartesian_2d_steady_error(n) for n in (8, 16, 32, 64, 128)]
    assert errors[-1] < 5e-5
    assert observed_order(errors) > 1.9


def test_cartesian_2d_transient_mms_spatial_order():
    errors = [
        _cartesian_2d_transient_error(
            n, 800, theta=0.5, omega=1.5, final_time=2.0
        )
        for n in (8, 16, 32, 64)
    ]
    assert errors[-1] < 2e-4
    assert observed_order(errors) > 1.9


def test_cartesian_2d_transient_mms_crank_nicolson_temporal_order():
    errors = [
        _cartesian_2d_transient_error(
            192,
            n_steps,
            theta=0.5,
            omega=8.0,
            final_time=1.5,
            trajectory=True,
        )
        for n_steps in (12, 24, 48, 96)
    ]
    assert errors[-1] < 1e-4
    assert observed_order(errors) > 1.9


def test_cartesian_2d_transient_mms_backward_euler_temporal_order():
    errors = [
        _cartesian_2d_transient_error(
            128, n_steps, theta=1.0, omega=8.0, final_time=1.5
        )
        for n_steps in (30, 60, 120, 240)
    ]
    assert errors[-1] < 2e-3
    assert 0.85 < observed_order(errors) < 1.15


# ------------------------------------------------------------
# 3-D Cartesian unit cube, source varying in all three directions
# ------------------------------------------------------------

def _cartesian_3d_shape(mesh):
    x, y, z = mesh.cell_centers
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return np.sin(np.pi * xx) * np.sin(np.pi * yy) * np.sin(np.pi * zz)


def _cartesian_3d_steady_error(n):
    conductivity, reference, amplitude = 10.0, 300.0, 25.0
    mesh = CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(n, n, n))
    cv = ControlVolume(mesh)
    shape = _cartesian_3d_shape(mesh)
    # -k laplacian(T_m) with T_m = T_ref + A sin(pi x) sin(pi y) sin(pi z):
    # the 3-D eigenvalue is 3 pi^2.
    source = conductivity * 3.0 * np.pi**2 * amplitude * shape
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(axis, side, reference)
            for axis in range(3)
            for side in ("lower", "upper")
        ],
        volumetric_heat_generation=source,
    )
    exact = reference + amplitude * shape
    return relative_rms_error(problem.solve_steady(), exact, amplitude)


def _cartesian_3d_transient_error(
    n, n_steps, *, theta, omega, final_time, trajectory=False
):
    reference, amplitude = 300.0, 25.0
    mesh = CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(n, n, n))
    cv = ControlVolume(mesh)
    shape = _cartesian_3d_shape(mesh)

    def source(cv_, time):
        return shape * amplitude * (
            _dphi(time, omega) + 3.0 * np.pi**2 * _phi(time, omega)
        )

    problem = ConductionProblem(
        cv,
        conductivity=1.0,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(axis, side, reference)
            for axis in range(3)
            for side in ("lower", "upper")
        ],
        volumetric_heat_generation=source,
    )
    times = np.linspace(0.0, final_time, n_steps + 1)
    initial = reference + amplitude * shape * _phi(0.0, omega)
    result = problem.advance(times, initial, theta=theta)
    if trajectory:
        factors = np.array([_phi(t, omega) for t in times])
        exact = (
            reference
            + amplitude * shape[None, :, :, :] * factors[:, None, None, None]
        )
        return relative_rms_error(result.temperatures, exact, amplitude)
    exact = reference + amplitude * shape * _phi(final_time, omega)
    return relative_rms_error(result.final_temperature, exact, amplitude)


def test_cartesian_3d_steady_mms_spatial_order():
    errors = [_cartesian_3d_steady_error(n) for n in (6, 12, 24)]
    assert errors[-1] < 1e-3
    assert observed_order(errors) > 1.9


def test_cartesian_3d_transient_mms_spatial_order():
    errors = [
        _cartesian_3d_transient_error(
            n, 200, theta=0.5, omega=1.5, final_time=2.0
        )
        for n in (6, 12, 24)
    ]
    assert errors[-1] < 1e-3
    assert observed_order(errors) > 1.9


def test_cartesian_3d_transient_mms_crank_nicolson_temporal_order():
    # A 28^3 mesh keeps the spatial floor (~4e-4) below the temporal
    # errors over this step sequence; omega is raised (vs the 2-D case)
    # so the finest temporal error stays above that floor.
    errors = [
        _cartesian_3d_transient_error(
            28,
            n_steps,
            theta=0.5,
            omega=16.0,
            final_time=1.5,
            trajectory=True,
        )
        for n_steps in (8, 16, 32, 64)
    ]
    assert errors[-1] < 1e-3
    assert observed_order(errors) > 1.9


def test_cartesian_3d_transient_mms_backward_euler_temporal_order():
    # At 3-D-affordable resolutions the coarsest steps are still
    # pre-asymptotic for backward Euler (finest interval order ~0.9),
    # so the mean observed order is asserted in a wider first-order
    # band than the 2-D case.  See VERIFICATION.md section 6.10.
    errors = [
        _cartesian_3d_transient_error(
            28, n_steps, theta=1.0, omega=16.0, final_time=1.5
        )
        for n_steps in (20, 40, 80, 160)
    ]
    assert errors[-1] < 5e-3
    assert 0.8 < observed_order(errors) < 1.15


# ------------------------------------------------------------
# Graded 1-D Cartesian mesh
# ------------------------------------------------------------

def _graded_faces(n, length=1.0, stretch=1.1):
    """Smoothly graded faces clustered towards both ends."""
    u = np.linspace(0.0, 1.0, n + 1)
    return length * 0.5 * (
        1.0 + np.tanh(stretch * (2.0 * u - 1.0)) / np.tanh(stretch)
    )


def _graded_1d_steady_error(n):
    conductivity, reference, length = 3.0, 300.0, 1.0
    mesh = CartesianMesh(
        bounds=((0.0, length),),
        cells=(n,),
        face_positions=(_graded_faces(n, length),),
    )
    cv = ControlVolume(mesh)
    x = mesh.cell_centers[0]
    exact = (
        reference
        + 25.0 * np.sin(np.pi * x)
        + 5.0 * np.sin(2.0 * np.pi * x)
    )
    source = conductivity * (
        25.0 * np.pi**2 * np.sin(np.pi * x)
        + 5.0 * (2.0 * np.pi) ** 2 * np.sin(2.0 * np.pi * x)
    )
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", reference),
            PrescribedTemperature(0, "upper", reference),
        ],
        volumetric_heat_generation=source,
    )
    return relative_rms_error(problem.solve_steady(), exact, 25.0)


def test_graded_1d_mms_spatial_order():
    errors = [_graded_1d_steady_error(n) for n in (10, 20, 40, 80, 160)]
    assert errors[-1] < 1e-4
    assert observed_order(errors) > 1.9


# ------------------------------------------------------------
# Cylindrical / axisymmetric conduction with k(T)
# ------------------------------------------------------------

def _axisymmetric_variable_k_steady_error(n):
    r_in, r_out, length = 0.05, 0.25, 0.2
    width = r_out - r_in
    k0, gamma, reference, amplitude = 12.0, 0.0025, 300.0, 35.0
    mesh = AxisymmetricMesh(
        bounds=((r_in, r_out), (0.0, length)), cells=(n, n)
    )
    cv = ControlVolume(mesh)
    rc, zc = mesh.cell_centers
    rr, zz = np.meshgrid(rc, zc, indexing="ij")
    sin_r = np.sin(np.pi * (rr - r_in) / width)
    cos_r = np.cos(np.pi * (rr - r_in) / width)
    sin_z = np.sin(np.pi * zz / length)
    cos_z = np.cos(np.pi * zz / length)
    exact = reference + amplitude * sin_r * sin_z
    dT_dr = amplitude * (np.pi / width) * cos_r * sin_z
    dT_dz = amplitude * (np.pi / length) * sin_r * cos_z
    laplacian = (
        -(np.pi / width) ** 2 * amplitude * sin_r * sin_z
        + dT_dr / rr
        - (np.pi / length) ** 2 * amplitude * sin_r * sin_z
    )
    conductivity = k0 * (1.0 + gamma * (exact - reference))
    divergence = conductivity * laplacian + k0 * gamma * (
        dT_dr**2 + dT_dz**2
    )
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(
            lambda temps: k0 * (1.0 + gamma * (temps - reference))
        ),
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(axis, side, reference)
            for axis in (0, 1)
            for side in ("lower", "upper")
        ],
        volumetric_heat_generation=-divergence,
    )
    numerical = problem.solve_steady(picard_tolerance=1e-10)
    return relative_rms_error(numerical, exact, amplitude)


def test_axisymmetric_variable_k_mms_spatial_order():
    errors = [_axisymmetric_variable_k_steady_error(n) for n in (8, 16, 32, 64)]
    assert errors[-1] < 2e-4
    assert observed_order(errors) > 1.9


def _cylindrical_radial_variable_k_temporal_error(nr, n_steps):
    r_in, r_out = 0.1, 1.0
    width = r_out - r_in
    k0, gamma, reference, amplitude = 1.0, 0.003, 300.0, 35.0
    omega, final_time = 8.0, 1.5
    mesh = CylindricalMesh(
        bounds=((r_in, r_out), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        cells=(nr, 2, 1),
    )
    cv = ControlVolume(mesh)
    r = mesh.cell_centers[0]
    sin_r = np.sin(np.pi * (r - r_in) / width)
    cos_r = np.cos(np.pi * (r - r_in) / width)

    def exact_radial(time):
        return reference + amplitude * _phi(time, omega) * sin_r

    def source(cv_, time):
        phase = _phi(time, omega)
        dT_dr = amplitude * phase * (np.pi / width) * cos_r
        d2T_dr2 = -(np.pi / width) ** 2 * amplitude * phase * sin_r
        temp = exact_radial(time)
        conductivity = k0 * (1.0 + gamma * (temp - reference))
        divergence = conductivity * (d2T_dr2 + dT_dr / r) + k0 * gamma * dT_dr**2
        radial = amplitude * _dphi(time, omega) * sin_r - divergence
        return np.broadcast_to(radial[:, None, None], cv_.shape).copy()

    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(
            lambda temps: k0 * (1.0 + gamma * (temps - reference))
        ),
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", reference),
            PrescribedTemperature(0, "upper", reference),
        ],
        volumetric_heat_generation=source,
    )
    initial = np.broadcast_to(exact_radial(0.0)[:, None, None], cv.shape).copy()
    times = np.linspace(0.0, final_time, n_steps + 1)
    result = problem.advance(
        times, initial, theta=0.5, picard_tolerance=1e-10
    )
    exact = np.broadcast_to(exact_radial(final_time)[:, None, None], cv.shape)
    return relative_rms_error(result.final_temperature, exact, amplitude)


def test_cylindrical_variable_k_mms_temporal_order():
    errors = [
        _cylindrical_radial_variable_k_temporal_error(384, n_steps)
        for n_steps in (30, 60, 120, 240)
    ]
    assert errors[-1] < 2e-5
    assert observed_order(errors) > 1.85


# ------------------------------------------------------------
# Spherical radial conduction with convection
# ------------------------------------------------------------

def _spherical_j0(r, beta):
    """sin(beta r) / (beta r), the regular radial Helmholtz mode."""
    return np.sin(beta * r) / (beta * r)


def _spherical_convection_steady_error(nr):
    radius, conductivity = 0.1, 15.0
    beta = 0.5 * np.pi / radius
    reference, amplitude = 300.0, 40.0
    # -k T'(R) = h (T(R) - T_inf) for T - T_inf = A j0(beta r) gives
    # h = 2 k beta / pi at beta R = pi/2.
    coefficient = conductivity * beta * (2.0 / np.pi)
    mesh = SphericalMesh(
        bounds=((0.0, radius), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(nr, 2, 4),
    )
    cv = ControlVolume(mesh)
    mode = _spherical_j0(mesh.cell_centers[0], beta)
    exact = np.broadcast_to(
        (reference + amplitude * mode)[:, None, None], cv.shape
    ).copy()
    source = np.broadcast_to(
        (conductivity * beta**2 * amplitude * mode)[:, None, None], cv.shape
    ).copy()
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[Convection(0, "upper", coefficient, reference)],
        volumetric_heat_generation=source,
    )
    return relative_rms_error(problem.solve_steady(), exact, amplitude)


def _spherical_convection_transient_error(nr, n_steps, omega, final_time):
    radius, reference, amplitude = 1.0, 300.0, 40.0
    beta = 0.5 * np.pi / radius
    coefficient = beta * (2.0 / np.pi)  # k = 1
    mesh = SphericalMesh(
        bounds=((0.0, radius), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(nr, 2, 4),
    )
    cv = ControlVolume(mesh)
    mode = _spherical_j0(mesh.cell_centers[0], beta)

    def source(cv_, time):
        radial = amplitude * mode * (
            _dphi(time, omega) + beta**2 * _phi(time, omega)
        )
        return np.broadcast_to(radial[:, None, None], cv_.shape).copy()

    problem = ConductionProblem(
        cv,
        conductivity=1.0,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[Convection(0, "upper", coefficient, reference)],
        volumetric_heat_generation=source,
    )
    initial = np.broadcast_to(
        (reference + amplitude * mode * _phi(0.0, omega))[:, None, None],
        cv.shape,
    ).copy()
    times = np.linspace(0.0, final_time, n_steps + 1)
    result = problem.advance(times, initial, theta=0.5)
    exact = np.broadcast_to(
        (
            reference
            + amplitude * mode * _phi(final_time, omega)
        )[:, None, None],
        cv.shape,
    )
    return relative_rms_error(result.final_temperature, exact, amplitude)


def test_spherical_convection_mms_spatial_order():
    errors = [
        _spherical_convection_steady_error(nr) for nr in (10, 20, 40, 80, 160)
    ]
    assert errors[-1] < 5e-5
    assert observed_order(errors) > 1.9


def test_spherical_convection_transient_mms_spatial_order():
    errors = [
        _spherical_convection_transient_error(nr, 600, 6.0, 1.5)
        for nr in (10, 20, 40, 80)
    ]
    assert errors[-1] < 2e-4
    assert observed_order(errors) > 1.9


def test_spherical_convection_mms_temporal_order():
    errors = [
        _spherical_convection_transient_error(320, n_steps, 12.0, 1.0)
        for n_steps in (20, 40, 80, 160)
    ]
    assert errors[-1] < 1e-4
    assert observed_order(errors) > 1.85


# ------------------------------------------------------------
# Radiation boundary
# ------------------------------------------------------------

def _radiation_steady_error(n):
    """Steady MMS whose emissivity follows from the surface balance.

    T_m(x) = T_surr + B cos(beta x) has zero gradient at x = 0 (insulated)
    and, at x = L with beta L = pi/4, the outward conductive flux
    -k T_m'(L) equals eps sigma (T_m(L)^4 - T_surr^4) for the eps returned
    alongside the error.
    """
    length, reference, amplitude = 1.0, 300.0, 50.0
    conductivity = 0.5
    beta = 0.25 * np.pi / length
    surface = reference + amplitude * np.cos(beta * length)
    emissivity = conductivity * amplitude * beta * np.sin(beta * length) / (
        SIGMA * (surface**4 - reference**4)
    )
    mesh = CartesianMesh(bounds=((0.0, length),), cells=(n,))
    cv = ControlVolume(mesh)
    x = mesh.cell_centers[0]
    exact = reference + amplitude * np.cos(beta * x)
    source = conductivity * beta**2 * amplitude * np.cos(beta * x)
    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            Insulated(0, "lower"),
            Radiation(0, "upper", emissivity, reference),
        ],
        volumetric_heat_generation=source,
    )
    error = relative_rms_error(
        problem.solve_steady(picard_tolerance=1e-10), exact, amplitude
    )
    return emissivity, error


def test_radiation_mms_spatial_order():
    results = [_radiation_steady_error(n) for n in (10, 20, 40, 80, 160)]
    emissivity = results[0][0]
    assert 0.0 < emissivity <= 1.0
    errors = [error for _, error in results]
    assert errors[-1] < 1e-5
    assert observed_order(errors) > 1.9


def _radiation_transient_error(n, n_steps):
    """Two-mode transient MMS satisfying the radiation condition exactly.

    T_m = T_surr + a(t) cos(beta x) + b(t) cos(2 beta x) with beta L = pi/4
    has zero gradient at x = 0.  The second mode vanishes at x = L, so the
    surface temperature is set by a(t) alone while b(t) is chosen at every
    instant so that -k T_m'(L, t) = eps sigma (T_m(L, t)^4 - T_surr^4).
    """
    length, reference, amplitude = 1.0, 300.0, 50.0
    conductivity, emissivity = 0.5, 0.08
    beta = 0.25 * np.pi / length
    omega, final_time = 6.0, 1.5
    cos_surface = np.cos(beta * length)
    sin_surface = np.sin(beta * length)

    def coefficients(time):
        a = amplitude * _phi(time, omega)
        da = amplitude * _dphi(time, omega)
        required = (
            emissivity
            * SIGMA
            * ((reference + cos_surface * a) ** 4 - reference**4)
            / conductivity
        )
        b = (required - a * beta * sin_surface) / (2.0 * beta)
        d_required = (
            emissivity
            * SIGMA
            * 4.0
            * (reference + cos_surface * a) ** 3
            * cos_surface
            / conductivity
        )
        db = da * (d_required - beta * sin_surface) / (2.0 * beta)
        return a, b, da, db

    mesh = CartesianMesh(bounds=((0.0, length),), cells=(n,))
    cv = ControlVolume(mesh)
    x = mesh.cell_centers[0]
    mode1 = np.cos(beta * x)
    mode2 = np.cos(2.0 * beta * x)

    def exact(time):
        a, b, _, _ = coefficients(time)
        return reference + a * mode1 + b * mode2

    def source(cv_, time):
        a, b, da, db = coefficients(time)
        dT_dt = da * mode1 + db * mode2
        d2T_dx2 = -beta**2 * a * mode1 - 4.0 * beta**2 * b * mode2
        return dT_dt - conductivity * d2T_dx2

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            Insulated(0, "lower"),
            Radiation(0, "upper", emissivity, reference),
        ],
        volumetric_heat_generation=source,
    )
    times = np.linspace(0.0, final_time, n_steps + 1)
    result = problem.advance(
        times, exact(0.0), theta=0.5, picard_tolerance=1e-10
    )
    return relative_rms_error(result.final_temperature, exact(final_time), amplitude)


def test_radiation_transient_mms_temporal_order():
    errors = [
        _radiation_transient_error(320, n_steps)
        for n_steps in (30, 60, 120, 240)
    ]
    assert errors[-1] < 2e-5
    assert observed_order(errors) > 1.9
