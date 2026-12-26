"""Tests for time-dependent boundary data, the advance driver, steady solve
and user-defined boundary conditions."""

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
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import boundary_face_conductance
from tat.mesh.structured import CartesianMesh, SphericalMesh
from tat.models import ConductionProblem


def slab(nx=20, length=0.1):
    return ControlVolume(CartesianMesh(bounds=((0.0, length),), cells=(nx,)))


def test_callable_temperature_is_evaluated_at_the_supplied_time():
    cv = slab()

    condition = PrescribedTemperature(0, "lower", lambda t: 300.0 + 10.0 * t)
    _, temperatures, _ = assemble_boundary_inputs(cv, 10.0, [condition], time=4.0)

    np.testing.assert_allclose(temperatures[(0, "lower")], [340.0])


def test_callable_boundary_without_a_time_is_rejected():
    cv = slab()

    condition = PrescribedTemperature(0, "lower", lambda t: 300.0 + t)

    with pytest.raises(ValueError, match="callable"):
        assemble_boundary_inputs(cv, 10.0, [condition])


def test_callable_heat_flux_and_convection_are_evaluated():
    cv = slab()

    flux = HeatFlux(0, "lower", lambda t: 100.0 * t)
    _, _, fluxes = assemble_boundary_inputs(cv, 10.0, [flux], time=2.0)
    np.testing.assert_allclose(fluxes[(0, "lower")], [200.0])

    convection = Convection(0, "upper", lambda t: 10.0 * t, lambda t: 300.0 + t)
    conductances, temperatures, _ = assemble_boundary_inputs(
        cv, 10.0, [convection], time=3.0
    )
    assert conductances[(0, "upper")].shape == temperatures[(0, "upper")].shape
    np.testing.assert_allclose(temperatures[(0, "upper")], [303.0])


def test_user_defined_boundary_condition_needs_no_library_change():
    cv = slab()

    class FixedTemperature:
        def __init__(self):
            self.axis = 0
            self.side = "lower"

        def conductances(self, cv, conductivity, time=None):
            return boundary_face_conductance(cv, conductivity, 0, "lower")

        def temperature_field(self, cv, time=None):
            return 350.0

    conductances, temperatures, _ = assemble_boundary_inputs(
        cv, 10.0, [FixedTemperature()]
    )
    assert (0, "lower") in conductances
    np.testing.assert_allclose(temperatures[(0, "lower")], [350.0])


def test_object_without_axis_and_side_is_rejected():
    with pytest.raises(TypeError):
        assemble_boundary_inputs(slab(), 10.0, [object()])


def test_negative_or_non_integer_axis_is_rejected():
    with pytest.raises(ValueError):
        PrescribedTemperature(-1, "lower", 300.0)

    with pytest.raises(TypeError):
        PrescribedTemperature(0.5, "lower", 300.0)


def test_advance_with_constant_boundary_matches_the_step_driver():
    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 400.0),
        ],
    )

    stepped = problem.solve(dt=1.0, n_steps=10, initial_temperature=300.0)
    advanced = problem.advance(np.arange(11.0), initial_temperature=300.0)

    np.testing.assert_allclose(
        advanced.temperatures, stepped.temperatures, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(advanced.times, stepped.times)


def test_advance_handles_a_ramped_boundary_temperature():
    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", lambda t: 300.0 + 10.0 * t),
            PrescribedTemperature(0, "upper", lambda t: 300.0 + 10.0 * t),
        ],
    )

    reference = problem.advance(
        np.linspace(0.0, 10.0, 4001), initial_temperature=300.0
    ).final_temperature

    errors = [
        np.max(
            np.abs(
                problem.advance(
                    np.linspace(0.0, 10.0, steps), initial_temperature=300.0
                ).final_temperature
                - reference
            )
        )
        for steps in (101, 201, 401)
    ]

    assert reference.min() > 300.0
    assert errors[1] < errors[0] and errors[2] < errors[1]


def test_advance_conserves_energy_with_a_time_dependent_flux():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(1,)))
    flux = 1.0e3
    area = cv.face_areas[0][0]

    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[
            HeatFlux(0, "lower", lambda t: flux),
            Insulated(0, "upper"),
        ],
    )

    result = problem.advance(np.linspace(0.0, 10.0, 101), initial_temperature=300.0)

    capacitance = 1000.0 * 500.0 * cv.cell_volumes[0]
    expected = flux * area * 10.0 / capacitance
    assert result.final_temperature[0] - 300.0 == pytest.approx(expected)


def test_advance_accepts_time_dependent_volumetric_source():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(1,)))

    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=1000.0,
        specific_heat=500.0,
        boundary_conditions=[Insulated(0, "lower"), Insulated(0, "upper")],
        volumetric_heat_generation=lambda cv, t: 2.0e4 * t,
    )

    result = problem.advance(np.linspace(0.0, 1.0, 51), initial_temperature=300.0)

    # Backward Euler evaluates q at the end of each interval, so the
    # stored energy is the right-endpoint sum of q*dt, not the exact integral.
    dt = 0.02
    expected = sum(2.0e4 * ((step + 1) * dt) * dt for step in range(50)) / (
        1000.0 * 500.0 * cv.cell_volumes[0]
    )
    assert result.final_temperature[0] - 300.0 == pytest.approx(expected)


def test_advance_rejects_non_increasing_times():
    cv = slab()
    problem = ConductionProblem(
        cv, conductivity=15.0, density=7800.0, specific_heat=500.0
    )

    with pytest.raises(ValueError):
        problem.advance([0.0, 1.0, 1.0], initial_temperature=300.0)

    with pytest.raises(ValueError):
        problem.advance([0.0], initial_temperature=300.0)


def test_advance_supports_an_iterative_solver():
    cv = slab(nx=8)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 400.0),
        ],
    )

    direct = problem.advance(np.arange(6.0), initial_temperature=300.0)
    iterative = problem.advance(
        np.arange(6.0),
        initial_temperature=300.0,
        linear_solver="cg",
        solver_options={"rtol": 1e-11, "maxiter": 500},
    )

    np.testing.assert_allclose(
        iterative.final_temperature, direct.final_temperature, rtol=1e-9
    )
    assert np.all(iterative.converged)
    assert np.all(iterative.iterations > 0)


def test_solve_steady_matches_the_linear_profile():
    cv = slab(nx=10)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    steady = problem.solve_steady()
    x = cv.mesh.cell_centers[0]
    np.testing.assert_allclose(steady, 400.0 - 1000.0 * x, atol=1e-10)


def test_solve_steady_handles_a_temperature_dependent_conductivity():
    from tat.properties import CallableProperty

    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 10.0 + 0.0 * t),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    steady = problem.solve_steady()
    x = cv.mesh.cell_centers[0]
    np.testing.assert_allclose(steady, 400.0 - 1000.0 * x, atol=1e-8)


def test_scalar_initial_temperature_is_accepted():
    cv = slab()
    problem = ConductionProblem(
        cv, conductivity=15.0, density=7800.0, specific_heat=500.0
    )

    result = problem.solve(dt=1.0, n_steps=2, initial_temperature=300.0)
    assert result.temperatures.shape == (3, *cv.shape)
    np.testing.assert_allclose(result.temperatures[0], 300.0)


def test_axisymmetric_mesh_volume_and_radial_profile():
    from tat.mesh.structured import AxisymmetricMesh

    mesh = AxisymmetricMesh(bounds=((0.01, 0.05), (0.0, 0.4)), cells=(40, 4))
    cv = ControlVolume(mesh)

    assert mesh.ndim == 2
    assert mesh.shape == (40, 4)
    # Per-radian volume of the annulus
    expected = 0.5 * (0.05**2 - 0.01**2) * 0.4
    assert mesh.cell_volumes.sum() == pytest.approx(expected)

    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
            Insulated(1, "lower"),
            Insulated(1, "upper"),
        ],
    )

    steady = problem.solve_steady()
    r = mesh.cell_centers[0]
    exact = 400.0 - 100.0 * np.log(r / 0.01) / np.log(5.0)

    # The radial conductances are coordinate-integrated (logarithmic), so
    # the steady logarithmic profile is reproduced to machine precision.
    assert np.max(np.abs(steady[:, 0] - exact)) < 1e-8


def test_solve_steady_rejects_time_dependent_boundary_data():
    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", lambda t: 300.0 + t),
            PrescribedTemperature(0, "upper", 400.0),
        ],
    )

    with pytest.raises(TypeError, match="time-dependent"):
        problem.solve_steady()


def test_boundary_condition_on_a_periodic_axis_is_rejected():
    from tat.mesh.structured import CartesianMesh

    cv = ControlVolume(
        CartesianMesh(
            bounds=((0.0, 1.0), (0.0, 1.0)),
            cells=(4, 4),
            periodic_axes=(False, True),
        )
    )

    with pytest.raises(ValueError, match="periodic"):
        assemble_boundary_inputs(cv, 10.0, [PrescribedTemperature(1, "lower", 400.0)])

    # The non-periodic axis is still fine.
    assemble_boundary_inputs(cv, 10.0, [PrescribedTemperature(0, "lower", 400.0)])


def test_axisymmetric_radial_face_areas_carry_the_axial_width():
    from tat.mesh.structured import AxisymmetricMesh

    mesh = AxisymmetricMesh(bounds=((0.01, 0.05), (0.0, 0.4)), cells=(4, 5))

    r_faces = mesh.face_coordinates[0]
    dz = np.diff(mesh.face_coordinates[1])

    # Per-radian radial face area is r_f * dz, not r_f.
    np.testing.assert_allclose(mesh.face_areas[0], r_faces[:, None] * dz[None, :])


def test_axisymmetric_coupled_rz_problem_converges_at_second_order():
    # T(r, z) = r^2 - 2 z^2 is harmonic in the (r, z) half-plane.  The
    # solution has genuine r-z coupling, so it is only reproduced by a
    # discretisation whose radial and axial terms are correctly scaled.
    from tat.mesh.structured import AxisymmetricMesh

    errors = []

    for n in (10, 20, 40):
        mesh = AxisymmetricMesh(bounds=((0.5, 1.5), (0.0, 1.0)), cells=(n, n))
        cv = ControlVolume(mesh)
        r = mesh.cell_centers[0][:, None]
        z = mesh.cell_centers[1][None, :]
        exact = r**2 - 2.0 * z**2

        problem = ConductionProblem(
            cv,
            conductivity=1.0,
            density=1.0,
            specific_heat=1.0,
            boundary_conditions=[
                PrescribedTemperature(
                    0, "lower", 0.25 - 2.0 * mesh.cell_centers[1][None, :] ** 2
                ),
                PrescribedTemperature(
                    0, "upper", 2.25 - 2.0 * mesh.cell_centers[1][None, :] ** 2
                ),
                PrescribedTemperature(
                    1, "lower", mesh.cell_centers[0][:, None] ** 2
                ),
                PrescribedTemperature(
                    1, "upper", mesh.cell_centers[0][:, None] ** 2 - 2.0
                ),
            ],
        )

        temperature = problem.solve_steady()
        errors.append(float(np.max(np.abs(temperature - exact))))

    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.mean(orders) > 1.9, (errors, orders)


def test_advance_crank_nicolson_is_second_order_for_time_dependent_data():
    # The theta scheme weights the operator and the source between both
    # ends of the interval, so theta = 0.5 must converge at second order
    # even with time-dependent boundary data (it used to be first order).
    cv = slab(nx=20)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", lambda t: 300.0 + 10.0 * t),
            PrescribedTemperature(0, "upper", lambda t: 300.0 + 5.0 * t),
        ],
    )

    reference = problem.advance(
        np.linspace(0.0, 2.0, 20001), initial_temperature=300.0, theta=0.5
    ).final_temperature

    for theta, expected_order in ((0.5, 2.0), (1.0, 1.0)):
        errors = []
        for steps in (40, 80, 160):
            temperature = problem.advance(
                np.linspace(0.0, 2.0, steps + 1),
                initial_temperature=300.0,
                theta=theta,
            ).final_temperature
            errors.append(float(np.max(np.abs(temperature - reference))))

        orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
        assert np.mean(orders) == pytest.approx(expected_order, abs=0.15), (
            theta,
            errors,
            orders,
        )


def test_advance_rejects_an_unstable_explicit_step():
    cv = slab()
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    # The same guard as solve(): theta < 0.5 beyond the explicit limit.
    with pytest.raises(ValueError, match="explicit stability"):
        problem.advance(np.linspace(0.0, 5.0e6, 6), initial_temperature=300.0, theta=0.0)


def test_advance_rechecks_stability_when_the_step_grows():
    # The guard uses each interval's own dt: a stable first interval does
    # not licence an unstable second one.
    cv = slab(nx=10)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    stable = problem.advance([0.0, 1.0e-3], initial_temperature=300.0, theta=0.0)
    assert np.all(np.isfinite(stable.final_temperature))

    with pytest.raises(ValueError, match="explicit stability"):
        problem.advance(
            [0.0, 1.0e-3, 1.0e-3 + 5.0e6], initial_temperature=300.0, theta=0.0
        )


def test_advance_rechecks_stability_when_the_operator_changes():
    # The guard uses the operator at the old level: a film coefficient
    # ramp that grows the boundary-cell diagonal past C/dt mid-run must
    # trip the check even though the step size never changes.
    cv = slab(nx=10)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            Convection(0, "lower", lambda t: 10.0 + 1.0e4 * t, 400.0),
            Insulated(0, "upper"),
        ],
    )

    # dt = 10 s is inside the limit while h = 10 W/(m2 K) ...
    first = problem.advance([0.0, 10.0], initial_temperature=300.0, theta=0.0)
    assert np.all(np.isfinite(first.final_temperature))

    # ... but by the second interval h has ramped to ~1e5 W/(m2 K) and
    # the same step is beyond the explicit limit.
    with pytest.raises(ValueError, match="explicit stability"):
        problem.advance([0.0, 10.0, 20.0], initial_temperature=300.0, theta=0.0)


def test_advance_accepts_picard_controls_and_validates_them():
    from tat.properties import CallableProperty

    cv = slab(nx=4)
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 15.0 + 0.05 * (t - 300.0)),
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[PrescribedTemperature(0, "lower", 400.0)],
    )

    result = problem.advance(
        np.linspace(0.0, 1.0, 6),
        300.0,
        picard_tolerance=1e-10,
        picard_max_iterations=50,
    )
    assert result.converged.all()

    with pytest.raises(ValueError, match="picard_tolerance"):
        problem.advance(np.linspace(0.0, 1.0, 3), 300.0, picard_tolerance=-1.0)
    with pytest.raises(ValueError, match="picard_max_iterations"):
        problem.advance(np.linspace(0.0, 1.0, 3), 300.0, picard_max_iterations=0)


def test_advance_never_reuses_a_stale_factor(monkeypatch):
    # The LU factor may only be reused when the assembled operator is
    # genuinely the same matrix.  Two convection boundaries whose film
    # coefficients vary in a compensating way keep the sum of the boundary
    # conductances constant (and nnz unchanged) while the matrix itself
    # changes -- the old sum/nnz signature reused a stale factor here and
    # produced silently wrong results.
    from scipy.optimize import brentq

    from tat.boundary_conditions import Convection

    cv = slab(nx=20)
    k = 15.0
    area = float(cv.face_areas[0][0])
    g_lo = float(np.ravel(boundary_face_conductance(cv, k, 0, "lower"))[0])
    g_up = float(np.ravel(boundary_face_conductance(cv, k, 0, "upper"))[0])

    def series_conductance(h, g_cond):
        convection = h * area
        return g_cond * convection / (g_cond + convection)

    g_total = series_conductance(10.0, g_lo) + series_conductance(10.0, g_up)

    def h_upper(t):
        g_lower = series_conductance(10.0 + 5.0 * t, g_lo)
        target = g_total - g_lower
        if target <= 0.0:
            return 1e-12
        return brentq(lambda h: series_conductance(h, g_up) - target, 1e-12, 1e12)

    problem = ConductionProblem(
        cv,
        conductivity=k,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            Convection(0, "lower", lambda t: 10.0 + 5.0 * t, 400.0),
            Convection(0, "upper", lambda t: h_upper(t), 300.0),
        ],
    )

    times = np.linspace(0.0, 1.0, 51)
    advanced = problem.advance(times, initial_temperature=350.0)

    # Reference: fresh assembly and factorisation at every step.
    from tat.boundary_conditions import assemble_boundary_inputs
    from tat.fvm.assembly import assemble_transient_conduction_system
    from tat.fvm.face_flux import internal_face_conductance
    from tat.solvers import solve_sparse_direct

    temperature = np.full(cv.shape, 350.0)
    dt = float(times[1] - times[0])
    for step in range(50):
        bc, bt, fl = assemble_boundary_inputs(
            cv, k, problem.boundary_conditions, time=float(times[step + 1])
        )
        matrix, rhs = assemble_transient_conduction_system(
            cv, 7800.0, 500.0, dt, temperature,
            internal_conductances={0: internal_face_conductance(cv, k, 0)},
            boundary_conductances=bc,
            boundary_temperatures=bt,
            inward_heat_fluxes=fl or None,
            theta=1.0,
        )
        temperature = solve_sparse_direct(matrix, rhs).solution.reshape(cv.shape)

    np.testing.assert_allclose(
        advanced.final_temperature, temperature, rtol=1e-10, atol=1e-12
    )


def test_advance_reuses_the_factor_across_linspace_step_sizes(monkeypatch):
    # np.linspace time levels carry last-ulp noise in their spacing; that
    # must not defeat the factor cache (it used to refactorise on more than
    # half of the steps).
    import tat.drivers as drivers_module

    calls = []
    original = drivers_module.splu

    def counting_splu(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(drivers_module, "splu", counting_splu)

    cv = slab(nx=20)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", lambda t: 400.0 + 0.0 * t),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )

    result = problem.advance(np.linspace(0.0, 5.0, 501), initial_temperature=300.0)

    assert np.all(np.isfinite(result.temperatures))
    assert len(calls) == 1


# ------------------------------------------------------------
# Rannacher startup smoothing
# ------------------------------------------------------------

def _sphere_series_dirichlet(x, fo, n_modes=300):
    """Sphere series for a prescribed surface temperature (Bi -> inf)."""
    modes = np.arange(1, n_modes + 1)
    argument = np.outer(modes * np.pi, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        profile = np.where(argument == 0.0, 1.0, np.sin(argument) / argument)
    coefficients = 2.0 * (-1.0) ** (modes + 1)
    decay = np.exp(-((modes * np.pi) ** 2) * fo)
    return np.sum(coefficients[:, None] * decay[:, None] * profile, axis=0)


def _immersion_sphere(n_cells=40):
    radius = 0.05
    mesh = SphericalMesh(
        bounds=((0.0, radius), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(n_cells, 1, 1),
    )
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=8000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "upper", 300.0),
            Insulated(1, "lower"),
            Insulated(1, "upper"),
        ],
    )
    return radius, mesh, problem


def test_rannacher_startup_damps_crank_nicolson_ringing():
    radius, mesh, problem = _immersion_sphere(40)
    diffusivity = 15.0 / (8000.0 * 500.0)
    final_time = 2.0 * radius**2 / diffusivity
    times = np.linspace(0.0, final_time, 641)

    plain = problem.advance(times, 400.0, theta=0.5)
    smooth = problem.advance(times, 400.0, theta=0.5, rannacher_steps=2)

    # Plain Crank-Nicolson rings well below the ambient temperature after
    # the sudden immersion; the Rannacher startup does not.
    assert float(np.min(plain.temperatures)) < 280.0
    assert float(np.min(smooth.temperatures)) >= 300.0 - 1e-6

    # Chart-range accuracy improves by at least an order of magnitude.
    x = mesh.cell_centers[0] / radius
    fo = diffusivity * times / radius**2
    exact = np.array(
        [300.0 + 100.0 * _sphere_series_dirichlet(x, value) for value in fo]
    )

    def chart_error(result):
        error = np.max(
            np.abs(result.temperatures[:, :, 0, 0] - exact), axis=1
        )
        return float(np.max(error[fo >= 0.01]))

    assert chart_error(smooth) < 1.0
    assert chart_error(smooth) < 0.2 * chart_error(plain)


def test_rannacher_startup_keeps_second_order_in_time():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(1,)))
    problem = ConductionProblem(
        cv,
        conductivity=2.0,
        density=2.0,
        specific_heat=3.0,
        boundary_conditions=[PrescribedTemperature(0, "lower", 300.0)],
    )
    exact = 300.0 + 100.0 * np.exp(-2.0 / 3.0)
    errors = []
    for dt in (0.2, 0.1, 0.05, 0.025):
        times = np.linspace(0.0, 1.0, int(round(1.0 / dt)) + 1)
        result = problem.advance(
            times, np.array([400.0]), theta=0.5, rannacher_steps=2
        )
        errors.append(abs(float(result.final_temperature[0]) - exact))
    orders = [
        np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)
    ]
    assert float(np.mean(orders)) > 1.9


def test_rannacher_startup_validates_options_and_aligns_diagnostics():
    cv = slab(nx=8)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 300.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    times = np.linspace(0.0, 1.0, 11)
    result = problem.advance(times, 400.0, theta=0.5, rannacher_steps=2)
    np.testing.assert_array_equal(result.times, times)
    assert result.temperatures.shape == (11, 8)
    assert result.iterations.shape == (10,)
    assert result.converged.shape == (10,)

    # A single caller interval is two backward-Euler half-steps, sampled
    # at the caller times only.
    single = problem.advance([0.0, 1.0], 400.0, theta=0.5, rannacher_steps=2)
    reference = problem.advance([0.0, 0.5, 1.0], 400.0, theta=1.0)
    np.testing.assert_allclose(
        single.temperatures, reference.temperatures[[0, 2]]
    )
    assert single.iterations.shape == (1,)

    with pytest.raises(ValueError, match="rannacher_steps"):
        problem.advance(times, 400.0, theta=1.0, rannacher_steps=2)
    with pytest.raises(ValueError, match="non-negative"):
        problem.advance(times, 400.0, theta=0.5, rannacher_steps=-1)
    with pytest.raises(TypeError, match="integer"):
        problem.advance(times, 400.0, theta=0.5, rannacher_steps=1.5)
    with pytest.raises(TypeError, match="integer"):
        problem.advance(times, 400.0, theta=0.5, rannacher_steps=True)


def test_rannacher_startup_aggregates_picard_diagnostics():
    cv = slab(nx=20)
    problem = ConductionProblem(
        cv,
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 300.0),
            Radiation(0, "upper", 0.9, 300.0),
        ],
    )
    result = problem.advance(
        np.linspace(0.0, 20.0, 101),
        400.0,
        theta=0.5,
        rannacher_steps=2,
        picard_tolerance=1e-10,
    )
    assert result.converged.all()
    # The first caller step aggregates both backward-Euler substeps.
    assert result.iterations[0] >= result.iterations[1] > 0
