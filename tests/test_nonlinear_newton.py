"""Tests for the Newton nonlinear path, cp(T) enthalpy storage and Jacobians.

The analytic flux Jacobian is verified against central finite differences
of the assembled residual; Newton (Picard-primed) and Picard solutions are
checked against each other and against steady limits; the radiation face
balance is checked at non-unit face area.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from tat.boundary_conditions import (
    Convection,
    Insulated,
    PrescribedTemperature,
    Radiation,
    assemble_boundary_inputs,
)
from tat.fvm.assembly import assemble_steady_conduction_system
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import boundary_face_conductance
from tat.mesh.structured import CartesianMesh, SphericalMesh
from tat.models import ConductionProblem, periodic_conductances
from tat.properties import (
    CallableProperty,
    ConstantProperty,
    TabulatedProperty,
    evaluate_property_derivative,
    evaluate_property_enthalpy_difference,
)


def k_cubic(temperature):
    return (1.0 + (temperature - 300.0) / 200.0) ** 3


def k_brutal(temperature):
    return 1.0 + (temperature - 300.0) / 200.0 + 0.002 * (temperature - 300.0) ** 2


def slab(cells=12, length=0.1):
    return ControlVolume(CartesianMesh(bounds=((0.0, length),), cells=(cells,)))


def system_at(problem, field, time=None):
    """Assemble (K, q) at a field, as the drivers do."""
    conductivity = problem._conductivity(field)
    surface = {
        (axis, side): field[problem.cv.boundary_face_slices(axis, side)[0]]
        for axis in range(problem.cv.ndim)
        for side in ("lower", "upper")
    }
    boundary_conductances, boundary_temperatures, inward_fluxes = (
        assemble_boundary_inputs(
            problem.cv,
            conductivity,
            problem.boundary_conditions,
            time=time,
            surface_temperature=surface,
        )
    )
    return assemble_steady_conduction_system(
        problem.cv,
        internal_conductances=problem._internal(conductivity),
        boundary_conductances=boundary_conductances or None,
        boundary_temperatures=boundary_temperatures or None,
        inward_heat_fluxes=inward_fluxes or None,
        periodic_conductances=periodic_conductances(problem.cv, conductivity)
        or None,
        volumetric_heat_generation=problem.volumetric_heat_generation
        if not callable(problem.volumetric_heat_generation)
        else 0.0,
    )


# ---------------------------------------------------------------------------
# Property derivatives and enthalpy differences
# ---------------------------------------------------------------------------

def test_property_derivative_dispatch():
    temperature = np.array([250.0, 300.0, 350.0, 400.0])

    assert np.allclose(
        evaluate_property_derivative(ConstantProperty(2.0), temperature), 0.0
    )
    assert np.allclose(evaluate_property_derivative(3.0, temperature), 0.0)
    assert np.allclose(
        evaluate_property_derivative(np.full(4, 2.0), temperature), 0.0
    )

    tabulated = TabulatedProperty(
        [250.0, 300.0, 400.0], [400.0, 500.0, 900.0], name="cp"
    )
    derivative = tabulated.evaluate_derivative(
        np.array([200.0, 275.0, 350.0, 450.0])
    )
    assert np.allclose(derivative, [0.0, 2.0, 4.0, 0.0])

    analytic = CallableProperty(
        lambda t: 400.0 + 0.1 * t + 1e-4 * t**2,
        derivative=lambda t: 0.1 + 2e-4 * t,
    )
    assert np.allclose(
        evaluate_property_derivative(analytic, temperature), 0.1 + 2e-4 * temperature
    )

    numeric = CallableProperty(k_brutal)
    expected = 1.0 / 200.0 + 0.004 * (temperature - 300.0)
    assert np.max(np.abs(evaluate_property_derivative(numeric, temperature) - expected)) < 1e-9


def test_enthalpy_difference_tabulated_is_exact():
    tabulated = TabulatedProperty(
        [250.0, 300.0, 400.0], [400.0, 500.0, 900.0], name="cp"
    )
    for old, new in [(200.0, 450.0), (260.0, 380.0), (450.0, 200.0), (300.0, 300.0)]:
        got = float(
            tabulated.enthalpy_difference(np.array([old]), np.array([new]))[0]
        )
        reference, _ = quad(
            lambda t: float(tabulated.evaluate(np.array([t]))[0]),
            old,
            new,
            points=[250.0, 300.0, 400.0],
        )
        assert abs(got - reference) < 1e-8 * max(1.0, abs(reference))


def test_enthalpy_difference_callable_matches_quadrature():
    cp = CallableProperty(lambda t: 400.0 + 0.1 * t + 1e-4 * t**2, name="cp")
    for old, new in [(250.0, 420.0), (400.0, 290.0)]:
        got = float(
            evaluate_property_enthalpy_difference(
                cp, np.array([old]), np.array([new])
            )[0]
        )
        reference, _ = quad(lambda t: 400.0 + 0.1 * t + 1e-4 * t**2, old, new)
        assert abs(got - reference) < 1e-8 * max(1.0, abs(reference))

    constant = evaluate_property_enthalpy_difference(
        ConstantProperty(500.0), 300.0, np.array([300.0, 400.0])
    )
    assert np.allclose(constant, [0.0, 50000.0])


# ---------------------------------------------------------------------------
# Analytic flux Jacobian vs finite differences
# ---------------------------------------------------------------------------

def _jacobian_fd_errors(problem, time=None, seed=3):
    rng = np.random.default_rng(seed)
    field = 350.0 + rng.normal(0.0, 40.0, problem.cv.shape)
    direction = rng.normal(size=problem.cv.shape)
    reference = 320.0 + rng.normal(0.0, 40.0, problem.cv.shape)
    eps = 1e-6

    def residual(trial, use_field):
        conduction, source = system_at(problem, trial, time=time)
        return conduction @ use_field.ravel() - source

    def fd_mix(use_field):
        above = residual(field + eps * direction, use_field)
        below = residual(field - eps * direction, use_field)
        return (above - below) / (2.0 * eps)

    def fd_phi():
        above = residual(
            field + eps * direction, field + eps * direction
        )
        below = residual(
            field - eps * direction, field - eps * direction
        )
        return (above - below) / (2.0 * eps)

    jac_phi = problem._flux_jacobian(field, time=time)
    jac_mix = problem._flux_jacobian(field, time=time, reference=reference)
    phi_fd = fd_phi()
    mix_fd = fd_mix(reference)
    err_phi = np.linalg.norm(jac_phi @ direction.ravel() - phi_fd) / np.linalg.norm(
        phi_fd
    )
    err_mix = np.linalg.norm(
        jac_mix @ direction.ravel() - mix_fd
    ) / np.linalg.norm(mix_fd)
    return err_phi, err_mix


def test_flux_jacobian_matches_finite_differences():
    cv = ControlVolume(
        CartesianMesh(
            bounds=((0.0, 0.1), (0.0, 0.1)),
            cells=(7, 6),
            periodic_axes=(False, True),
        )
    )
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(k_cubic),
        density=8000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", lambda t: 500.0 + 5.0 * t),
            Radiation(0, "upper", 0.85, lambda t: 300.0 + 2.0 * t),
        ],
        contact_resistance={0: 0.002, 1: 0.001},
    )
    err_phi, err_mix = _jacobian_fd_errors(problem, time=3.0)
    assert err_phi < 1e-6
    assert err_mix < 1e-6


def test_flux_jacobian_spherical_and_convection():
    cv = ControlVolume(
        SphericalMesh(
            bounds=((0.0, 0.05), (0.0, 3.0), (0.0, 6.0)), cells=(6, 3, 4)
        )
    )
    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(k_cubic),
        density=8000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "upper", 500.0),
            Radiation(2, "upper", 0.9, 300.0),
            Convection(2, "lower", 10.0, 300.0),
            Insulated(1, "lower"),
            Insulated(1, "upper"),
        ],
    )
    err_phi, err_mix = _jacobian_fd_errors(problem)
    assert err_phi < 1e-6
    assert err_mix < 1e-6


def test_flux_jacobian_constant_conductivity_is_the_operator():
    problem = ConductionProblem(
        slab(),
        conductivity=2.5,
        density=8000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 500.0),
            Convection(0, "upper", 15.0, 300.0),
        ],
    )
    field = np.linspace(300.0, 450.0, problem.cv.cell_ids.size)
    conduction, _ = system_at(problem, field)
    difference = (problem._flux_jacobian(field) - conduction).toarray()
    assert np.max(np.abs(difference)) < 1e-12


# ---------------------------------------------------------------------------
# Radiation face balance at non-unit area (regression)
# ---------------------------------------------------------------------------

def test_radiation_flux_at_non_unit_face_area():
    # Face area 0.1 m^2: the local balance must read
    # G_c (T_cell - T_face) = eps sigma A (T_face^4 - T_inf^4).
    cv = ControlVolume(
        CartesianMesh(bounds=((0.0, 1.0), (0.0, 0.1)), cells=(10, 1))
    )
    conductivity = 2.0
    cell_temperature = 400.0
    ambient = 300.0
    emissivity = 0.85
    sigma = 5.670374419e-8
    area = float(cv.face_areas[0][-1].ravel()[0])
    conduction = float(
        boundary_face_conductance(cv, conductivity, 0, "upper").ravel()[0]
    )

    conductances, _, _ = assemble_boundary_inputs(
        cv,
        conductivity,
        [Radiation(0, "upper", emissivity, ambient)],
        surface_temperature={(0, "upper"): np.full((1, 1), cell_temperature)},
    )
    flux = float(np.asarray(conductances[(0, "upper")]).ravel()[0]) * (
        cell_temperature - ambient
    )

    # Independent face temperature from the physical balance.
    from scipy.optimize import brentq

    face_temperature = brentq(
        lambda tf: conduction * (cell_temperature - tf)
        - emissivity * sigma * area * (tf**4 - ambient**4),
        1.0,
        2000.0,
    )
    expected = emissivity * sigma * area * (face_temperature**4 - ambient**4)
    assert abs(flux - expected) < 1e-9 * expected


# ---------------------------------------------------------------------------
# Newton vs Picard agreement
# ---------------------------------------------------------------------------

def nonlinear_slab(kfun=k_cubic):
    return ConductionProblem(
        slab(cells=24),
        conductivity=CallableProperty(kfun),
        density=8000.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 500.0),
            Radiation(0, "upper", 0.85, 300.0),
        ],
    )


def test_steady_newton_matches_picard():
    problem = nonlinear_slab()
    newton = problem.solve_steady(nonlinear_solver="newton", picard_tolerance=1e-11)
    picard = problem.solve_steady(
        nonlinear_solver="picard",
        picard_tolerance=1e-11,
        picard_max_iterations=500,
    )
    assert np.max(np.abs(newton - picard)) < 1e-8


def test_transient_newton_matches_picard_and_uses_fewer_iterations():
    problem = nonlinear_slab()
    times = np.linspace(0.0, 100.0, 21)
    for theta in (1.0, 0.5):
        newton = problem.advance(
            times, 300.0, theta=theta, nonlinear_solver="newton",
            picard_tolerance=1e-11,
        )
        picard = problem.advance(
            times, 300.0, theta=theta, nonlinear_solver="picard",
            picard_tolerance=1e-11, picard_max_iterations=500,
        )
        assert np.max(np.abs(newton.temperatures - picard.temperatures)) < 1e-8
        assert newton.converged.all() and picard.converged.all()
        assert newton.iterations.sum() < picard.iterations.sum()


def test_solve_newton_matches_picard():
    problem = nonlinear_slab()
    newton = problem.solve(
        5.0, 20, 300.0, theta=0.5, nonlinear_solver="newton",
        picard_tolerance=1e-11,
    )
    picard = problem.solve(
        5.0, 20, 300.0, theta=0.5, nonlinear_solver="picard",
        picard_tolerance=1e-11, picard_max_iterations=500,
    )
    assert np.max(np.abs(newton.temperatures - picard.temperatures)) < 1e-8


def test_brutal_conductivity_newton_converges_via_priming():
    # k varies by a factor ~80 over the temperature range: undamped Newton
    # cycles on the first step, Picard priming must carry it through.
    problem = nonlinear_slab(kfun=k_brutal)
    result = problem.advance(
        np.linspace(0.0, 20.0, 5), 300.0, theta=0.5,
        nonlinear_solver="newton", picard_tolerance=1e-10,
    )
    assert result.converged.all()
    assert np.all(np.isfinite(result.temperatures))


# ---------------------------------------------------------------------------
# cp(T) enthalpy storage
# ---------------------------------------------------------------------------

def cp_slab(specific_heat):
    return ConductionProblem(
        slab(cells=16),
        conductivity=2.0,
        density=8000.0,
        specific_heat=specific_heat,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 500.0),
            Convection(0, "upper", 10.0, 300.0),
        ],
    )


def test_cp_of_t_newton_matches_picard():
    tabulated = TabulatedProperty(
        [250.0, 300.0, 400.0, 500.0], [400.0, 500.0, 700.0, 900.0], name="cp"
    )
    problem = cp_slab(tabulated)
    times = np.linspace(0.0, 300.0, 31)
    for theta in (1.0, 0.5):
        newton = problem.advance(
            times, 300.0, theta=theta, nonlinear_solver="newton",
            picard_tolerance=1e-11,
        )
        picard = problem.advance(
            times, 300.0, theta=theta, nonlinear_solver="picard",
            picard_tolerance=1e-11, picard_max_iterations=500,
        )
        assert np.max(np.abs(newton.temperatures - picard.temperatures)) < 1e-8


def test_cp_of_t_callable_solve_and_steady_limit():
    problem = cp_slab(
        CallableProperty(lambda t: 450.0 + 0.2 * (t - 300.0) + 1e-4 * (t - 300.0) ** 2)
    )
    # t = 120000 s is many diffusion times (L^2/alpha ~ 24000 s), so the
    # backward-Euler run must settle on the steady solution.
    result = problem.solve(
        300.0, 400, 300.0, theta=1.0, nonlinear_solver="newton",
        picard_tolerance=1e-11,
    )
    steady = problem.solve_steady()
    assert np.max(np.abs(result.temperatures[-1] - steady)) < 0.05


def test_cp_of_t_adaptive_matches_fixed_step():
    tabulated = TabulatedProperty(
        [250.0, 300.0, 400.0, 500.0], [400.0, 500.0, 700.0, 900.0], name="cp"
    )
    problem = cp_slab(tabulated)
    adaptive = problem.advance_adaptive(
        100.0, 300.0, rtol=1e-6, atol=1e-9, picard_tolerance=1e-11
    )
    reference = problem.advance(
        np.linspace(0.0, 100.0, 1001), 300.0, theta=0.5, picard_tolerance=1e-11
    )
    assert (
        np.max(np.abs(adaptive.temperatures[-1] - reference.temperatures[-1]))
        < 0.05
    )


def test_density_of_t_still_rejected_but_cp_of_t_accepted():
    problem = ConductionProblem(
        slab(),
        conductivity=2.0,
        density=CallableProperty(lambda t: 8000.0 + 0.0 * t),
        specific_heat=500.0,
        boundary_conditions=[PrescribedTemperature(0, "lower", 400.0)],
    )
    with pytest.raises(TypeError, match="density"):
        problem.advance(np.linspace(0.0, 1.0, 3), 300.0)

    accepted = cp_slab(TabulatedProperty([300.0, 400.0], [500.0, 600.0]))
    result = accepted.advance(np.linspace(0.0, 10.0, 3), 300.0)
    assert np.all(np.isfinite(result.temperatures))


# ---------------------------------------------------------------------------
# Solver selection and failure behaviour
# ---------------------------------------------------------------------------

class ConductanceOnlyCondition:
    """Duck-typed Dirichlet-like condition the analytic Jacobian cannot see."""

    def __init__(self, axis, side, temperature):
        self.axis = axis
        self.side = side
        self.temperature = temperature

    def conductances(self, cv, conductivity, time=None):
        return boundary_face_conductance(cv, conductivity, self.axis, self.side)

    def temperature_field(self, cv, time=None):
        cell, face = cv.boundary_face_slices(self.axis, self.side)
        return np.full(cv.face_areas[self.axis][face].shape, self.temperature)


def test_custom_conductance_condition_falls_back_to_picard():
    problem = ConductionProblem(
        slab(),
        conductivity=CallableProperty(k_cubic),
        density=8000.0,
        specific_heat=500.0,
        boundary_conditions=[
            ConductanceOnlyCondition(0, "lower", 500.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    auto = problem.advance(np.linspace(0.0, 10.0, 3), 300.0, picard_tolerance=1e-11)
    picard = problem.advance(
        np.linspace(0.0, 10.0, 3), 300.0, nonlinear_solver="picard",
        picard_tolerance=1e-11, picard_max_iterations=500,
    )
    assert np.max(np.abs(auto.temperatures - picard.temperatures)) < 1e-8

    with pytest.raises(ValueError, match="analytic Jacobian"):
        problem.advance(
            np.linspace(0.0, 10.0, 3), 300.0, nonlinear_solver="newton"
        )


def test_explicit_newton_rejects_symmetric_only_linear_solver():
    problem = nonlinear_slab()
    with pytest.raises(ValueError, match="symmetric"):
        problem.advance(
            np.linspace(0.0, 10.0, 3), 300.0, nonlinear_solver="newton",
            linear_solver="cg",
        )
    # ``auto`` respects the requested CG solve by staying with Picard.
    result = problem.advance(
        np.linspace(0.0, 10.0, 3), 300.0, linear_solver="cg",
        picard_tolerance=1e-10,
    )
    assert np.all(np.isfinite(result.temperatures))


def test_unknown_nonlinear_solver_rejected():
    problem = nonlinear_slab()
    with pytest.raises(ValueError, match="nonlinear_solver"):
        problem.advance(
            np.linspace(0.0, 10.0, 3), 300.0, nonlinear_solver="jfnk"
        )
    with pytest.raises(ValueError, match="nonlinear_solver"):
        problem.solve_steady(nonlinear_solver="bogus")


def test_explicit_newton_failure_raises_with_guidance():
    problem = nonlinear_slab(kfun=k_brutal)
    with pytest.raises(RuntimeError, match="did not converge"):
        problem.advance(
            np.linspace(0.0, 5.0, 2), 300.0, theta=0.5,
            nonlinear_solver="newton", picard_max_iterations=2,
        )


def test_rannacher_with_newton_matches_picard():
    problem = nonlinear_slab()
    times = np.linspace(0.0, 20.0, 6)
    newton = problem.advance(
        times, 300.0, theta=0.5, rannacher_steps=2,
        nonlinear_solver="newton", picard_tolerance=1e-11,
    )
    picard = problem.advance(
        times, 300.0, theta=0.5, rannacher_steps=2,
        nonlinear_solver="picard", picard_tolerance=1e-11,
        picard_max_iterations=500,
    )
    assert np.max(np.abs(newton.temperatures - picard.temperatures)) < 1e-8
