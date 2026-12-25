from types import SimpleNamespace

import numpy as np
import pytest

import tat.fvm.solver as solver_module
from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import solve_transient_conduction, solve_transient_conduction_steps
from tat.mesh.structured import CartesianMesh


def test_transient_solver_matches_backward_euler_solution():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    density = 2.0
    specific_heat = 3.0
    dt = 0.5

    old_temperature = np.array([400.0])

    conductance = 4.0
    ambient_temperature = 300.0

    result = solve_transient_conduction(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        boundary_conductances={
            (0, "lower"): np.array(conductance),
        },
        boundary_temperatures={
            (0, "lower"): np.array(ambient_temperature),
        },
    )

    capacitance = density * specific_heat * cv.cell_volumes[0]

    expected_temperature = (
        capacitance * old_temperature[0]
        + dt * conductance * ambient_temperature
    ) / (capacitance + dt * conductance)

    assert result.temperature.shape == cv.shape
    assert result.temperature[0] == pytest.approx(expected_temperature)
    assert result.relative_residual < 1e-12
    assert result.residual_norm < 1e-10
    assert result.matrix.shape == (1, 1)
    assert result.rhs.shape == (1,)
    assert result.condition_estimate is None


def test_transient_solver_supports_condition_estimation():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    result = solve_transient_conduction(
        cv,
        density=1.0,
        specific_heat=1.0,
        dt=1.0,
        old_temperature=np.array([350.0]),
        boundary_conductances={
            (0, "lower"): np.array(2.0),
        },
        boundary_temperatures={
            (0, "lower"): np.array(300.0),
        },
        estimate_condition=True,
    )

    assert result.condition_estimate is not None
    assert np.isfinite(result.condition_estimate)
    assert result.condition_estimate >= 1.0


def test_transient_solver_multiple_steps_matches_backward_euler():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    density = 2.0
    specific_heat = 3.0
    dt = 0.5
    n_steps = 4

    initial_temperature = np.array([400.0])
    conductance = 4.0
    ambient_temperature = 300.0

    result = solve_transient_conduction_steps(
        cv,
        density,
        specific_heat,
        dt,
        initial_temperature,
        n_steps,
        boundary_conductances={
            (0, "lower"): np.array(conductance),
        },
        boundary_temperatures={
            (0, "lower"): np.array(ambient_temperature),
        },
        t0=2.0,
        check_residuals=True,
    )

    capacitance = density * specific_heat * cv.cell_volumes[0]
    expected = [initial_temperature[0]]

    for _ in range(n_steps):
        next_temperature = (
            capacitance * expected[-1]
            + dt * conductance * ambient_temperature
        ) / (capacitance + dt * conductance)
        expected.append(next_temperature)

    assert result.temperatures.shape == (n_steps + 1, *cv.shape)
    assert result.times == pytest.approx(2.0 + dt * np.arange(n_steps + 1))
    assert result.temperatures[:, 0] == pytest.approx(expected)
    assert np.all(result.residual_norms < 1e-10)
    assert np.all(result.relative_residuals < 1e-12)


def test_transient_solver_multiple_steps_preserves_isolated_temperature():
    mesh = CartesianMesh(bounds=((0.0, 2.0),), cells=(2,))
    cv = ControlVolume(mesh)

    initial_temperature = np.array([350.0, 350.0])

    result = solve_transient_conduction_steps(
        cv,
        density=1000.0,
        specific_heat=2000.0,
        dt=0.5,
        initial_temperature=initial_temperature,
        n_steps=5,
        internal_conductances={0: np.array([3.0])},
        check_residuals=True,
    )

    assert result.temperatures.shape == (6, 2)
    assert result.temperatures == pytest.approx(
        np.tile(initial_temperature, (6, 1))
    )
    assert np.all(result.relative_residuals < 1e-12)


@pytest.mark.parametrize("n_steps", [0, -1, 1.5, True])
def test_transient_solver_rejects_invalid_step_count(n_steps):
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError, match="n_steps"):
        solve_transient_conduction_steps(
            cv,
            density=1.0,
            specific_heat=1.0,
            dt=1.0,
            initial_temperature=np.array([300.0]),
            n_steps=n_steps,
        )

def test_multi_step_transient_solver_conserves_internal_energy():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
    )
    cv = ControlVolume(mesh)

    density = 1000.0
    specific_heat = 2000.0
    dt = 0.5

    old_temperature = np.array([400.0, 300.0, 350.0])

    result = solve_transient_conduction_steps(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        n_steps=10,
        internal_conductances={
            0: np.array([2.0, 3.0]),
        },
        check_residuals=True,
    )

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (result.temperatures[-1] - old_temperature)
    )

    assert result.temperatures.shape == (11, *cv.shape)
    assert abs(energy_change) < 1e-6
    assert np.max(
        np.abs(result.temperatures[-1] - old_temperature)
    ) > 1e-6
    assert np.max(result.relative_residuals) < 1e-12

def test_multi_step_transient_solver_conserves_boundary_energy_balance():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    density = 1000.0
    specific_heat = 2000.0
    dt = 0.5
    n_steps = 10

    old_temperature = np.array([350.0, 300.0])

    lower_conductance = 2.0
    upper_conductance = 4.0
    lower_temperature = 400.0
    upper_temperature = 250.0

    result = solve_transient_conduction_steps(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        n_steps=n_steps,
        internal_conductances={
            0: np.array([3.0]),
        },
        boundary_conductances={
            (0, "lower"): np.array(lower_conductance),
            (0, "upper"): np.array(upper_conductance),
        },
        boundary_temperatures={
            (0, "lower"): np.array(lower_temperature),
            (0, "upper"): np.array(upper_temperature),
        },
        check_residuals=True,
    )

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (result.temperatures[-1] - old_temperature)
    )

    boundary_energy = 0.0

    for temperature in result.temperatures[1:]:
        boundary_energy += dt * (
            lower_conductance * (lower_temperature - temperature[0])
            + upper_conductance * (upper_temperature - temperature[-1])
        )

    assert result.temperatures.shape == (n_steps + 1, *cv.shape)
    assert energy_change == pytest.approx(
        boundary_energy,
        rel=1e-8,
        abs=1e-7,
    )
    assert np.max(result.relative_residuals) < 1e-12

def test_multi_step_transient_solver_conserves_heat_flux_energy():
    mesh = CartesianMesh(
        bounds=((0.0, 2.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    density = 1000.0
    specific_heat = 2000.0
    dt = 0.5
    n_steps = 10

    old_temperature = np.array([300.0, 350.0])

    lower_flux = 100.0
    upper_flux = 50.0

    result = solve_transient_conduction_steps(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        n_steps=n_steps,
        internal_conductances={
            0: np.array([3.0]),
        },
        inward_heat_fluxes={
            (0, "lower"): np.array(lower_flux),
            (0, "upper"): np.array(upper_flux),
        },
        check_residuals=True,
    )

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (result.temperatures[-1] - old_temperature)
    )

    _, lower_face = cv.boundary_face_slices(0, "lower")
    _, upper_face = cv.boundary_face_slices(0, "upper")

    input_energy = n_steps * dt * (
        lower_flux * np.sum(cv.face_areas[0][lower_face])
        + upper_flux * np.sum(cv.face_areas[0][upper_face])
    )

    assert energy_change == pytest.approx(
        input_energy,
        rel=1e-8,
        abs=1e-6,
    )
    assert np.max(result.relative_residuals) < 1e-12

def test_multi_step_transient_solver_conserves_generated_energy():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
    )
    cv = ControlVolume(mesh)

    density = 1000.0
    specific_heat = 2000.0
    dt = 0.5
    n_steps = 10

    old_temperature = np.array([300.0, 350.0, 400.0])

    heat_generation = np.array([100.0, 200.0, 150.0])

    result = solve_transient_conduction_steps(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        n_steps=n_steps,
        internal_conductances={
            0: np.array([2.0, 3.0]),
        },
        volumetric_heat_generation=heat_generation,
        check_residuals=True,
    )

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (result.temperatures[-1] - old_temperature)
    )

    generated_energy = n_steps * dt * np.sum(
        heat_generation * cv.cell_volumes
    )

    assert energy_change == pytest.approx(
        generated_energy,
        rel=1e-8,
        abs=1e-6,
    )
    assert np.max(result.relative_residuals) < 1e-12

def test_multi_step_transient_solver_conserves_periodic_energy():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
        periodic_axes=(True,),
    )
    cv = ControlVolume(mesh)

    density = 1000.0
    specific_heat = 2000.0
    dt = 0.5
    n_steps = 10

    old_temperature = np.array([400.0, 300.0, 350.0])

    result = solve_transient_conduction_steps(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        n_steps=n_steps,
        internal_conductances={
            0: np.array([2.0, 3.0]),
        },
        periodic_conductances={
            0: np.array(4.0),
        },
        check_residuals=True,
    )

    capacitance = density * specific_heat * cv.cell_volumes

    energy_change = np.sum(
        capacitance * (result.temperatures[-1] - old_temperature)
    )

    assert abs(energy_change) < 1e-6
    assert np.max(
        np.abs(result.temperatures[-1] - old_temperature)
    ) > 1e-6
    assert np.max(result.relative_residuals) < 1e-12

def test_transient_solver_temporal_convergence_and_analytical_accuracy():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(1,),
    )
    cv = ControlVolume(mesh)

    density = 2.0
    specific_heat = 3.0
    capacitance = density * specific_heat * cv.cell_volumes[0]

    initial_temperature = 400.0
    ambient_temperature = 300.0
    conductance = 4.0
    final_time = 2.0

    time_steps = [0.25, 0.125, 0.0625]

    exact_temperature = ambient_temperature + (
        initial_temperature - ambient_temperature
    ) * np.exp(-conductance * final_time / capacitance)

    numerical_temperatures = []
    errors = []

    for dt in time_steps:
        n_steps = round(final_time / dt)

        result = solve_transient_conduction_steps(
            cv,
            density,
            specific_heat,
            dt,
            np.array([initial_temperature]),
            n_steps=n_steps,
            boundary_conductances={
                (0, "lower"): np.array(conductance),
            },
            boundary_temperatures={
                (0, "lower"): np.array(ambient_temperature),
            },
        check_residuals=True,
    )

        numerical_temperature = result.temperatures[-1, 0]

        numerical_temperatures.append(numerical_temperature)
        errors.append(abs(numerical_temperature - exact_temperature))

        assert result.temperatures.shape == (n_steps + 1, *cv.shape)
        assert np.max(result.relative_residuals) < 1e-12

    # Analytical accuracy
    assert errors[-1] < errors[0]

    # First-order temporal convergence of backward Euler
    error_ratios = [
        errors[i] / errors[i + 1]
        for i in range(len(errors) - 1)
    ]

    for ratio in error_ratios:
        assert 1.8 < ratio < 2.2

    # Time-step sensitivity
    assert (
        abs(numerical_temperatures[0] - numerical_temperatures[1])
        >
        abs(numerical_temperatures[1] - numerical_temperatures[2])
    )

def test_transient_time_series_result_accessors():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    initial_temperature = np.array([400.0, 300.0])

    result = solve_transient_conduction_steps(
        cv,
        density=1000.0,
        specific_heat=2000.0,
        dt=0.5,
        initial_temperature=initial_temperature,
        n_steps=4,
        internal_conductances={
            0: np.array([3.0]),
        },
    )

    assert result.n_steps == 4
    assert result.times.shape == (5,)
    assert result.temperatures.shape == (5, *cv.shape)
    assert result.residual_norms.shape == (4,)
    assert result.relative_residuals.shape == (4,)

    assert np.array_equal(
        result.temperature_at_step(0),
        initial_temperature,
    )
    assert np.array_equal(
        result.temperature_at_step(4),
        result.final_temperature,
    )
    assert np.array_equal(
        result.final_temperature,
        result.temperatures[-1],
    )


def test_transient_time_series_result_rejects_invalid_step():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(1,),
    )
    cv = ControlVolume(mesh)

    result = solve_transient_conduction_steps(
        cv,
        density=1.0,
        specific_heat=1.0,
        dt=1.0,
        initial_temperature=np.array([350.0]),
        n_steps=2,
        boundary_conductances={
            (0, "lower"): np.array(2.0),
        },
        boundary_temperatures={
            (0, "lower"): np.array(300.0),
        },
    )

    with pytest.raises(IndexError):
        result.temperature_at_step(3)

    with pytest.raises(IndexError):
        result.temperature_at_step(-1)

    with pytest.raises(TypeError):
        result.temperature_at_step(1.5)

def test_transient_solver_can_use_iterative_cg():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(4,))
    cv = ControlVolume(mesh)
    kwargs = dict(
        density=1000.0,
        specific_heat=500.0,
        dt=0.25,
        old_temperature=np.full(cv.shape, 350.0),
        internal_conductances={0: np.array([2.0, 2.0, 2.0])},
        boundary_conductances={(0, "lower"): np.array(1.0)},
        boundary_temperatures={(0, "lower"): np.array(300.0)},
    )
    direct = solve_transient_conduction(cv, **kwargs)
    iterative = solve_transient_conduction(
        cv, **kwargs, linear_solver="cg",
        solver_options={"rtol": 1e-12, "maxiter": 100},
    )
    np.testing.assert_allclose(iterative.temperature, direct.temperature, rtol=1e-10)
    assert iterative.linear_solver == "cg"
    assert iterative.converged
    assert iterative.iterations > 0


def test_transient_time_series_reports_iterative_diagnostics():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(4,))
    cv = ControlVolume(mesh)
    result = solve_transient_conduction_steps(
        cv,
        density=1000.0,
        specific_heat=500.0,
        dt=0.25,
        initial_temperature=np.full(cv.shape, 350.0),
        n_steps=3,
        internal_conductances={0: np.array([2.0, 2.0, 2.0])},
        boundary_conductances={(0, "lower"): np.array(1.0)},
        boundary_temperatures={(0, "lower"): np.array(300.0)},
        linear_solver="cg",
        solver_options={"rtol": 1e-12, "maxiter": 100},
    )
    assert result.iterations.shape == (3,)
    assert result.converged.shape == (3,)
    assert np.all(result.converged)
    assert np.all(result.iterations > 0)




# ============================================================
# Batch 3: Transient iterative solver integration
# ============================================================


def make_iterative_test_problem():
    """Create a small, symmetric positive-definite thermal system."""
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(4,),
    )
    cv = ControlVolume(mesh)

    kwargs = dict(
        density=1000.0,
        specific_heat=500.0,
        dt=0.25,
        old_temperature=np.array([350.0, 340.0, 330.0, 320.0]),
        internal_conductances={
            0: np.array([2.0, 2.0, 2.0]),
        },
        boundary_conductances={
            (0, "lower"): np.array(1.0),
            (0, "upper"): np.array(1.5),
        },
        boundary_temperatures={
            (0, "lower"): np.array(300.0),
            (0, "upper"): np.array(310.0),
        },
    )

    return cv, kwargs


# ------------------------------------------------------------
# A. All iterative methods through the transient API
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "method",
    ["cg", "gmres", "bicgstab", "minres"],
)
def test_transient_iterative_methods_match_direct(method):
    cv, kwargs = make_iterative_test_problem()

    direct = solve_transient_conduction(
        cv,
        **kwargs,
        linear_solver="direct",
    )

    iterative = solve_transient_conduction(
        cv,
        **kwargs,
        linear_solver=method,
        solver_options={
            "rtol": 1e-11,
            "atol": 0.0,
            "maxiter": 1000,
            "track_residual_history": True,
        },
    )

    assert iterative.linear_solver == method
    assert iterative.converged

    np.testing.assert_allclose(
        iterative.temperature,
        direct.temperature,
        rtol=1e-9,
        atol=1e-10,
    )

    # assert iterative.residual_norm < 1e-8
    assert iterative.relative_residual < 1e-10
    assert iterative.condition_estimate is None
    assert iterative.residual_history is not None
    assert np.all(np.isfinite(iterative.residual_history))
    assert iterative.residual_history.size == iterative.iterations


# ------------------------------------------------------------
# B. Independent transient residual verification
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "method",
    ["cg", "gmres", "bicgstab", "minres"],
)
def test_transient_iterative_reports_true_residual(method):
    cv, kwargs = make_iterative_test_problem()

    result = solve_transient_conduction(
        cv,
        **kwargs,
        linear_solver=method,
        solver_options={
            "rtol": 1e-11,
            "atol": 0.0,
            "maxiter": 1000,
        },
    )

    residual = result.rhs - result.matrix @ result.temperature.ravel()

    expected_norm = np.linalg.norm(residual)
    rhs_norm = np.linalg.norm(result.rhs)

    expected_relative = (
        expected_norm / rhs_norm if rhs_norm > 0.0 else expected_norm
    )

    assert result.residual_norm == pytest.approx(
        expected_norm,
        rel=1e-9,
        abs=1e-12,
    )

    assert result.relative_residual == pytest.approx(
        expected_relative,
        rel=1e-9,
        abs=1e-12,
    )


# ------------------------------------------------------------
# C. Iterative multi-step transient integration
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "method",
    ["cg", "gmres", "bicgstab", "minres"],
)
def test_transient_multiple_steps_with_iterative_solver(method):
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(4,),
    )
    cv = ControlVolume(mesh)

    initial_temperature = np.array([350.0, 340.0, 330.0, 320.0])

    common = dict(
        density=1000.0,
        specific_heat=500.0,
        dt=0.25,
        initial_temperature=initial_temperature,
        n_steps=5,
        internal_conductances={
            0: np.array([2.0, 2.0, 2.0]),
        },
        boundary_conductances={
            (0, "lower"): np.array(1.0),
            (0, "upper"): np.array(1.5),
        },
        boundary_temperatures={
            (0, "lower"): np.array(300.0),
            (0, "upper"): np.array(310.0),
        },
    )

    direct = solve_transient_conduction_steps(
        cv,
        **common,
    )

    iterative = solve_transient_conduction_steps(
        cv,
        **common,
        linear_solver=method,
        solver_options={
            "rtol": 1e-11,
            "atol": 0.0,
            "maxiter": 1000,
        },
    )

    assert iterative.temperatures.shape == (6, *cv.shape)
    assert iterative.converged.shape == (5,)
    assert iterative.iterations.shape == (5,)

    assert np.all(iterative.converged)

    np.testing.assert_allclose(
        iterative.temperatures,
        direct.temperatures,
        rtol=1e-9,
        atol=1e-9,
    )

    assert np.all(np.isfinite(iterative.residual_norms))
    assert np.all(np.isfinite(iterative.relative_residuals))


# ------------------------------------------------------------
# D. Solver options propagation
# ------------------------------------------------------------

def test_transient_solver_propagates_iterative_options(monkeypatch):
    cv, kwargs = make_iterative_test_problem()

    original_solve_iterative = solver_module.solve_iterative
    captured = {}

    def recording_solver(matrix, rhs, **options):
        captured.update(options)
        return original_solve_iterative(matrix, rhs, **options)

    monkeypatch.setattr(
        solver_module,
        "solve_iterative",
        recording_solver,
    )

    options = {
        "rtol": 1e-10,
        "atol": 1e-12,
        "maxiter": 500,
    }

    result = solve_transient_conduction(
        cv,
        **kwargs,
        linear_solver="gmres",
        solver_options=options,
    )

    assert result.converged
    assert captured["method"] == "gmres"
    assert captured["rtol"] == options["rtol"]
    assert captured["atol"] == options["atol"]
    assert captured["maxiter"] == options["maxiter"]


# ------------------------------------------------------------
# E. Solver configuration validation
# ------------------------------------------------------------

@pytest.mark.parametrize(
    "solver_options",
    [
        [],
        "invalid",
        123,
    ],
)
def test_transient_rejects_invalid_solver_options_type(solver_options):
    cv, kwargs = make_iterative_test_problem()

    with pytest.raises(TypeError, match="solver_options"):
        solve_transient_conduction(
            cv,
            **kwargs,
            solver_options=solver_options,
        )


def test_transient_direct_solver_rejects_iterative_options():
    cv, kwargs = make_iterative_test_problem()

    with pytest.raises(ValueError, match="only used by iterative"):
        solve_transient_conduction(
            cv,
            **kwargs,
            linear_solver="direct",
            solver_options={"rtol": 1e-8},
        )


def test_transient_iterative_solver_rejects_condition_estimation():
    cv, kwargs = make_iterative_test_problem()

    with pytest.raises(ValueError, match="only for the direct solver"):
        solve_transient_conduction(
            cv,
            **kwargs,
            linear_solver="cg",
            estimate_condition=True,
        )


def test_transient_rejects_unknown_linear_solver():
    cv, kwargs = make_iterative_test_problem()

    with pytest.raises(ValueError, match="linear_solver"):
        solve_transient_conduction(
            cv,
            **kwargs,
            linear_solver="unknown",
        )


# ------------------------------------------------------------
# F. Non-convergence propagation
# ------------------------------------------------------------

def test_transient_propagates_iterative_nonconvergence(monkeypatch):
    cv, kwargs = make_iterative_test_problem()

    def fake_solve_iterative(matrix, rhs, **options):
        return SimpleNamespace(
            solution=np.zeros_like(rhs),
            residual_norm=1.0,
            relative_residual=1.0,
            converged=False,
            iterations=5,
            residual_history=np.array([2.0, 1.5, 1.0]),
        )

    monkeypatch.setattr(
        solver_module,
        "solve_iterative",
        fake_solve_iterative,
    )

    result = solve_transient_conduction(
        cv,
        **kwargs,
        linear_solver="cg",
    )

    assert not result.converged
    assert result.iterations == 5
    assert result.residual_norm == pytest.approx(1.0)
    assert result.relative_residual == pytest.approx(1.0)

    np.testing.assert_allclose(
        result.residual_history,
        [2.0, 1.5, 1.0],
    )


def test_transient_time_series_propagates_nonconvergence(monkeypatch):
    mesh = CartesianMesh(
        bounds=((0.0, 1.0),),
        cells=(2,),
    )
    cv = ControlVolume(mesh)

    def fake_solve_iterative(matrix, rhs, **options):
        return SimpleNamespace(
            solution=np.zeros_like(rhs),
            residual_norm=1.0,
            relative_residual=1.0,
            converged=False,
            iterations=3,
            residual_history=np.array([1.0]),
        )

    monkeypatch.setattr(
        solver_module,
        "solve_iterative",
        fake_solve_iterative,
    )

    result = solve_transient_conduction_steps(
        cv,
        density=1000.0,
        specific_heat=500.0,
        dt=0.25,
        initial_temperature=np.array([350.0, 300.0]),
        n_steps=3,
        linear_solver="cg",
    )

    assert result.converged.shape == (3,)
    assert not np.any(result.converged)

    np.testing.assert_array_equal(
        result.iterations,
        [3, 3, 3],
    )

    assert np.all(result.residual_norms == 1.0)
    assert np.all(result.relative_residuals == 1.0)


# ------------------------------------------------------------
# F. Theta scheme
# ------------------------------------------------------------

def lumped_capacitance_problem(theta):
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)
    kwargs = dict(
        cv=cv,
        density=2.0,
        specific_heat=3.0,
        dt=0.25,
        initial_temperature=np.array([400.0]),
        n_steps=4,
        boundary_conductances={(0, "lower"): np.array(4.0)},
        boundary_temperatures={(0, "lower"): np.array(300.0)},
        theta=theta,
    )
    return cv, kwargs


def exact_lumped_solution(final_time=1.0):
    # dT/dt = -g (T - T_inf) / C with C = rho cp V and V = 1
    capacitance = 2.0 * 3.0 * 1.0
    conductance = 4.0
    return 300.0 + 100.0 * np.exp(-conductance * final_time / capacitance)


def test_theta_one_matches_backward_euler_by_default():
    cv, kwargs = lumped_capacitance_problem(theta=1.0)

    explicit_theta = solve_transient_conduction_steps(**kwargs)
    default_theta = solve_transient_conduction_steps(
        **{k: v for k, v in kwargs.items() if k != "theta"}
    )

    np.testing.assert_allclose(
        explicit_theta.temperatures,
        default_theta.temperatures,
        rtol=0.0,
        atol=1e-13,
    )


def test_crank_nicolson_is_second_order_in_time():
    cv, kwargs = lumped_capacitance_problem(theta=0.5)

    final_time = 1.0
    errors = []

    for dt in (0.25, 0.125, 0.0625):
        n_steps = round(final_time / dt)
        result = solve_transient_conduction_steps(
            **{
                **kwargs,
                "dt": dt,
                "n_steps": n_steps,
            },
        check_residuals=True,
    )
        errors.append(abs(result.temperatures[-1, 0] - exact_lumped_solution()))
        assert np.max(result.relative_residuals) < 1e-12

    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]

    for ratio in ratios:
        assert 3.6 < ratio < 4.4


def test_theta_zero_gives_the_explicit_euler_step():
    cv, kwargs = lumped_capacitance_problem(theta=0.0)

    capacitance = 2.0 * 3.0 * 1.0
    conductance = 4.0
    dt = 0.25

    result = solve_transient_conduction_steps(**kwargs)
    temperature = 400.0

    for _ in range(kwargs["n_steps"]):
        temperature -= dt * conductance * (temperature - 300.0) / capacitance

    assert result.temperatures[-1, 0] == pytest.approx(temperature)


def test_theta_scheme_single_step_matches_step_driver():
    cv, kwargs = lumped_capacitance_problem(theta=0.5)

    series = solve_transient_conduction_steps(**kwargs)

    single = solve_transient_conduction(
        cv,
        density=kwargs["density"],
        specific_heat=kwargs["specific_heat"],
        dt=kwargs["dt"],
        old_temperature=kwargs["initial_temperature"],
        boundary_conductances=kwargs["boundary_conductances"],
        boundary_temperatures=kwargs["boundary_temperatures"],
        theta=0.5,
    )

    np.testing.assert_allclose(
        series.temperatures[1],
        single.temperature,
        rtol=0.0,
        atol=1e-13,
    )


@pytest.mark.parametrize("theta", [True, "0.5", None])
def test_theta_scheme_rejects_non_numeric_values(theta):
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    with pytest.raises(TypeError):
        solve_transient_conduction(
            cv,
            density=1.0,
            specific_heat=1.0,
            dt=1.0,
            old_temperature=np.array([300.0]),
            theta=theta,
        )


@pytest.mark.parametrize("theta", [-0.1, 1.5, np.nan])
def test_theta_scheme_rejects_values_outside_unit_interval(theta):
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(1,))
    cv = ControlVolume(mesh)

    with pytest.raises(ValueError):
        solve_transient_conduction(
            cv,
            density=1.0,
            specific_heat=1.0,
            dt=1.0,
            old_temperature=np.array([300.0]),
            theta=theta,
        )


def test_theta_scheme_conserves_energy_with_a_prescribed_flux():
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(10,))
    cv = ControlVolume(mesh)

    conductance = 5.0
    q = 100.0
    dt = 0.1
    n_steps = 20

    result = solve_transient_conduction_steps(
        cv,
        density=1000.0,
        specific_heat=500.0,
        dt=dt,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=n_steps,
        internal_conductances={0: np.full(9, conductance)},
        inward_heat_fluxes={(0, "lower"): np.array(q)},
        theta=0.5,
    )

    capacitance = 1000.0 * 500.0 * cv.cell_volumes[0]
    stored_energy = np.sum(
        (result.temperatures[-1] - 300.0) * capacitance
    )

    assert stored_energy == pytest.approx(q * dt * n_steps, rel=1e-9)


def test_direct_multi_step_diagnostics_are_initialised():
    """The direct driver writes no per-step iterations; the arrays must
    still be deterministic (zeros / ones), not uninitialised memory."""
    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(6,))
    cv = ControlVolume(mesh)

    result = solve_transient_conduction_steps(
        cv,
        density=1000.0,
        specific_heat=500.0,
        dt=1.0,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=4,
        internal_conductances={0: np.full(5, 50.0)},
        boundary_conductances={(0, "lower"): np.array(25.0)},
        boundary_temperatures={(0, "lower"): np.array(400.0)},
    )

    assert np.array_equal(result.iterations, np.zeros(4, dtype=int))
    assert np.array_equal(result.converged, np.ones(4, dtype=bool))


def test_theta_below_half_rejects_an_unstable_time_step():
    cv, kwargs = lumped_capacitance_problem(theta=0.0)
    unstable = dict(kwargs)
    unstable["dt"] = 100.0
    unstable["n_steps"] = 2

    with pytest.raises(ValueError, match="stability"):
        solve_transient_conduction_steps(**unstable)


def test_crank_nicolson_is_not_rejected_for_a_large_step():
    cv, kwargs = lumped_capacitance_problem(theta=0.5)
    large = dict(kwargs)
    large["dt"] = 100.0
    large["n_steps"] = 2

    result = solve_transient_conduction_steps(**large)
    assert result.temperatures.shape == (3, *cv.shape)


# ------------------------------------------------------------
# Constant-operator assembly hoisting (iterative driver)
# ------------------------------------------------------------

def _counted_assemblies(monkeypatch):
    """Count steady-conduction assemblies, wherever they are imported from."""
    import tat.fvm.assembly as assembly_module

    calls = [0]

    def make_counter(original):
        def counted(*args, **kwargs):
            calls[0] += 1
            return original(*args, **kwargs)

        return counted

    monkeypatch.setattr(
        solver_module,
        "assemble_steady_conduction_system",
        make_counter(solver_module.assemble_steady_conduction_system),
    )
    monkeypatch.setattr(
        assembly_module,
        "assemble_steady_conduction_system",
        make_counter(assembly_module.assemble_steady_conduction_system),
    )
    return calls


def test_iterative_step_driver_assembles_the_operator_once(monkeypatch):
    from tat.models import internal_conductances

    cv = ControlVolume(
        CartesianMesh(bounds=((0.0, 1.0), (0.0, 0.5)), cells=(12, 8))
    )
    kwargs = dict(
        cv=cv,
        density=7800.0,
        specific_heat=500.0,
        dt=0.05,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=10,
        internal_conductances=internal_conductances(cv, 15.0),
        boundary_conductances={(0, "lower"): np.full((1, 8), 240.0)},
        boundary_temperatures={(0, "lower"): np.full((1, 8), 400.0)},
        linear_solver="cg",
        solver_options={"rtol": 1e-12, "maxiter": 500},
    )

    calls = _counted_assemblies(monkeypatch)
    result = solve_transient_conduction_steps(**kwargs)

    assert calls[0] == 1
    assert np.all(result.converged)


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_iterative_step_driver_matches_per_step_solves_exactly(theta):
    # The hoisted driver must reproduce the previous behaviour of one
    # solve_transient_conduction call per step, bit for bit.
    from tat.models import internal_conductances

    cv = ControlVolume(
        CartesianMesh(bounds=((0.0, 1.0), (0.0, 0.5)), cells=(10, 6))
    )
    inputs = dict(
        internal_conductances=internal_conductances(cv, 15.0),
        boundary_conductances={(0, "lower"): np.full((1, 6), 240.0)},
        boundary_temperatures={(0, "lower"): np.full((1, 6), 400.0)},
    )
    options = dict(theta=theta, linear_solver="cg",
                   solver_options={"rtol": 1e-13, "maxiter": 500})

    series = solve_transient_conduction_steps(
        cv, 7800.0, 500.0, 0.05, np.full(cv.shape, 300.0), 5,
        **inputs, **options,
    )

    current = np.full(cv.shape, 300.0)
    for step in range(5):
        reference = solve_transient_conduction(
            cv, 7800.0, 500.0, 0.05, current, **inputs, **options,
        )
        current = reference.temperature
        np.testing.assert_array_equal(
            series.temperatures[step + 1], current
        )


def test_stability_guard_does_not_assemble_the_sparse_system(monkeypatch):
    # The theta < 0.5 guard reads the operator diagonal directly from the
    # conductance arrays; the driver's own assembly is the only one left.
    from tat.models import internal_conductances

    cv = ControlVolume(
        CartesianMesh(bounds=((0.0, 1.0),), cells=(10,))
    )
    kwargs = dict(
        cv=cv,
        density=1000.0,
        specific_heat=500.0,
        dt=0.1,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=3,
        internal_conductances=internal_conductances(cv, 10.0),
        boundary_conductances={(0, "lower"): np.array(200.0)},
        boundary_temperatures={(0, "lower"): np.array(400.0)},
    )

    calls = _counted_assemblies(monkeypatch)
    solve_transient_conduction_steps(**kwargs, theta=0.4)
    assert calls[0] == 1

    # The guard itself still rejects an unstable step with the same message.
    # diag(K) reaches 400 W/K next to the boundary, C/dt = 5e4/dt, so
    # theta = 0.4 is unstable from dt > 5e4 / (0.6 * 400) ~ 208 s on.
    with pytest.raises(ValueError, match="exceeds the explicit stability"):
        solve_transient_conduction_steps(
            **{**kwargs, "dt": 300.0}, theta=0.4
        )
