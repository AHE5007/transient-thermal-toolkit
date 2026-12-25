import numpy as np
import pytest

from examples.benchmark_iterative_scalability_2d import (
    calculate_error_metrics,
    solver_configurations,
)


def test_error_metrics_for_exact_solution():

    reference = np.array([
        [300.0, 350.0],
        [375.0, 400.0],
    ])

    numerical = reference.copy()

    metrics = calculate_error_metrics(
        numerical,
        reference,
    )

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["max_abs_error"] == pytest.approx(0.0)


def test_error_metrics_for_known_error():

    reference = np.array([1.0, 2.0, 3.0])
    numerical = np.array([2.0, 2.0, 5.0])

    metrics = calculate_error_metrics(
        numerical,
        reference,
    )

    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(
        np.sqrt(5.0 / 3.0)
    )
    assert metrics["max_abs_error"] == pytest.approx(2.0)


def test_solver_configuration_names():

    configs = solver_configurations()

    names = [config["name"] for config in configs]

    assert names == [
        "direct",
        "cg",
        "cg_jacobi",
        "gmres_ilu",
        "cg_amg",
    ]


def test_cg_jacobi_configuration():

    configs = solver_configurations()

    config = next(
        config for config in configs
        if config["name"] == "cg_jacobi"
    )

    assert config["linear_solver"] == "cg"
    assert config["preconditioner"] == "jacobi"
    assert config["preconditioner_factory"] is not None
    assert config["options"]["rtol"] == pytest.approx(1e-8)


def test_gmres_ilu_configuration():

    configs = solver_configurations()

    config = next(
        config for config in configs
        if config["name"] == "gmres_ilu"
    )

    assert config["linear_solver"] == "gmres"
    assert config["preconditioner"] == "ilu"
    assert config["preconditioner_factory"] is not None
    assert config["options"]["restart"] == 50
    assert config["options"]["rtol"] == pytest.approx(1e-8)


def test_direct_configuration_has_no_preconditioner():

    configs = solver_configurations()

    config = next(
        config for config in configs
        if config["name"] == "direct"
    )

    assert config["linear_solver"] == "direct"
    assert config["preconditioner"] == "none"
    assert config["preconditioner_factory"] is None
    assert config["options"] == {}


def test_unpreconditioned_cg_configuration():

    configs = solver_configurations()

    config = next(
        config for config in configs
        if config["name"] == "cg"
    )

    assert config["linear_solver"] == "cg"
    assert config["preconditioner"] == "none"
    assert config["preconditioner_factory"] is None
    assert config["options"]["rtol"] == pytest.approx(1e-8)
    assert config["options"]["atol"] == pytest.approx(0.0)


def test_cg_amg_configuration():
    from tat.solvers.iterative import make_amg_preconditioner

    configs = solver_configurations()

    config = next(
        config for config in configs
        if config["name"] == "cg_amg"
    )

    assert config["linear_solver"] == "cg"
    assert config["preconditioner"] == "amg"
    assert config["preconditioner_factory"] is make_amg_preconditioner
    assert config["options"]["rtol"] == pytest.approx(1e-8)
    assert config["options"]["atol"] == pytest.approx(0.0)


def test_environment_report_names_the_stack():
    from tat.benchmarks import environment_report

    report = environment_report()

    assert "Python" in report
    assert "NumPy" in report
    assert "SciPy" in report
    assert "PyAMG" in report  # installed version or an explicit absence note
