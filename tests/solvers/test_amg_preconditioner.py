"""Tests for the AMG preconditioner and the preconditioner resolver.

The resolver is what lets a driver accept ``solver_options=
{"preconditioner": "amg"}`` (built once per matrix) alongside the
historical explicit ``M`` operator.  AMG tests skip when PyAMG is not
installed (it is an optional ``tat[amg]`` dependency); the validation
and resolver-plumbing tests run either way.
"""

import importlib.util
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

import tat.solvers.iterative as iterative_module
from tat.benchmarks import solver_configurations
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.solvers import (
    make_amg_preconditioner,
    make_preconditioner,
    resolve_preconditioner,
    solve_iterative,
)
from tat.solvers.iterative import make_jacobi_preconditioner

HAS_PYAMG = importlib.util.find_spec("pyamg") is not None
requires_pyamg = pytest.mark.skipif(
    not HAS_PYAMG, reason="PyAMG not installed (optional tat[amg] extra)"
)


def spd_system():
    matrix = csr_matrix([
        [4.0, -1.0, 0.0],
        [-1.0, 4.0, -1.0],
        [0.0, -1.0, 3.0],
    ])
    expected = np.array([1.0, 2.0, -1.0])
    return matrix, matrix @ expected, expected


def laplacian_3d(n):
    """5-point-per-axis (7-point) 3D Poisson matrix on an n^3 grid."""
    nn = n**3
    main = np.full(nn, 6.0)
    off = np.full(nn - 1, -1.0)
    off[n - 1 :: n] = 0.0
    off[(n * n) - 1 :: n * n] = 0.0
    second = np.full(nn - n * n, -1.0)
    return diags(
        [main, off, off, second, second], [0, 1, -1, n * n, -n * n], format="csr"
    )


# ----------------------------------------------------------------------
# make_amg_preconditioner validation (no PyAMG needed)
# ----------------------------------------------------------------------

def test_amg_rejects_dense_matrix():
    with pytest.raises(TypeError):
        make_amg_preconditioner(np.eye(3))


def test_amg_rejects_nonsquare_matrix():
    with pytest.raises(ValueError, match="square"):
        make_amg_preconditioner(csr_matrix(np.ones((2, 3))))


def test_amg_rejects_empty_matrix():
    with pytest.raises(ValueError, match="empty"):
        make_amg_preconditioner(csr_matrix((0, 0)))


def test_amg_rejects_nonfinite_entries():
    matrix = csr_matrix([[1.0, np.inf], [0.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        make_amg_preconditioner(matrix)


def test_amg_rejects_unknown_cycle():
    matrix, _, _ = spd_system()
    with pytest.raises(ValueError, match="cycle"):
        make_amg_preconditioner(matrix, cycle="Z")


def test_amg_without_pyamg_gives_install_hint(monkeypatch):
    matrix, _, _ = spd_system()
    monkeypatch.setitem(sys.modules, "pyamg", None)
    with pytest.raises(ImportError, match=r"pip install.*(tat\[amg\]|pyamg)"):
        make_amg_preconditioner(matrix)


# ----------------------------------------------------------------------
# make_amg_preconditioner behaviour (needs PyAMG)
# ----------------------------------------------------------------------

@requires_pyamg
def test_amg_preconditioner_solves_spd_system():
    matrix, rhs, expected = spd_system()
    preconditioner = make_amg_preconditioner(matrix)
    result = solve_iterative(matrix, rhs, method="cg", M=preconditioner, rtol=1e-11)
    np.testing.assert_allclose(result.solution, expected, rtol=1e-9, atol=1e-10)
    assert result.converged


@requires_pyamg
def test_amg_iteration_count_is_mesh_independent_in_3d():
    # CG iteration counts grow with refinement; AMG-preconditioned CG
    # counts stay essentially flat - the property that makes AMG the
    # scalable option for large 3D systems.
    counts = {}
    for n in (12, 20):
        matrix = laplacian_3d(n)
        rhs = np.ones(matrix.shape[0])
        plain = solve_iterative(matrix, rhs, method="cg", rtol=1e-10, atol=0.0)
        amg = solve_iterative(
            matrix, rhs, method="cg", M=make_amg_preconditioner(matrix),
            rtol=1e-10, atol=0.0,
        )
        assert plain.converged and amg.converged
        counts[n] = (plain.iterations, amg.iterations)

    assert counts[20][0] > counts[12][0]  # plain CG grows
    assert counts[20][1] <= counts[12][1] + 4  # AMG stays flat
    assert counts[20][1] < counts[20][0] // 2


# ----------------------------------------------------------------------
# make_preconditioner dispatch
# ----------------------------------------------------------------------

def test_make_preconditioner_dispatches_by_name():
    matrix, _, _ = spd_system()
    jacobi = make_preconditioner("jacobi", matrix)
    assert jacobi is not None
    with pytest.raises(ValueError, match="preconditioner must be one of"):
        make_preconditioner("nope", matrix)


@requires_pyamg
def test_make_preconditioner_builds_amg():
    matrix, rhs, expected = spd_system()
    result = solve_iterative(
        matrix, rhs, method="cg", M=make_preconditioner("amg", matrix), rtol=1e-11
    )
    np.testing.assert_allclose(result.solution, expected, rtol=1e-9, atol=1e-10)


# ----------------------------------------------------------------------
# resolve_preconditioner plumbing (no PyAMG needed except where noted)
# ----------------------------------------------------------------------

def test_resolve_passes_explicit_preconditioner_through():
    matrix, _, _ = spd_system()
    explicit = make_jacobi_preconditioner(matrix)
    options, preconditioner = resolve_preconditioner(
        {"M": explicit, "rtol": 1e-9}, matrix
    )
    assert preconditioner is explicit
    assert options == {"rtol": 1e-9}


def test_resolve_builds_named_preconditioner_and_strips_keys():
    matrix, _, _ = spd_system()
    original = {"preconditioner": "jacobi", "rtol": 1e-9}
    options, preconditioner = resolve_preconditioner(original, matrix)
    assert preconditioner is not None
    assert options == {"rtol": 1e-9}
    # The caller's dict is not mutated.
    assert original == {"preconditioner": "jacobi", "rtol": 1e-9}


def test_resolve_rejects_both_spellings_at_once():
    matrix, _, _ = spd_system()
    explicit = make_jacobi_preconditioner(matrix)
    with pytest.raises(ValueError, match="only one of"):
        resolve_preconditioner(
            {"M": explicit, "preconditioner": "jacobi"}, matrix
        )


def test_resolve_without_preconditioner_returns_none():
    matrix, _, _ = spd_system()
    options, preconditioner = resolve_preconditioner({"rtol": 1e-9}, matrix)
    assert preconditioner is None
    assert options == {"rtol": 1e-9}
    options, preconditioner = resolve_preconditioner(None, matrix)
    assert preconditioner is None
    assert options == {}


def test_resolve_rejects_unknown_preconditioner_name():
    matrix, _, _ = spd_system()
    with pytest.raises(ValueError, match="preconditioner must be one of"):
        resolve_preconditioner({"preconditioner": "nope"}, matrix)


# ----------------------------------------------------------------------
# Benchmark configuration registry
# ----------------------------------------------------------------------

def test_solver_configurations_include_amg():
    configs = {config["name"]: config for config in solver_configurations()}
    assert "cg_amg" in configs
    config = configs["cg_amg"]
    assert config["linear_solver"] == "cg"
    assert config["preconditioner"] == "amg"
    assert config["preconditioner_factory"] is make_amg_preconditioner
    # The pre-existing configurations are unchanged.
    assert {"direct", "cg", "cg_jacobi", "gmres_ilu"} <= set(configs)


# ----------------------------------------------------------------------
# Driver integration: named preconditioner through ConductionProblem
# ----------------------------------------------------------------------

def cube_problem(n):
    mesh = CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(n, n, n))
    cv = ControlVolume(mesh)
    from tat.boundary_conditions import PrescribedTemperature

    return ConductionProblem(
        cv,
        conductivity=1.0,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 100.0),
            PrescribedTemperature(0, "upper", 0.0),
        ],
    )


@requires_pyamg
def test_steady_driver_accepts_named_amg_preconditioner():
    problem = cube_problem(12)
    direct = problem.solve_steady()
    amg = problem.solve_steady(
        linear_solver="cg",
        solver_options={"preconditioner": "amg", "rtol": 1e-11, "atol": 0.0},
    )
    np.testing.assert_allclose(amg, direct, rtol=0.0, atol=1e-6)


@requires_pyamg
def test_transient_driver_builds_named_amg_preconditioner_once(monkeypatch):
    # advance() assembles a constant operator; the AMG hierarchy should
    # be built once and reused across steps, not rebuilt per step.
    builds = []
    original = iterative_module.make_amg_preconditioner

    def counting_factory(matrix, **kwargs):
        builds.append(matrix.shape)
        return original(matrix, **kwargs)

    monkeypatch.setattr(iterative_module, "make_amg_preconditioner", counting_factory)

    problem = cube_problem(10)
    times = np.linspace(0.0, 5.0, 6)
    result = problem.advance(
        times,
        initial_temperature=50.0,
        linear_solver="cg",
        solver_options={"preconditioner": "amg", "rtol": 1e-10, "atol": 0.0},
    )
    reference = problem.advance(times, initial_temperature=50.0)
    np.testing.assert_allclose(
        result.final_temperature, reference.final_temperature, rtol=0.0, atol=1e-6
    )
    assert len(builds) == 1


def test_steady_rejects_solver_options_with_direct_solver():
    problem = cube_problem(4)
    with pytest.raises(ValueError, match="only used by iterative"):
        problem.solve_steady(solver_options={"rtol": 1e-9})


@requires_pyamg
def test_nonlinear_steady_accepts_iterative_linear_solver():
    # Temperature-dependent conductivity takes the nonlinear steady
    # path; its Picard sweeps and Jacobian solves should honour the
    # requested iterative linear solver too.
    from tat.properties import CallableProperty

    mesh = CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(10, 10, 10))
    cv = ControlVolume(mesh)
    from tat.boundary_conditions import PrescribedTemperature

    def conductivity(temp):
        return 1.0 + 0.002 * (temp - 300.0)

    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(conductivity),
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    # The Jacobian matrix is nonsymmetric for k(T); GMRES+AMG is the
    # supported iterative pairing (CG is reserved for symmetric systems).
    direct = problem.solve_steady(picard_tolerance=1e-11)
    iterative = problem.solve_steady(
        picard_tolerance=1e-11,
        linear_solver="gmres",
        solver_options={
            "preconditioner": "amg",
            "rtol": 1e-10,
            "atol": 0.0,
            "restart": 50,
        },
    )
    np.testing.assert_allclose(iterative, direct, rtol=0.0, atol=1e-5)


def test_nonlinear_steady_rejects_explicit_newton_with_cg():
    from tat.properties import CallableProperty

    mesh = CartesianMesh(bounds=((0.0, 1.0),), cells=(10,))
    cv = ControlVolume(mesh)
    from tat.boundary_conditions import PrescribedTemperature

    problem = ConductionProblem(
        cv,
        conductivity=CallableProperty(lambda t: 1.0 + 0.001 * (t - 300.0)),
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    with pytest.raises(ValueError, match="CG/MINRES"):
        problem.solve_steady(
            nonlinear_solver="newton",
            linear_solver="cg",
            solver_options={"rtol": 1e-10},
        )


def test_driver_rejects_unknown_preconditioner_name():
    problem = cube_problem(4)
    with pytest.raises(ValueError, match="preconditioner must be one of"):
        problem.solve_steady(
            linear_solver="cg",
            solver_options={"preconditioner": "nope"},
        )
