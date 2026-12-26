"""Head-to-head benchmark: this toolkit vs FiPy on exact-reference problems.

Three one-dimensional problems with independent exact solutions are
solved with both codes on identical grids, and the error at the cell
centres and the wall time are reported side by side:

1. transient linear conduction (slab, Dirichlet ends, uniform initial
   condition) — Fourier-series reference;
2. steady conduction with temperature-dependent conductivity
   k(T) = k0 (1 + beta (T - T0)) — Kirchhoff-transform reference;
3. steady conduction cooled by surface radiation at one face —
   reference from the analytic flux balance (linear profile).

The comparison is deliberately configuration-honest: FiPy's standard
transient mode is implicit (backward Euler), so the toolkit is run
both ways (theta = 1 and theta = 0.5 with Rannacher startup) and the
labels in the report say which is which.  FiPy's nonlinear and
radiation problems are solved with the user-level patterns a FiPy user
would write (sweeps with updated cell coefficients; an iterated
face-gradient constraint for the radiative flux).  All FiPy solves use
the direct LU solver, matching the toolkit's direct sparse solves:
with FiPy's default iterative solver at default tolerance the steady
errors stagnate far above discretisation error (verified by switching
solvers), which would have measured solver tolerance, not the
discretisation.  Timings include
problem construction and solve, on the machine that runs the script
(see the environment block in the report); they are indicative, not
certified benchmarks.

Run it with
``PYTHONPATH=src python examples/benchmark_fipy_comparison.py``
(requires FiPy: ``pip install fipy``).  Outputs land in
``results/benchmark_fipy_comparison/``.  Coarse-resolution guards live
in ``tests/benchmarks/test_fipy_comparison.py`` (skipped when FiPy is
not installed).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from tat.boundary_conditions import PrescribedTemperature, Radiation
from tat.fvm.control_volume import ControlVolume
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem
from tat.properties import CallableProperty

RESULTS_DIR = Path("results") / "benchmark_fipy_comparison"
GRIDS = (10, 20, 40, 80, 160)

# Problem 1: transient slab, T(0)=1, T(L)=0, T(x,0)=0 (dimensionless).
P1_L, P1_ALPHA = 0.1, 1.0e-6
P1_FO_END = 0.1
P1_STEPS = 2000

# Problem 2: steady rod, k(T) = K0 (1 + BETA (T - T0)), Dirichlet ends.
P2_L, P2_K0, P2_BETA, P2_T0 = 0.1, 50.0, 0.002, 300.0
P2_T_HOT, P2_T_COLD = 600.0, 300.0

# Problem 3: steady rod, Dirichlet hot end, radiative cold face.
P3_L, P3_K = 0.1, 50.0
P3_T_HOT, P3_T_inf = 400.0, 300.0
P3_EPSILON = 0.85
SIGMA = 5.670374419e-8


def _centres(n_cells, length):
    return (np.arange(n_cells) + 0.5) * (length / n_cells)


def _l2_error(values, exact):
    return float(np.sqrt(np.mean((np.asarray(values) - np.asarray(exact)) ** 2)))


# ---------------------------------------------------------------------------
# Exact references
# ---------------------------------------------------------------------------

def transient_exact(x, t, length=P1_L, alpha=P1_ALPHA):
    """Fourier-series temperature for problem 1 at centres ``x``, time ``t``."""
    modes = np.arange(1, 401)[:, None]
    x = np.asarray(x, dtype=float)[None, :]
    series = np.sum(
        np.sin(modes * np.pi * x / length)
        / modes
        * np.exp(-alpha * (modes * np.pi / length) ** 2 * t),
        axis=0,
    )
    return (1.0 - x[0] / length) - (2.0 / np.pi) * series


def kofT_exact(x, length=P2_L):
    """Kirchhoff-transform temperature for problem 2."""

    def kirchhoff(temperature):
        delta = temperature - P2_T0
        return P2_K0 * (delta + 0.5 * P2_BETA * delta**2)

    u_hot = kirchhoff(P2_T_HOT)
    u_cold = kirchhoff(P2_T_COLD)
    u = u_hot + (u_cold - u_hot) * (np.asarray(x) / length)
    # Invert u = K0 (d + beta d^2 / 2) for d = T - T0 (positive root).
    delta = (-1.0 + np.sqrt(1.0 + 2.0 * P2_BETA * u / P2_K0)) / P2_BETA
    return P2_T0 + delta


def radiation_exact(x, length=P3_L):
    """Exact profile for problem 3 from the surface flux balance."""
    def balance(ts):
        return (
            P3_K * (P3_T_HOT - ts) / length
            - P3_EPSILON * SIGMA * (ts**4 - P3_T_inf**4)
        )
    t_surface = brentq(balance, P3_T_inf + 1.0, P3_T_HOT - 1e-9)
    return P3_T_HOT - (P3_T_HOT - t_surface) * (np.asarray(x) / length)


# ---------------------------------------------------------------------------
# Toolkit solvers
# ---------------------------------------------------------------------------

def solve_transient_tat(n_cells, theta=0.5, n_steps=P1_STEPS):
    start = time.perf_counter()
    mesh = CartesianMesh(bounds=((0.0, P1_L),), cells=(n_cells,))
    problem = ConductionProblem(
        ControlVolume(mesh),
        conductivity=P1_ALPHA,  # rho = cp = 1: operator scaled by alpha
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 1.0),
            PrescribedTemperature(0, "upper", 0.0),
        ],
    )
    t_end = P1_FO_END * P1_L**2 / P1_ALPHA
    result = problem.advance(
        np.linspace(0.0, t_end, n_steps + 1),
        0.0,
        theta=theta,
        rannacher_steps=4 if theta == 0.5 else 0,
    )
    values = np.asarray(result.temperatures[-1], dtype=float).reshape(n_cells)
    return _centres(n_cells, P1_L), values, time.perf_counter() - start


def solve_kofT_tat(n_cells):
    start = time.perf_counter()
    mesh = CartesianMesh(bounds=((0.0, P2_L),), cells=(n_cells,))
    conductivity = CallableProperty(
        lambda t: P2_K0 * (1.0 + P2_BETA * (t - P2_T0)),
        name="k(T)",
        derivative=lambda t: P2_K0 * P2_BETA * np.ones_like(np.asarray(t, dtype=float)),
    )
    problem = ConductionProblem(
        ControlVolume(mesh),
        conductivity=conductivity,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", P2_T_HOT),
            PrescribedTemperature(0, "upper", P2_T_COLD),
        ],
    )
    values = np.asarray(problem.solve_steady(), dtype=float).reshape(n_cells)
    return _centres(n_cells, P2_L), values, time.perf_counter() - start


def solve_radiation_tat(n_cells):
    start = time.perf_counter()
    mesh = CartesianMesh(bounds=((0.0, P3_L),), cells=(n_cells,))
    problem = ConductionProblem(
        ControlVolume(mesh),
        conductivity=P3_K,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", P3_T_HOT),
            Radiation(0, "upper", P3_EPSILON, P3_T_inf),
        ],
    )
    values = np.asarray(problem.solve_steady(), dtype=float).reshape(n_cells)
    return _centres(n_cells, P3_L), values, time.perf_counter() - start


# ---------------------------------------------------------------------------
# FiPy solvers
# ---------------------------------------------------------------------------

def _import_fipy():
    try:
        import fipy
    except ImportError as error:  # pragma: no cover - exercised without FiPy
        raise RuntimeError(
            "FiPy is required for the comparison runs: pip install fipy"
        ) from error
    return fipy


def _direct_solver(fipy):
    from fipy.solvers.scipy import LinearLUSolver

    return LinearLUSolver(tolerance=1e-15)


def solve_transient_fipy(n_cells, n_steps=P1_STEPS):
    fipy = _import_fipy()
    start = time.perf_counter()
    dx = P1_L / n_cells
    mesh = fipy.Grid1D(nx=n_cells, dx=dx)
    temperature = fipy.CellVariable(mesh=mesh, value=0.0)
    temperature.constrain(1.0, mesh.facesLeft)
    temperature.constrain(0.0, mesh.facesRight)
    equation = fipy.TransientTerm() == fipy.DiffusionTerm(coeff=P1_ALPHA)
    dt = P1_FO_END * P1_L**2 / P1_ALPHA / n_steps
    for _ in range(n_steps):
        equation.solve(var=temperature, dt=dt, solver=_direct_solver(fipy))
    return _centres(n_cells, P1_L), np.array(temperature.value), (
        time.perf_counter() - start
    )


def solve_kofT_fipy(n_cells):
    fipy = _import_fipy()
    start = time.perf_counter()
    dx = P2_L / n_cells
    mesh = fipy.Grid1D(nx=n_cells, dx=dx)
    temperature = fipy.CellVariable(mesh=mesh, value=0.5 * (P2_T_HOT + P2_T_COLD))
    temperature.constrain(P2_T_HOT, mesh.facesLeft)
    temperature.constrain(P2_T_COLD, mesh.facesRight)
    coefficient = fipy.CellVariable(mesh=mesh, value=float(P2_K0))
    equation = fipy.DiffusionTerm(coeff=coefficient)
    for _ in range(200):
        coefficient.setValue(P2_K0 * (1.0 + P2_BETA * (np.array(temperature.value) - P2_T0)))
        previous = np.array(temperature.value)
        equation.solve(var=temperature, solver=_direct_solver(fipy))
        if np.max(np.abs(np.array(temperature.value) - previous)) < 1e-10:
            break
    return _centres(n_cells, P2_L), np.array(temperature.value), (
        time.perf_counter() - start
    )


def solve_radiation_fipy(n_cells):
    fipy = _import_fipy()
    start = time.perf_counter()
    dx = P3_L / n_cells
    mesh = fipy.Grid1D(nx=n_cells, dx=dx)
    temperature = fipy.CellVariable(mesh=mesh, value=350.0)
    temperature.constrain(P3_T_HOT, mesh.facesLeft)
    equation = fipy.DiffusionTerm(coeff=P3_K)
    surface = 350.0
    for _ in range(200):
        flux = P3_EPSILON * SIGMA * (surface**4 - P3_T_inf**4)
        temperature.faceGrad.constrain([-flux / P3_K], where=mesh.facesRight)
        equation.solve(var=temperature, solver=_direct_solver(fipy))
        values = np.array(temperature.value)
        updated = float(values[-1] + 0.5 * (values[-1] - values[-2]))
        if abs(updated - surface) < 1e-9:
            surface = updated
            break
        surface = updated
    return _centres(n_cells, P3_L), np.array(temperature.value), (
        time.perf_counter() - start
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _observed_orders(errors):
    orders = [float("nan")]
    for previous, current in zip(errors[:-1], errors[1:]):
        orders.append(float(np.log2(previous / current)) if current > 0 else float("nan"))
    return orders


def run_benchmarks():
    fipy = _import_fipy()
    t_end = P1_FO_END * P1_L**2 / P1_ALPHA
    rows = []

    for n_cells in GRIDS:
        x, tat_cn, t_cn = solve_transient_tat(n_cells, theta=0.5)
        _, tat_be, t_be = solve_transient_tat(n_cells, theta=1.0)
        _, fipy_values, t_fipy = solve_transient_fipy(n_cells)
        exact = transient_exact(x, t_end)
        rows.append({
            "problem": "P1 transient linear",
            "n": n_cells,
            "tat_cn_error": _l2_error(tat_cn, exact), "tat_cn_time": t_cn,
            "tat_be_error": _l2_error(tat_be, exact), "tat_be_time": t_be,
            "fipy_error": _l2_error(fipy_values, exact), "fipy_time": t_fipy,
        })

    for n_cells in GRIDS:
        x, tat_values, t_tat = solve_kofT_tat(n_cells)
        _, fipy_values, t_fipy = solve_kofT_fipy(n_cells)
        exact = kofT_exact(x)
        rows.append({
            "problem": "P2 steady k(T)",
            "n": n_cells,
            "tat_cn_error": _l2_error(tat_values, exact), "tat_cn_time": t_tat,
            "tat_be_error": float("nan"), "tat_be_time": float("nan"),
            "fipy_error": _l2_error(fipy_values, exact), "fipy_time": t_fipy,
        })

    for n_cells in GRIDS:
        x, tat_values, t_tat = solve_radiation_tat(n_cells)
        _, fipy_values, t_fipy = solve_radiation_fipy(n_cells)
        exact = radiation_exact(x)
        rows.append({
            "problem": "P3 steady radiation BC",
            "n": n_cells,
            "tat_cn_error": _l2_error(tat_values, exact), "tat_cn_time": t_tat,
            "tat_be_error": float("nan"), "tat_be_time": float("nan"),
            "fipy_error": _l2_error(fipy_values, exact), "fipy_time": t_fipy,
        })

    return fipy.__version__, rows


def write_outputs(fipy_version, rows, path):
    from tat.benchmarks import environment_report

    lines = [
        "Head-to-head benchmark: toolkit vs FiPy (exact-reference problems)",
        "=" * 68,
        "",
        "FiPy version: " + str(fipy_version),
        "FiPy linear solver: direct LU (matching toolkit direct solves)",
        "",
        environment_report(),
        "",
        "P1 transient linear (Fo_end = 0.1, 2000 steps, both codes):",
        "  tat CN  = theta 0.5 with Rannacher startup; tat BE / FiPy = implicit",
        "  backward Euler.  Errors are L2 at cell centres vs the Fourier series.",
        "",
        "cells   tatCN err    order   tatCN s    tatBE err    tatBE s    "
        "FiPy err     order   FiPy s",
    ]
    problems = ("P1 transient linear", "P2 steady k(T)", "P3 steady radiation BC")
    for problem in problems:
        subset = [row for row in rows if row["problem"] == problem]
        cn_orders = _observed_orders([row["tat_cn_error"] for row in subset])
        fipy_orders = _observed_orders([row["fipy_error"] for row in subset])
        if problem != problems[0]:
            lines += ["", problem + " (tat column = steady Newton solve):", ""]
        for row, cn_order, fipy_order in zip(subset, cn_orders, fipy_orders):
            lines.append(
                f"{row['n']:5d}   {row['tat_cn_error']:.3e}   "
                f"{cn_order:5.2f}   {row['tat_cn_time']:7.2f}   "
                f"{row['tat_be_error']:.3e}   {row['tat_be_time']:7.2f}   "
                f"{row['fipy_error']:.3e}   {fipy_order:5.2f}   {row['fipy_time']:6.2f}"
            )
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    csv_lines = [
        "problem,n_cells,tat_cn_error,tat_cn_time_s,tat_be_error,tat_be_time_s,"
        "fipy_error,fipy_time_s"
    ]
    for row in rows:
        csv_lines.append(
            f"{row['problem']},{row['n']},{row['tat_cn_error']:.6e},"
            f"{row['tat_cn_time']:.4f},{row['tat_be_error']:.6e},"
            f"{row['tat_be_time']:.4f},{row['fipy_error']:.6e},{row['fipy_time']:.4f}"
        )
    (path.parent / "results.csv").write_text(
        "\n".join(csv_lines), encoding="utf-8", newline="\n"
    )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fipy_version, rows = run_benchmarks()
    write_outputs(fipy_version, rows, RESULTS_DIR / "report.txt")
    print("Head-to-head benchmark: toolkit vs FiPy")
    print(f"  FiPy version: {fipy_version}")
    for problem in ("P1 transient linear", "P2 steady k(T)", "P3 steady radiation BC"):
        subset = [row for row in rows if row["problem"] == problem]
        finest = subset[-1]
        print(
            f"  {problem}: N={finest['n']} toolkit L2 {finest['tat_cn_error']:.2e} "
            f"vs FiPy {finest['fipy_error']:.2e}"
        )
    print(f"Results written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
