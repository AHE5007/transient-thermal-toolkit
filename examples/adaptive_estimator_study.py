"""Analysis of the BE-CN adaptive-step error indicator.

``ConductionProblem.advance_adaptive`` accepts a Crank-Nicolson step
when ``|T_cn - T_be| <= atol + rtol * max(|T_cn|, |T_be|)`` in every
cell.  The difference ``D = |T_cn - T_be|`` is widely used but is a
*heuristic controller*, not a rigorous bound on the accepted
(Crank-Nicolson) local error.  This study quantifies what D actually
measures, against two sharper reference estimators, on a problem with
a known exact solution:

* one-step local errors are compared with the exact semi-discrete
  solution (matrix exponential of the assembled operator), so spatial
  error does not pollute the temporal comparison;
* estimators compared: the BE-CN difference ``D`` (the toolkit
  controller), step doubling for Crank-Nicolson (one full step vs two
  half steps, Richardson-divided), and the embedded Dormand-Prince
  RK45 pair (SciPy coefficients) applied to the semi-discrete ODE;
* a tolerance sweep then checks the practical contract users rely on:
  global error at ``t_end`` versus the requested ``rtol``.

Problem: 1-D slab, both faces at 300 K, two-mode initial condition
``T(x, 0) = 300 + 50 sin(pi x/L) + 20 sin(3 pi x/L)`` degC, whose PDE
solution is the corresponding two-mode exponential decay.  Starting
from semi-discrete exact states keeps every one-step comparison free
of inherited error.

Run from the project root:
    uv run python examples/adaptive_estimator_study.py

Results:
    results/adaptive_estimator_study/
"""

from __future__ import annotations

import csv
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.integrate._ivp.rk import RK45, rk_step
from scipy.sparse.linalg import expm_multiply

from tat.boundary_conditions import PrescribedTemperature, assemble_boundary_inputs
from tat.fvm.assembly import assemble_steady_conduction_system
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem, internal_conductances

# ============================================================
# Problem
# ============================================================

LENGTH = 0.1
CONDUCTIVITY = 15.0
DENSITY = 7800.0
SPECIFIC_HEAT = 500.0
ALPHA = CONDUCTIVITY / (DENSITY * SPECIFIC_HEAT)
T_BOUNDARY = 300.0
N_CELLS = 80

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "adaptive_estimator_study"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def initial_condition(xs):
    return (
        T_BOUNDARY
        + 50.0 * np.sin(np.pi * xs / LENGTH)
        + 20.0 * np.sin(3.0 * np.pi * xs / LENGTH)
    )


def pde_exact(xs, time_value):
    decay1 = np.exp(-ALPHA * np.pi**2 * time_value / LENGTH**2)
    decay3 = np.exp(-ALPHA * 9.0 * np.pi**2 * time_value / LENGTH**2)
    return (
        T_BOUNDARY
        + 50.0 * np.sin(np.pi * xs / LENGTH) * decay1
        + 20.0 * np.sin(3.0 * np.pi * xs / LENGTH) * decay3
    )


def make_case(n_cells=N_CELLS):
    """Problem plus its semi-discrete operator y' = A y + b."""

    mesh = CartesianMesh(bounds=((0.0, LENGTH),), cells=(n_cells,))
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=CONDUCTIVITY,
        density=DENSITY,
        specific_heat=SPECIFIC_HEAT,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", T_BOUNDARY),
            PrescribedTemperature(0, "upper", T_BOUNDARY),
        ],
    )

    internal = internal_conductances(cv, CONDUCTIVITY)
    boundary, boundary_temperatures, _ = assemble_boundary_inputs(
        cv,
        CONDUCTIVITY,
        [
            PrescribedTemperature(0, "lower", T_BOUNDARY),
            PrescribedTemperature(0, "upper", T_BOUNDARY),
        ],
    )
    matrix, source = assemble_steady_conduction_system(
        cv,
        internal_conductances=internal,
        boundary_conductances=boundary,
        boundary_temperatures=boundary_temperatures,
    )

    cell_volume = LENGTH / n_cells
    capacitance = DENSITY * SPECIFIC_HEAT * cell_volume
    operator = (-matrix / capacitance).toarray()
    rhs = source / capacitance
    steady = np.linalg.solve(matrix.toarray(), source)

    return {
        "mesh": mesh,
        "cv": cv,
        "problem": problem,
        "operator": operator,
        "rhs": rhs,
        "steady": steady,
        "xs": mesh.cell_centers[0],
        "initial": initial_condition(mesh.cell_centers[0]),
    }


def semi_exact(case, y0, dt):
    """Exact semi-discrete solution after dt from state y0."""

    return case["steady"] + expm_multiply(
        case["operator"] * dt, np.asarray(y0, dtype=float) - case["steady"]
    )


def rk45_step(case, y0, dt):
    """One Dormand-Prince RK45 step (SciPy coefficients) on y' = Ay + b.

    Returns (y5, y4, estimate) with estimate = |y5 - y4| in max norm.
    """

    def fun(_t, y):
        return case["operator"] @ y + case["rhs"]

    y0 = np.asarray(y0, dtype=float)
    storage = np.empty((RK45.n_stages + 1, y0.size))
    y5, _f_new = rk_step(fun, 0.0, y0, fun(0.0, y0), dt, RK45.A, RK45.B, RK45.C, storage)
    signed_estimate = dt * (RK45.E @ storage)
    y4 = y5 - signed_estimate
    return y5, y4, float(np.max(np.abs(signed_estimate)))


# ============================================================
# One-step estimator comparison
# ============================================================

def single_step_errors(case, dt, t_start=10.0):
    """True one-step local errors and estimator values from an exact state."""

    problem = case["problem"]
    y0 = semi_exact(case, case["initial"], t_start)
    reference = semi_exact(case, y0, dt)

    def advance(theta, times):
        return problem.advance(
            times, initial_temperature=y0.copy(), theta=theta
        ).final_temperature.ravel()

    y_be = advance(1.0, [t_start, t_start + dt])
    y_cn = advance(0.5, [t_start, t_start + dt])
    y_half = advance(0.5, [t_start, t_start + 0.5 * dt, t_start + dt])
    y5, y4, rk_estimate = rk45_step(case, y0, dt)

    true_be = float(np.max(np.abs(y_be - reference)))
    true_cn = float(np.max(np.abs(y_cn - reference)))
    true_cn_half = float(np.max(np.abs(y_half - reference)))
    true_rk5 = float(np.max(np.abs(y5 - reference)))
    true_rk4 = float(np.max(np.abs(y4 - reference)))
    difference = float(np.max(np.abs(y_cn - y_be)))  # the controller indicator D
    step_doubling = float(np.max(np.abs(y_half - y_cn))) / 3.0

    return {
        "dt": dt,
        "true_be": true_be,
        "true_cn": true_cn,
        "true_cn_half": true_cn_half,
        "true_rk5": true_rk5,
        "true_rk4": true_rk4,
        "be_cn_difference": difference,
        "difference_over_true_be": difference / true_be if true_be else np.nan,
        "difference_over_true_cn": difference / true_cn if true_cn else np.nan,
        "step_doubling_estimate": step_doubling,
        "step_doubling_effectivity": (
            step_doubling / true_cn_half if true_cn_half else np.nan
        ),
        "rk45_estimate": rk_estimate,
        "rk45_effectivity_vs_rk4": rk_estimate / true_rk4 if true_rk4 else np.nan,
        "rk45_effectivity_vs_rk5": rk_estimate / true_rk5 if true_rk5 else np.nan,
    }


def run_local_study(case):

    rows = []
    for dt in (1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        print(f"\nOne-step comparison: dt = {dt} s")
        row = {"dt": dt, "status": "not_started", "error_message": ""}
        try:
            start = time.perf_counter()
            row.update(single_step_errors(case, dt))
            row["elapsed_s"] = time.perf_counter() - start
            row["status"] = "success"
            print(f"  true BE {row['true_be']:.3e}  true CN {row['true_cn']:.3e}  "
                  f"D {row['be_cn_difference']:.3e}  D/CN {row['difference_over_true_cn']:.1f}")
            print(f"  step-doubling eff. {row['step_doubling_effectivity']:.3f}  "
                  f"RK45 eff. (vs RK4) {row['rk45_effectivity_vs_rk4']:.3f}")
        except Exception as exc:
            row["status"] = "failed"
            row["error_message"] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED: {row['error_message']}")
            traceback.print_exc()
        rows.append(row)
        write_csv(OUTPUT_DIR / "local_estimator_results.csv", rows)
    return rows


# ============================================================
# Tolerance sweep: global error vs rtol
# ============================================================

def run_rtol_sweep(case):

    problem = case["problem"]
    t_end = 300.0
    reference_semi = semi_exact(case, case["initial"], t_end)
    reference_pde = pde_exact(case["xs"], t_end)

    rows = []
    previous_error = None
    for rtol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        print(f"\nTolerance sweep: rtol = {rtol:g}")
        row = {
            "rtol": rtol,
            "status": "not_started",
            "error_message": "",
            "n_steps": np.nan,
            "global_error_semi_K": np.nan,
            "global_error_pde_K": np.nan,
            "error_ratio_to_previous": np.nan,
            "elapsed_s": np.nan,
        }
        try:
            start = time.perf_counter()
            result = problem.advance_adaptive(
                t_end,
                initial_temperature=case["initial"].copy(),
                rtol=rtol,
                atol=1e-10,
                max_steps=100000,
            )
            row["elapsed_s"] = time.perf_counter() - start
            final = result.final_temperature.ravel()
            row["n_steps"] = len(result.times) - 1
            row["global_error_semi_K"] = float(np.max(np.abs(final - reference_semi)))
            row["global_error_pde_K"] = float(np.max(np.abs(final - reference_pde)))
            if previous_error is not None:
                row["error_ratio_to_previous"] = row["global_error_semi_K"] / previous_error
            previous_error = row["global_error_semi_K"]
            row["status"] = "success"
            print(f"  steps {row['n_steps']}, global error (semi) "
                  f"{row['global_error_semi_K']:.3e} K, (PDE) {row['global_error_pde_K']:.3e} K")
        except Exception as exc:
            row["status"] = "failed"
            row["error_message"] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED: {row['error_message']}")
            traceback.print_exc()
        rows.append(row)
        write_csv(OUTPUT_DIR / "rtol_sweep_results.csv", rows)
    return rows


# ============================================================
# CSV / plot / report
# ============================================================

def write_csv(path: Path, rows: list[dict]):

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV written to: {path.resolve()}")


def create_plot(local_rows, sweep_rows):

    import matplotlib.pyplot as plt

    local_ok = [row for row in local_rows if row.get("status") == "success"]
    sweep_ok = [row for row in sweep_rows if row.get("status") == "success"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if local_ok:
        dt = [row["dt"] for row in local_ok]
        axes[0].plot(dt, [row["difference_over_true_cn"] for row in local_ok],
                     marker="o", linewidth=2, label="BE-CN diff. / true CN error")
        axes[0].plot(dt, [row["step_doubling_effectivity"] for row in local_ok],
                     marker="s", linewidth=2, label="step-doubling effectivity")
        axes[0].plot(dt, [row["rk45_effectivity_vs_rk4"] for row in local_ok],
                     marker="^", linewidth=2, label="RK45 embedded eff. (vs RK4)")
        axes[0].axhline(1.0, color="grey", linestyle="--", linewidth=1)
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("Time step dt [s]")
        axes[0].set_ylabel("Estimator / true local error")
        axes[0].set_title("One-step estimator effectivity")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend()

    if sweep_ok:
        rtol = np.array([row["rtol"] for row in sweep_ok])
        error = np.array([row["global_error_semi_K"] for row in sweep_ok])
        axes[1].plot(rtol, error, marker="o", linewidth=2,
                     label="global error (semi-discrete exact)")
        # Slope-1 reference through the finest point.
        ref_x = np.array([rtol.min() * 100.0, rtol.min()])
        ref_y = error[-1] * (ref_x / rtol.min())
        axes[1].plot(ref_x, ref_y, linestyle="--", color="grey",
                     label="error proportional to rtol")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("Requested rtol")
        axes[1].set_ylabel("Global error at t = 300 s [K]")
        axes[1].set_title("Tolerance tracking (advance_adaptive)")
        axes[1].grid(True, which="both", alpha=0.3)
        axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "adaptive_estimator_study.png", dpi=220)
    plt.close(fig)
    print("Plot generated.")


def write_report(local_rows, sweep_rows):

    report_path = OUTPUT_DIR / "adaptive_estimator_report.txt"
    lines = [
        "Adaptive-step BE-CN indicator analysis",
        "=" * 64,
        "",
        "One-step local errors from a semi-discrete exact state (t = 10 s)",
        "-" * 64,
        "",
    ]

    for row in local_rows:
        if row.get("status") != "success":
            lines.extend([f"dt = {row['dt']}: FAILED ({row['error_message']})", ""])
            continue
        lines.extend([
            f"dt = {row['dt']} s",
            f"  true BE local error   = {row['true_be']:.6e} K",
            f"  true CN local error   = {row['true_cn']:.6e} K",
            f"  BE-CN difference D    = {row['be_cn_difference']:.6e} K "
            f"(D/BE {row['difference_over_true_be']:.3f}, "
            f"D/CN {row['difference_over_true_cn']:.1f})",
            f"  step-doubling est.    = {row['step_doubling_estimate']:.6e} K "
            f"(effectivity {row['step_doubling_effectivity']:.3f})",
            f"  RK45 embedded est.    = {row['rk45_estimate']:.6e} K "
            f"(eff. vs RK4 {row['rk45_effectivity_vs_rk4']:.3f}, "
            f"vs RK5 {row['rk45_effectivity_vs_rk5']:.3f})",
            "",
        ])

    lines.extend([
        "Tolerance sweep (advance_adaptive, t_end = 300 s)",
        "-" * 64,
        "",
    ])
    for row in sweep_rows:
        if row.get("status") != "success":
            lines.extend([f"rtol = {row['rtol']}: FAILED ({row['error_message']})", ""])
            continue
        lines.extend([
            f"rtol = {row['rtol']:g}: steps {row['n_steps']}, "
            f"global error vs semi-discrete exact {row['global_error_semi_K']:.6e} K, "
            f"vs PDE exact {row['global_error_pde_K']:.6e} K, "
            f"ratio to previous decade {row['error_ratio_to_previous']}",
            "",
        ])

    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Report written to: {report_path.resolve()}")


# ============================================================
# Main
# ============================================================

def main():

    case = make_case()
    local_rows = run_local_study(case)
    sweep_rows = run_rtol_sweep(case)
    create_plot(local_rows, sweep_rows)
    write_report(local_rows, sweep_rows)

    print("\nAdaptive estimator study completed.")
    print(f"Results directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
