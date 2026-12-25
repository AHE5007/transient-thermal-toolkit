"""Scalability benchmark for transient 3D cube conduction.

Compares:
    1. Sparse direct solver
    2. CG without preconditioning
    3. CG with Jacobi preconditioning
    4. GMRES with ILU preconditioning
    5. CG with algebraic-multigrid (PyAMG) preconditioning

The 2D analogue (``benchmark_iterative_scalability_2d.py``) shows CG
slower than the direct solver; in 3D the direct factorisation fill-in
grows so quickly that the iterative solvers overtake it, and the AMG
configuration additionally keeps its iteration count essentially
independent of mesh size.  The PyAMG configuration needs the optional
``amg`` extra; without it that row is recorded as failed and the rest
of the benchmark still runs.

Run from the project root:
    uv run --extra visualization --extra amg \
        python examples/benchmark_iterative_scalability_3d.py

Results:
    results/benchmark_iterative_scalability_3d/
"""

from __future__ import annotations

import csv
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tat.benchmarks import (
    calculate_error_metrics,
    environment_report,
    solver_configurations,
)
from tat.boundary_conditions import PrescribedTemperature, assemble_boundary_inputs
from tat.fvm.assembly import assemble_transient_conduction_system
from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import solve_transient_conduction_steps
from tat.mesh.structured import CartesianMesh
from tat.models import internal_conductances

# ============================================================
# Physical problem
# ============================================================

L = 0.10
K = 15.0
RHO = 7800.0
CP = 500.0

ALPHA = K / (RHO * CP)

T_INITIAL = 300.0
T_BOUNDARY = 400.0

DT = 10.0
T_FINAL = 300.0
N_STEPS = int(round(T_FINAL / DT))

SERIES_MAX_MODE = 81

MESH_SIZES = [
    12,
    24,
    32,
    40,
]

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "benchmark_iterative_scalability_3d"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Analytical reference
# ============================================================

def slab_factor(positions: np.ndarray, time_value: float) -> np.ndarray:
    """1D slab solution factor: unit initial temperature, zero faces."""

    positions = np.asarray(positions, dtype=float)

    if time_value <= 0.0:
        return np.ones_like(positions)

    odd = np.arange(
        1,
        SERIES_MAX_MODE + 1,
        2,
        dtype=float,
    )

    coefficients = 4.0 / (np.pi * odd)

    decay = np.exp(
        -ALPHA
        * np.pi**2
        * odd**2
        * time_value
        / L**2
    )

    sines = np.sin(
        odd[:, None]
        * np.pi
        * positions[None, :]
        / L
    )

    return np.sum(
        (coefficients * decay)[:, None] * sines,
        axis=0,
    )


def analytical_temperature(mesh, time_value: float) -> np.ndarray:
    """Triple Fourier-series solution for the cube.

    With every face held at ``T_BOUNDARY`` and a uniform initial
    temperature the normalised solution factorises into a product of
    three identical 1D slab factors, so the reference costs one 1D
    series per axis instead of a triple sum over the whole grid.
    """

    x, y, z = mesh.cell_centers

    fx = slab_factor(x, time_value)
    fy = slab_factor(y, time_value)
    fz = slab_factor(z, time_value)

    theta = (
        fx[:, None, None]
        * fy[None, :, None]
        * fz[None, None, :]
    )

    return T_BOUNDARY + (T_INITIAL - T_BOUNDARY) * theta


# ============================================================
# Benchmark one mesh
# ============================================================

def benchmark_mesh(n: int) -> list[dict]:

    print("\n" + "=" * 72)
    print(f"Mesh: {n} x {n} x {n}")
    print("=" * 72)

    mesh = CartesianMesh(
        bounds=((0.0, L), (0.0, L), (0.0, L)),
        cells=(n, n, n),
    )

    cv = ControlVolume(mesh)

    internal = internal_conductances(cv, K)

    boundary, boundary_temperatures, _ = assemble_boundary_inputs(
        cv,
        K,
        [
            PrescribedTemperature(axis, side, T_BOUNDARY)
            for axis in (0, 1, 2)
            for side in ("lower", "upper")
        ],
    )

    initial_temperature = np.full(
        cv.shape,
        T_INITIAL,
        dtype=float,
    )

    # Assemble one matrix to measure assembly time and construct
    # preconditioners. The matrix is constant for this problem.
    assembly_start = time.perf_counter()

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density=RHO,
        specific_heat=CP,
        dt=DT,
        old_temperature=initial_temperature,
        internal_conductances=internal,
        boundary_conductances=boundary,
        boundary_temperatures=boundary_temperatures,
    )

    assembly_time = time.perf_counter() - assembly_start

    print(f"Unknowns: {n ** 3:,}")
    print(f"Matrix assembly time: {assembly_time:.4f} s")
    print(f"Matrix shape: {matrix.shape}")
    print(f"Matrix nonzeros: {matrix.nnz:,}")

    reference = analytical_temperature(
        mesh,
        T_FINAL,
    )

    rows = []

    # Direct result retained for field comparison.
    direct_final_temperature = None

    for config in solver_configurations():

        name = config["name"]

        print(f"\nRunning solver: {name}")

        row = {
            "nx": n,
            "ny": n,
            "nz": n,
            "unknowns": n ** 3,
            "solver": name,
            "linear_solver": config["linear_solver"],
            "preconditioner": config["preconditioner"],
            "assembly_time_s": assembly_time,
            "preconditioner_setup_time_s": 0.0,
            "transient_elapsed_s": np.nan,
            "total_iterations": np.nan,
            "mean_iterations_per_step": np.nan,
            "max_iterations_per_step": np.nan,
            "max_relative_residual": np.nan,
            "converged_steps": 0,
            "total_steps": N_STEPS,
            "mae_K": np.nan,
            "rmse_K": np.nan,
            "max_abs_error_K": np.nan,
            "max_difference_from_direct_K": np.nan,
            "status": "not_started",
            "error_message": "",
        }

        try:

            solver_options = dict(config["options"])

            factory = config["preconditioner_factory"]

            if factory is not None:

                setup_start = time.perf_counter()

                preconditioner = factory(matrix)

                row["preconditioner_setup_time_s"] = (
                    time.perf_counter() - setup_start
                )

                solver_options["M"] = preconditioner

            # Execute the complete transient problem.
            # This includes repeated assembly inside the existing
            # solve_transient_conduction_steps implementation.
            solve_start = time.perf_counter()

            result = solve_transient_conduction_steps(
                cv,
                density=RHO,
                specific_heat=CP,
                dt=DT,
                initial_temperature=initial_temperature,
                n_steps=N_STEPS,
                internal_conductances=internal,
                boundary_conductances=boundary,
                boundary_temperatures=boundary_temperatures,
                linear_solver=config["linear_solver"],
                solver_options=solver_options,
                check_residuals=True,
            )

            elapsed = time.perf_counter() - solve_start

            row["transient_elapsed_s"] = elapsed

            final_temperature = result.final_temperature

            # Diagnostics
            row["total_iterations"] = int(
                np.sum(result.iterations)
            )

            row["mean_iterations_per_step"] = float(
                np.mean(result.iterations)
            )

            row["max_iterations_per_step"] = int(
                np.max(result.iterations)
            )

            row["max_relative_residual"] = float(
                np.max(result.relative_residuals)
            )

            row["converged_steps"] = int(
                np.sum(result.converged)
            )

            all_converged = bool(
                np.all(result.converged)
            )

            metrics = calculate_error_metrics(
                final_temperature,
                reference,
            )

            row["mae_K"] = metrics["mae"]
            row["rmse_K"] = metrics["rmse"]
            row["max_abs_error_K"] = metrics["max_abs_error"]

            if name == "direct":

                direct_final_temperature = (
                    final_temperature.copy()
                )

            elif direct_final_temperature is not None:

                row["max_difference_from_direct_K"] = float(
                    np.max(
                        np.abs(
                            final_temperature
                            - direct_final_temperature
                        )
                    )
                )

            row["status"] = (
                "success" if all_converged else "not_converged"
            )

            print(f"Elapsed time: {elapsed:.3f} s")
            print(
                "Iterations: "
                f"{row['total_iterations']:,}"
            )
            print(
                "Max relative residual: "
                f"{row['max_relative_residual']:.3e}"
            )
            print(
                "RMSE against analytical reference: "
                f"{row['rmse_K']:.6e} K"
            )
            print(f"Status: {row['status']}")

            # Save each final field independently, avoiding retention
            # of complete transient histories after each run.
            np.save(
                OUTPUT_DIR
                / f"final_temperature_{n}x{n}x{n}_{name}.npy",
                final_temperature,
            )

            # Release the full time series before the next solver.
            del result

        except Exception as exc:

            row["status"] = "failed"

            row["error_message"] = (
                f"{type(exc).__name__}: {exc}"
            )

            print(f"FAILED: {row['error_message']}")

            traceback.print_exc()

        rows.append(row)

    return rows


# ============================================================
# CSV output
# ============================================================

def write_csv(rows: list[dict]):

    csv_path = OUTPUT_DIR / "benchmark_results.csv"

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV written to: {csv_path.resolve()}")


# ============================================================
# Plotting
# ============================================================

def create_plots(rows: list[dict]):

    successful = [
        row for row in rows
        if row["status"] == "success"
    ]

    if not successful:
        print("No successful runs; skipping plots.")
        return

    solver_names = list(
        dict.fromkeys(row["solver"] for row in successful)
    )

    mesh_labels = list(
        dict.fromkeys(
            f"{row['nx']}x{row['ny']}x{row['nz']}"
            for row in successful
        )
    )

    def values_for(solver, field):

        values = []

        for mesh_label in mesh_labels:

            matching = [
                row for row in successful
                if row["solver"] == solver
                and f"{row['nx']}x{row['ny']}x{row['nz']}" == mesh_label
            ]

            values.append(
                matching[0][field]
                if matching else np.nan
            )

        return values

    # --------------------------------------------------------
    # Runtime comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for solver in solver_names:
        ax.plot(
            mesh_labels,
            values_for(solver, "transient_elapsed_s"),
            marker="o",
            linewidth=2,
            label=solver,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Mesh")
    ax.set_ylabel("Transient elapsed time [s]")
    ax.set_title("3D transient solver runtime scalability")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "runtime_comparison.png",
        dpi=220,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Iteration comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for solver in solver_names:
        ax.plot(
            mesh_labels,
            values_for(solver, "mean_iterations_per_step"),
            marker="o",
            linewidth=2,
            label=solver,
        )

    ax.set_xlabel("Mesh")
    ax.set_ylabel("Mean iterations per time step")
    ax.set_title("Iterative solver workload per step")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "iteration_comparison.png",
        dpi=220,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Accuracy comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for solver in solver_names:
        ax.plot(
            mesh_labels,
            values_for(solver, "rmse_K"),
            marker="o",
            linewidth=2,
            label=solver,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Mesh")
    ax.set_ylabel("RMSE against analytical reference [K]")
    ax.set_title("Scientific accuracy comparison")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "accuracy_comparison.png",
        dpi=220,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Residual comparison
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 6))

    for solver in solver_names:
        ax.plot(
            mesh_labels,
            values_for(solver, "max_relative_residual"),
            marker="o",
            linewidth=2,
            label=solver,
        )

    ax.set_yscale("log")
    ax.set_xlabel("Mesh")
    ax.set_ylabel("Maximum relative residual")
    ax.set_title("Linear solver residual comparison")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "residual_comparison.png",
        dpi=220,
    )

    plt.close(fig)

    print("Plots generated.")


# ============================================================
# Report
# ============================================================

def write_report(rows: list[dict]):

    report_path = OUTPUT_DIR / "benchmark_report.txt"

    lines = [
        "3D transient cube iterative scalability benchmark",
        "=" * 64,
        "",
        f"Geometry: {L} m x {L} m x {L} m cube, all faces prescribed",
        f"Material: k={K} W/(m K), rho={RHO} kg/m^3, cp={CP} J/(kg K)",
        f"Thermal diffusivity: {ALPHA:.8e} m^2/s",
        f"Initial temperature: {T_INITIAL} K",
        f"Boundary temperature: {T_BOUNDARY} K",
        f"Time step: {DT} s",
        f"Final time: {T_FINAL} s",
        f"Number of time steps: {N_STEPS}",
        "",
        "Solver results",
        "-" * 64,
        "",
    ]

    for row in rows:

        lines.extend([
            f"Mesh: {row['nx']} x {row['ny']} x {row['nz']}",
            f"Unknowns: {row['unknowns']}",
            f"Solver: {row['solver']}",
            f"Status: {row['status']}",
            f"Assembly time: {row['assembly_time_s']:.6f} s",
            (
                "Preconditioner setup time: "
                f"{row['preconditioner_setup_time_s']:.6f} s"
            ),
            (
                "Transient elapsed time: "
                f"{row['transient_elapsed_s']}"
            ),
            f"Total iterations: {row['total_iterations']}",
            f"Mean iterations per step: {row['mean_iterations_per_step']}",
            (
                "Maximum relative residual: "
                f"{row['max_relative_residual']}"
            ),
            f"RMSE: {row['rmse_K']} K",
            f"Max absolute error: {row['max_abs_error_K']} K",
            (
                "Maximum difference from direct: "
                f"{row['max_difference_from_direct_K']} K"
            ),
            f"Error details: {row['error_message']}",
            "",
        ])

    report_path.write_text(
        "\n".join([
            *lines,
            "",
            "Environment",
            "-" * 64,
            environment_report(),
        ]),
        encoding="utf-8",
        newline="\n",
    )

    print(f"Report written to: {report_path.resolve()}")


# ============================================================
# Main
# ============================================================

def main():

    all_rows = []

    for n in MESH_SIZES:

        mesh_rows = benchmark_mesh(n)

        all_rows.extend(mesh_rows)

        # Write incrementally so completed meshes are preserved
        # if a later mesh fails or is interrupted.
        write_csv(all_rows)

    create_plots(all_rows)

    write_report(all_rows)

    print("\nBenchmark completed.")
    print(f"Results directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
