"""Three-grid GCI study of the NAFEMS T4 benchmark using ``tat.gci``.

NAFEMS T4 is two-dimensional steady conduction in a 0.6 m x 1.0 m plate
(k = 52 W/(m K)): the bottom edge is held at 100 degC, the left edge is
insulated, and the top and right edges convect to 0 degC with
h = 750 W/(m^2 K).  The published reference value is a surface
temperature of 18.25 degC at (0.6 m, 0.2 m) on the right edge
(Novak/Cameron-Nafems; also Coreform/Abaqus, MOOSE and COMSOL manuals).

The quantity of interest is that surface temperature, reconstructed
from the boundary-cell temperature by the convective balance and
interpolated to y = 0.2 m - the same probe as the T4 test in
``tests/verification/test_external_benchmarks.py``, now run through
the toolkit's own ``tat.gci`` machinery on four systematically refined
grids (refinement ratio r = 2).  For each consecutive triple the study
reports the observed order p, the Richardson-extrapolated continuum
value, GCI_fine / GCI_medium (safety factor 1.25, Celik et al. 2008)
and the asymptotic ratio, which should tend to 1 in the asymptotic
range.

Run from the project root:
    uv run --extra visualization python examples/gci_study_nafems_t4.py

Results:
    results/gci_study_nafems_t4/
"""

from __future__ import annotations

import csv
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tat.boundary_conditions import (
    Convection,
    Insulated,
    PrescribedTemperature,
)
from tat.fvm.control_volume import ControlVolume
from tat.gci import grid_convergence_index
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

# ============================================================
# Physical problem (NAFEMS T4)
# ============================================================

WIDTH = 0.6
HEIGHT = 1.0
CONDUCTIVITY = 52.0
H_CONV = 750.0
AMBIENT = 0.0
BASE_TEMPERATURE = 100.0

PROBE_Y = 0.2
REFERENCE = 18.25  # degC, published NAFEMS T4 value at (0.6, 0.2) m

GRID_NX = [30, 60, 120, 240]  # ny = 2 * nx keeps dx/dy = 1.2 on every grid
REFINEMENT_RATIO = 2.0

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "gci_study_nafems_t4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# One grid
# ============================================================

def solve_t4(nx: int) -> dict:
    """Solve NAFEMS T4 on the nx x (2 nx) grid and probe the QoI."""

    ny = 2 * nx

    mesh = CartesianMesh(
        bounds=((0.0, WIDTH), (0.0, HEIGHT)),
        cells=(nx, ny),
    )
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=CONDUCTIVITY,
        density=1.0,
        specific_heat=1.0,
        boundary_conditions=[
            PrescribedTemperature(1, "lower", BASE_TEMPERATURE),  # y = 0
            Insulated(0, "lower"),                                # x = 0
            Convection(0, "upper", H_CONV, AMBIENT),              # x = 0.6
            Convection(1, "upper", H_CONV, AMBIENT),              # y = 1.0
        ],
    )

    temperature = problem.solve_steady()

    # Surface temperature on the right edge from the convective balance
    # in the boundary cells, interpolated to the probe height.
    dx = WIDTH / nx
    surface = (
        CONDUCTIVITY * temperature[-1, :] / (dx / 2.0) + H_CONV * AMBIENT
    ) / (CONDUCTIVITY / (dx / 2.0) + H_CONV)
    qoi = float(np.interp(PROBE_Y, mesh.cell_centers[1], surface))

    return {
        "nx": nx,
        "ny": ny,
        "unknowns": nx * ny,
        "dx_m": dx,
        "dy_m": HEIGHT / ny,
        "qoi_K": qoi,
        "error_vs_reference_K": qoi - REFERENCE,
    }


def run_grid(nx: int) -> dict:

    print(f"\nGrid: {nx} x {2 * nx}")

    row = {
        "nx": nx,
        "ny": 2 * nx,
        "unknowns": nx * 2 * nx,
        "dx_m": WIDTH / nx,
        "dy_m": HEIGHT / (2 * nx),
        "qoi_K": np.nan,
        "error_vs_reference_K": np.nan,
        "elapsed_s": np.nan,
        "status": "not_started",
        "error_message": "",
    }

    try:

        start = time.perf_counter()
        result = solve_t4(nx)
        row["elapsed_s"] = time.perf_counter() - start
        row.update(result)
        row["status"] = "success"

        print(f"QoI (surface T at y = {PROBE_Y} m): {row['qoi_K']:.8f} K")
        print(f"Error vs published {REFERENCE} K: {row['error_vs_reference_K']:+.6f} K")
        print(f"Elapsed: {row['elapsed_s']:.3f} s")

    except Exception as exc:

        row["status"] = "failed"
        row["error_message"] = f"{type(exc).__name__}: {exc}"
        print(f"FAILED: {row['error_message']}")
        traceback.print_exc()

    return row


# ============================================================
# GCI triples
# ============================================================

def gci_triples(grid_rows: list[dict]) -> list[dict]:
    """GCI for each consecutive (coarse, medium, fine) triple."""

    successful = [row for row in grid_rows if row["status"] == "success"]
    triples = []

    for index in range(len(successful) - 2):

        coarse, medium, fine = successful[index:index + 3]

        # Systematic refinement: check the actual ratios from dx.
        r21 = medium["dx_m"] / fine["dx_m"]
        r32 = coarse["dx_m"] / medium["dx_m"]

        try:
            result = grid_convergence_index(
                fine["qoi_K"], medium["qoi_K"], coarse["qoi_K"],
                r21=r21, r32=r32, safety_factor=1.25,
            )
        except ValueError as exc:
            triples.append({
                "triple": f"{coarse['nx']}-{medium['nx']}-{fine['nx']}",
                "status": "failed",
                "error_message": str(exc),
            })
            continue

        triples.append({
            "triple": f"{coarse['nx']}-{medium['nx']}-{fine['nx']}",
            "fine_nx": fine["nx"],
            "r21": r21,
            "r32": r32,
            "qoi_fine_K": fine["qoi_K"],
            "qoi_medium_K": medium["qoi_K"],
            "qoi_coarse_K": coarse["qoi_K"],
            "observed_order_p": result.observed_order,
            "extrapolated_K": result.extrapolated,
            "extrapolated_error_vs_reference_K": result.extrapolated - REFERENCE,
            "gci_fine_pct": 100.0 * result.gci_fine,
            "gci_medium_pct": 100.0 * result.gci_medium,
            "asymptotic_ratio": result.asymptotic_ratio,
            "status": "success",
            "error_message": "",
        })

    return triples


# ============================================================
# CSV output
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


# ============================================================
# Plotting
# ============================================================

def create_plot(grid_rows: list[dict], triples: list[dict]):

    successful = [row for row in grid_rows if row["status"] == "success"]
    if len(successful) < 2:
        print("Fewer than two successful grids; skipping plot.")
        return

    dx = np.array([row["dx_m"] for row in successful])
    qoi = np.array([row["qoi_K"] for row in successful])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(dx, qoi, marker="o", linewidth=2, label="computed QoI")
    axes[0].axhline(REFERENCE, color="tab:red", linestyle="--",
                    label=f"published {REFERENCE} K")

    fine_triples = [t for t in triples if t.get("status") == "success"]
    if fine_triples:
        axes[0].axhline(fine_triples[-1]["extrapolated_K"], color="tab:green",
                        linestyle=":", linewidth=2,
                        label="Richardson extrapolated")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Grid spacing dx [m]")
    axes[0].set_ylabel("Surface temperature at (0.6, 0.2) m [degC]")
    axes[0].set_title("NAFEMS T4 quantity of interest vs grid")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    errors = np.abs(qoi - REFERENCE)
    axes[1].plot(dx, errors, marker="o", linewidth=2,
                 label="|QoI - published|")
    if fine_triples:
        extrapolated_errors = np.abs(
            np.array([t["extrapolated_K"] for t in fine_triples]) - REFERENCE
        )
        triple_dx = np.array([WIDTH / t["fine_nx"] for t in fine_triples])
        axes[1].plot(triple_dx, extrapolated_errors, marker="s",
                     linewidth=2, label="|extrapolated - published|")
        # Reference slope through the finest computed point.
        slope_dx = np.array([dx.min() * 4.0, dx.min()])
        slope = errors[-1] * (slope_dx / dx.min()) ** 2
        axes[1].plot(slope_dx, slope, linestyle="--", color="grey",
                     label="order 2 reference")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Grid spacing dx [m]")
    axes[1].set_ylabel("|error| [K]")
    axes[1].set_title("Discretisation error vs grid spacing")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gci_convergence.png", dpi=220)
    plt.close(fig)
    print("Plot generated.")


# ============================================================
# Report
# ============================================================

def write_report(grid_rows: list[dict], triples: list[dict]):

    report_path = OUTPUT_DIR / "gci_report.txt"

    lines = [
        "NAFEMS T4 three-grid GCI study (tat.gci)",
        "=" * 64,
        "",
        f"Plate: {WIDTH} m x {HEIGHT} m, k = {CONDUCTIVITY} W/(m K)",
        f"Bottom {BASE_TEMPERATURE} K; left insulated; top/right "
        f"h = {H_CONV} W/(m^2 K) to {AMBIENT} K",
        f"QoI: surface temperature at (0.6 m, {PROBE_Y} m)",
        f"Published reference: {REFERENCE} K",
        "",
        "Grid results",
        "-" * 64,
        "",
    ]

    for row in grid_rows:
        lines.extend([
            f"Grid: {row['nx']} x {row['ny']} ({row['unknowns']:,} cells)",
            f"  dx = {row['dx_m']} m, dy = {row['dy_m']} m",
            f"  QoI = {row['qoi_K']} K",
            f"  Error vs published = {row['error_vs_reference_K']} K",
            f"  Elapsed = {row['elapsed_s']} s",
            f"  Status: {row['status']} {row['error_message']}",
            "",
        ])

    lines.extend([
        "GCI triples (safety factor 1.25, Celik et al. 2008)",
        "-" * 64,
        "",
    ])

    for triple in triples:
        if triple.get("status") != "success":
            lines.extend([
                f"Triple {triple['triple']}: FAILED ({triple['error_message']})",
                "",
            ])
            continue
        lines.extend([
            f"Triple coarse-medium-fine nx = {triple['triple']}",
            f"  Refinement ratios: r21 = {triple['r21']}, r32 = {triple['r32']}",
            f"  Observed order p = {triple['observed_order_p']:.4f}",
            f"  Extrapolated value = {triple['extrapolated_K']:.6f} K "
            f"(error vs published {triple['extrapolated_error_vs_reference_K']:+.6f} K)",
            f"  GCI_fine = {triple['gci_fine_pct']:.4f} %",
            f"  GCI_medium = {triple['gci_medium_pct']:.4f} %",
            f"  Asymptotic ratio = {triple['asymptotic_ratio']:.4f}",
            "",
        ])

    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Report written to: {report_path.resolve()}")


# ============================================================
# Main
# ============================================================

def main():

    grid_rows = []

    for nx in GRID_NX:
        grid_rows.append(run_grid(nx))

        # Write incrementally so completed grids are preserved if a
        # later grid fails or is interrupted.
        write_csv(OUTPUT_DIR / "grid_results.csv", grid_rows)

    triples = gci_triples(grid_rows)
    write_csv(OUTPUT_DIR / "gci_summary.csv", triples)

    create_plot(grid_rows, triples)
    write_report(grid_rows, triples)

    print("\nGCI study completed.")
    print(f"Results directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
