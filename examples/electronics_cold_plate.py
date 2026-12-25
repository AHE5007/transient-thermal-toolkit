"""Application case: liquid-cooled cold plate under two power modules.

A 120 mm x 80 mm x 10 mm aluminium 6061-T6 cold plate dissipates the
heat of two power-electronics modules (30 mm x 30 mm footprints,
30 W/cm^2 each, 270 W per module, 540 W total) into a water channel
under the plate.  The toolkit models the plate as a 3-D conduction
solid:

* top face (z = 10 mm): prescribed inward heat flux of 3e5 W/m^2 over
  the two module footprints, zero elsewhere;
* bottom face (z = 0): convection to 25 degC coolant with
  h = 5000 W/m^2 K;
* side faces: natural convection to 25 degC air, h = 10 W/m^2 K.

This is the standard pre-design model of a cold plate also used with
physical heat dummies (Dietl & Vasel, "Modeling of Cold Plates for
Power Electronic Cooling", Modelica Conference 2008): conduction in
the solid plate plus a uniform convective coefficient for the channel.

Literature data
---------------
* Aluminium 6061-T6: k = 167 W/(m K), rho = 2700 kg/m^3,
  cp = 896 J/(kg K) (Aluminum Association / MatWeb datasheet values).
* Baseplate heat-flux capability of liquid cold plates is about
  100 W/cm^2 (Dietl & Vasel 2008), so 30 W/cm^2 per module is a
  mid-range design point; IGBT baseplates routinely see
  30-100+ W/cm^2.
* Water-channel heat transfer coefficients are typically several
  thousand W/(m^2 K) (macro-channels 2000-10000 W/(m^2 K)); the
  nominal h = 5000 W/(m^2 K) sits mid-band.

Reported results
----------------
1. Mesh convergence of the peak module-interface temperature on four
   grids (r = 2), analysed with ``tat.gci`` (observed order,
   extrapolated value, GCI, asymptotic ratio) - VERIFICATION.md 6.8.
2. Global energy-balance closure: imposed power vs convective
   outflow reconstructed independently from the solved field.
3. Sensitivity of the peak temperature to k (+-)10 %, coolant-side
   h (+-)20 % (and, as a linearity check, power +10 %).

Run from the project root:
    uv run --extra visualization --extra amg \
        python examples/electronics_cold_plate.py

(The finest grid uses the optional PyAMG-preconditioned CG path.)

Results:
    results/electronics_cold_plate/
"""

from __future__ import annotations

import csv
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tat.boundary_conditions import Convection, HeatFlux
from tat.fvm.control_volume import ControlVolume
from tat.gci import grid_convergence_index
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

# ============================================================
# Physical problem (literature data; see module docstring)
# ============================================================

LX, LY, LZ = 0.120, 0.080, 0.010  # plate dimensions [m]
K_NOMINAL = 167.0                 # Al 6061-T6 [W/(m K)]
RHO = 2700.0                      # [kg/m^3]
CP = 896.0                        # [J/(kg K)]

H_COOLANT = 5000.0                # water channel [W/(m^2 K)]
H_SIDE = 10.0                     # natural convection, air [W/(m^2 K)]
T_COOLANT = 25.0                  # [degC]

HEAT_FLUX = 3.0e5                 # 30 W/cm^2 [W/m^2]
# Module footprints as (x range, y range) in metres; edges align with
# the cell faces of every grid in the refinement sequence.
FOOTPRINTS = (
    ((0.025, 0.055), (0.025, 0.055)),
    ((0.065, 0.095), (0.025, 0.055)),
)

# (cells, linear_solver, solver_options) per grid; r = 2 between grids.
GRID_SEQUENCE = (
    ((24, 16, 2), "direct", None),
    ((48, 32, 4), "direct", None),
    ((96, 64, 8), "direct", None),
    ((192, 128, 16), "cg", {"preconditioner": "amg", "rtol": 1e-11, "atol": 0.0}),
)

SENSITIVITY_GRID = (96, 64, 8)
SENSITIVITY_CASES = (
    ("base", {}),
    ("k_minus_10pct", {"k": 0.9 * K_NOMINAL}),
    ("k_plus_10pct", {"k": 1.1 * K_NOMINAL}),
    ("h_minus_20pct", {"h_coolant": 0.8 * H_COOLANT}),
    ("h_plus_20pct", {"h_coolant": 1.2 * H_COOLANT}),
    ("power_plus_10pct", {"heat_flux": 1.1 * HEAT_FLUX}),
)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "electronics_cold_plate"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# One solve
# ============================================================

def footprint_flux(mesh) -> np.ndarray:
    """Prescribed top-face inward flux field (nx, ny), W/m^2."""

    xs, ys = mesh.cell_centers[0], mesh.cell_centers[1]
    flux = np.zeros((len(xs), len(ys)))

    for (x0, x1), (y0, y1) in FOOTPRINTS:
        inside = np.ix_((xs >= x0) & (xs < x1), (ys >= y0) & (ys < y1))
        flux[inside] = HEAT_FLUX

    return flux


def solve_case(cells, *, k=K_NOMINAL, h_coolant=H_COOLANT,
               heat_flux=HEAT_FLUX, linear_solver="direct",
               solver_options=None):
    """Solve the cold plate on one grid; return QoIs and the balance."""

    mesh = CartesianMesh(
        bounds=((0.0, LX), (0.0, LY), (0.0, LZ)),
        cells=cells,
    )
    cv = ControlVolume(mesh)
    nx, ny, nz = cells
    dx, dy, dz = LX / nx, LY / ny, LZ / nz

    # Rebuild the flux field when a sensitivity case scales the power.
    flux = footprint_flux(mesh) * (heat_flux / HEAT_FLUX)

    problem = ConductionProblem(
        cv,
        conductivity=k,
        density=RHO,
        specific_heat=CP,
        boundary_conditions=[
            HeatFlux(2, "upper", flux[:, :, None]),
            Convection(2, "lower", h_coolant, T_COOLANT),
            Convection(0, "lower", H_SIDE, T_COOLANT),
            Convection(0, "upper", H_SIDE, T_COOLANT),
            Convection(1, "lower", H_SIDE, T_COOLANT),
            Convection(1, "upper", H_SIDE, T_COOLANT),
        ],
    )

    temperature = problem.solve_steady(
        linear_solver=linear_solver, solver_options=solver_options
    )

    # Peak (and footprint-mean) interface temperature: reconstruct the
    # top-face temperature in footprint cells from the cell centre and
    # the imposed flux (half-cell conduction drop).
    footprint = flux > 0
    interface = temperature[:, :, -1] + heat_flux * (dz / 2.0) / k
    t_peak = float(np.max(interface[footprint]))
    t_footprint_mean = float(np.mean(interface[footprint]))

    # Global energy balance, reconstructed independently from the field:
    # convective outflow through the bottom and side faces using the
    # half-cell surface reconstruction (Gc*Tcell + h*Tamb)/(Gc+h).
    def convective_outflow(cell_temperatures, h, half_cell, face_area):
        conductance = k / half_cell
        surface = (conductance * cell_temperatures + h * T_COOLANT) / (
            conductance + h
        )
        return float(np.sum(h * (surface - T_COOLANT) * face_area))

    q_in = float(np.sum(flux) * dx * dy)
    q_bottom = convective_outflow(temperature[:, :, 0], h_coolant, dz / 2.0, dx * dy)
    q_sides = (
        convective_outflow(temperature[0, :, :], H_SIDE, dx / 2.0, dy * dz)
        + convective_outflow(temperature[-1, :, :], H_SIDE, dx / 2.0, dy * dz)
        + convective_outflow(temperature[:, 0, :], H_SIDE, dy / 2.0, dx * dz)
        + convective_outflow(temperature[:, -1, :], H_SIDE, dy / 2.0, dx * dz)
    )
    q_out = q_bottom + q_sides

    return {
        "cells": cells,
        "unknowns": int(nx * ny * nz),
        "dx_m": dx,
        "t_peak_C": t_peak,
        "t_footprint_mean_C": t_footprint_mean,
        "rise_peak_K": t_peak - T_COOLANT,
        "thermal_resistance_peak_K_per_W": (t_peak - T_COOLANT) / q_in,
        "q_in_W": q_in,
        "q_bottom_W": q_bottom,
        "q_sides_W": q_sides,
        "q_out_W": q_out,
        "closure_rel_error": abs(q_in - q_out) / q_in,
        "temperature": temperature,
        "interface_temperature": interface,
        "mesh": mesh,
    }


def run_case(cells, *, label, linear_solver="direct", solver_options=None,
             **overrides) -> dict:

    print(f"\n{label}: cells={cells} solver={linear_solver} {overrides or ''}")

    row = {
        "label": label,
        "cells": "x".join(str(c) for c in cells),
        "unknowns": int(np.prod(cells)),
        "linear_solver": linear_solver,
        "elapsed_s": np.nan,
        "t_peak_C": np.nan,
        "t_footprint_mean_C": np.nan,
        "rise_peak_K": np.nan,
        "thermal_resistance_peak_K_per_W": np.nan,
        "q_in_W": np.nan,
        "q_bottom_W": np.nan,
        "q_sides_W": np.nan,
        "q_out_W": np.nan,
        "closure_rel_error": np.nan,
        "status": "not_started",
        "error_message": "",
        "_result": None,
    }

    try:
        start = time.perf_counter()
        result = solve_case(
            cells,
            linear_solver=linear_solver,
            solver_options=solver_options,
            **overrides,
        )
        row["elapsed_s"] = time.perf_counter() - start
        row["_result"] = result
        for key in (
            "t_peak_C", "t_footprint_mean_C", "rise_peak_K",
            "thermal_resistance_peak_K_per_W", "q_in_W", "q_bottom_W",
            "q_sides_W", "q_out_W", "closure_rel_error",
        ):
            row[key] = result[key]
        row["status"] = "success"

        print(f"Peak interface temperature: {row['t_peak_C']:.4f} degC")
        print(f"Energy: in {row['q_in_W']:.3f} W, out {row['q_out_W']:.3f} W "
              f"(bottom {row['q_bottom_W']:.2f}, sides {row['q_sides_W']:.4f}); "
              f"closure {row['closure_rel_error']:.2e}")
        print(f"Elapsed: {row['elapsed_s']:.3f} s")

    except Exception as exc:
        row["status"] = "failed"
        row["error_message"] = f"{type(exc).__name__}: {exc}"
        print(f"FAILED: {row['error_message']}")
        traceback.print_exc()

    return row


# ============================================================
# GCI on the grid sequence
# ============================================================

def gci_rows(grid_rows: list[dict]) -> list[dict]:

    successful = [row for row in grid_rows if row["status"] == "success"]
    summaries = []

    for index in range(len(successful) - 2):
        coarse, medium, fine = successful[index:index + 3]
        # Refinement is by successive halving of every spacing.
        ratio = 2.0

        try:
            result = grid_convergence_index(
                fine["t_peak_C"], medium["t_peak_C"], coarse["t_peak_C"],
                r21=ratio, r32=ratio, safety_factor=1.25,
            )
        except ValueError as exc:
            summaries.append({
                "triple": f"{coarse['cells']}-{medium['cells']}-{fine['cells']}",
                "status": "failed",
                "error_message": str(exc),
            })
            continue

        summaries.append({
            "triple": f"{coarse['cells']}-{medium['cells']}-{fine['cells']}",
            "observed_order_p": result.observed_order,
            "extrapolated_C": result.extrapolated,
            "gci_fine_pct": 100.0 * result.gci_fine,
            "gci_medium_pct": 100.0 * result.gci_medium,
            "asymptotic_ratio": result.asymptotic_ratio,
            "status": "success",
            "error_message": "",
        })

    return summaries


# ============================================================
# CSV / report / plot
# ============================================================

def write_csv(path: Path, rows: list[dict], skip_private=True):

    if not rows:
        return

    fieldnames = [
        key for key in rows[0] if not (skip_private and key.startswith("_"))
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

    print(f"\nCSV written to: {path.resolve()}")


def create_plot(finest_row: dict):

    result = finest_row.get("_result") if finest_row else None
    if result is None:
        print("No successful finest-grid solve; skipping plot.")
        return

    mesh = result["mesh"]
    interface = result["interface_temperature"]
    temperature = result["temperature"]

    xs = mesh.cell_centers[0] * 1000.0
    ys = mesh.cell_centers[1] * 1000.0
    zs = mesh.cell_centers[2] * 1000.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    extent = [0.0, LX * 1000.0, 0.0, LY * 1000.0]
    image = axes[0].imshow(
        interface.T, origin="lower", extent=extent, aspect="equal",
        cmap="inferno",
    )
    for (x0, x1), (y0, y1) in FOOTPRINTS:
        axes[0].add_patch(
            plt.Rectangle(
                (x0 * 1000.0, y0 * 1000.0),
                (x1 - x0) * 1000.0, (y1 - y0) * 1000.0,
                fill=False, edgecolor="cyan", linewidth=2,
            )
        )
    axes[0].set_xlabel("x [mm]")
    axes[0].set_ylabel("y [mm]")
    axes[0].set_title("Module interface temperature (top face)")
    fig.colorbar(image, ax=axes[0], label="[degC]")

    # Vertical centreline profiles under a module centre and between
    # the modules.
    ny_mid = len(ys) // 2
    xs_mm = xs
    module_x = 0.5 * (FOOTPRINTS[0][0][0] + FOOTPRINTS[0][0][1])
    between_x = 0.060
    i_module = int(np.argmin(np.abs(xs_mm / 1000.0 - module_x)))
    i_between = int(np.argmin(np.abs(xs_mm / 1000.0 - between_x)))
    axes[1].plot(temperature[i_module, ny_mid, :], zs, marker="o",
                 label="under module centre")
    axes[1].plot(temperature[i_between, ny_mid, :], zs, marker="s",
                 label="between modules")
    axes[1].set_xlabel("Temperature [degC]")
    axes[1].set_ylabel("z [mm]")
    axes[1].set_title("Through-thickness profiles (y = centre)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cold_plate_temperature.png", dpi=220)
    plt.close(fig)
    print("Plot generated.")


def write_report(grid_rows, summaries, sensitivity_rows):

    report_path = OUTPUT_DIR / "cold_plate_report.txt"

    lines = [
        "Electronics cold-plate application case",
        "=" * 64,
        "",
        f"Plate: {LX*1000:.0f} x {LY*1000:.0f} x {LZ*1000:.0f} mm, "
        f"Al 6061-T6 k = {K_NOMINAL} W/(m K)",
        f"Two {HEAT_FLUX:.0e} W/m^2 ({HEAT_FLUX/1e4:.0f} W/cm^2) module "
        f"footprints; coolant h = {H_COOLANT} W/(m^2 K) at {T_COOLANT} degC",
        "",
        "Mesh sequence (peak interface temperature)",
        "-" * 64,
        "",
    ]

    for row in grid_rows:
        lines.extend([
            f"Grid {row['cells']} ({row['unknowns']:,} cells, "
            f"{row['linear_solver']})",
            f"  T_peak = {row['t_peak_C']} degC "
            f"(rise {row['rise_peak_K']} K, "
            f"R = {row['thermal_resistance_peak_K_per_W']} K/W)",
            f"  Energy: in {row['q_in_W']} W = bottom {row['q_bottom_W']} W "
            f"+ sides {row['q_sides_W']} W; "
            f"closure rel. error {row['closure_rel_error']}",
            f"  Elapsed {row['elapsed_s']} s; status {row['status']} "
            f"{row['error_message']}",
            "",
        ])

    lines.extend([
        "GCI triples (safety factor 1.25)",
        "-" * 64,
        "",
    ])
    for summary in summaries:
        if summary.get("status") != "success":
            lines.extend([
                f"Triple {summary['triple']}: FAILED ({summary['error_message']})",
                "",
            ])
            continue
        lines.extend([
            f"Triple {summary['triple']}",
            f"  p = {summary['observed_order_p']:.4f}, "
            f"extrapolated = {summary['extrapolated_C']:.4f} degC",
            f"  GCI_fine = {summary['gci_fine_pct']:.4f} %, "
            f"GCI_medium = {summary['gci_medium_pct']:.4f} %, "
            f"asymptotic ratio = {summary['asymptotic_ratio']:.4f}",
            "",
        ])

    base = next(
        (row for row in sensitivity_rows if row["label"] == "base"), None
    )
    lines.extend([
        f"Sensitivity on the {SENSITIVITY_GRID} grid (peak temperature)",
        "-" * 64,
        "",
    ])
    for row in sensitivity_rows:
        if row["status"] != "success":
            lines.extend([f"{row['label']}: FAILED ({row['error_message']})", ""])
            continue
        delta = (
            row["t_peak_C"] - base["t_peak_C"] if base is not None else float("nan")
        )
        lines.extend([
            f"{row['label']}: T_peak = {row['t_peak_C']} degC "
            f"(delta {delta:+.4f} K), closure {row['closure_rel_error']:.2e}",
            "",
        ])

    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Report written to: {report_path.resolve()}")


# ============================================================
# Main
# ============================================================

def main():

    grid_rows = []
    for cells, solver, options in GRID_SEQUENCE:
        label = f"grid_{'x'.join(str(c) for c in cells)}"
        grid_rows.append(
            run_case(cells, label=label, linear_solver=solver,
                     solver_options=options)
        )
        write_csv(OUTPUT_DIR / "grid_results.csv", grid_rows)

    summaries = gci_rows(grid_rows)
    write_csv(OUTPUT_DIR / "gci_summary.csv", summaries)

    sensitivity_rows = []
    for label, overrides in SENSITIVITY_CASES:
        sensitivity_rows.append(
            run_case(SENSITIVITY_GRID, label=label, **overrides)
        )
        write_csv(OUTPUT_DIR / "sensitivity_results.csv", sensitivity_rows)

    successful = [row for row in grid_rows if row["status"] == "success"]
    if successful:
        create_plot(successful[-1])

    write_report(grid_rows, summaries, sensitivity_rows)

    print("\nCold-plate study completed.")
    print(f"Results directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
