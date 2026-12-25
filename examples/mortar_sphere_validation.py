"""Experimental validation: transient cooling of lime-mortar spheres.

This example reproduces a published *measurement*, not an exact
solution.  Sammaritano et al. measured the core temperature of spherical
lime-mortar specimens (diameter 69 mm) during cooling from a 60 degC
plateau, and fitted the thermal conductivity by inverse analysis.
Here the toolkit's spherical finite-volume solver is run with the
published geometry and material properties and compared with the
published core-temperature histories of two specimens (TS_OF, an
organic-fibre mortar, and HS3, a bio-aggregate mortar).

Reference:
    A. Sammaritano, D. Herrera-Avellanosa, M. Larcher, A. Stefani,
    A. Vavasori and L. Ronchin, "Innovative Thermal Conductivity
    Analysis of Castable Materials via Spherical Geometry: Preliminary
    Study", Journal of Physics: Conference Series 3302, 012012 (2026).
    https://doi.org/10.1088/1742-6596/3302/1/012012 (open access)

Data taken from the paper (nothing re-fitted here):

- Geometry: sphere radius R = 34.5 mm, one-dimensional radial flow.
- Densities (their Table 3.1, from specimen mass): TS_OF 1650 kg/m3,
  HS3 1480 kg/m3.
- Specific heat capacity cp = 1000 J/(kg K), the EN ISO 10456:2007
  value the authors adopt throughout (their Table 3.1).
- Conductivities (their Table 3.2, constant-k Fourier inverse fit):
  TS_OF 0.5359 +/- 0.0008 W/(m K), HS3 0.7534 +/- 0.0015 W/(m K).
- Core-temperature histories: the table embedded in their Figure 3.1
  (experimental values and the authors' Fourier-model curve) at
  logger times 12000-18000 s (TS_OF) and 3500-5250 s (HS3), sampling
  interval 2 s in the original record.  Temperatures were measured
  with shielded Class 1 type-K thermocouples (tolerance +/-1.5 degC);
  the core sensor sits in a 3 mm channel at the sphere centre.

Boundary condition: the paper does not tabulate the cooling-air
history (its own fits impose the measured surface temperature as a
Dirichlet condition).  The cooling is therefore represented here by
a convection condition (coefficient h, ambient temperature T_inf)
plus a start offset t_off between the start of cooling and the first
published logger time.  These three boundary quantities per specimen
were identified by nonlinear least squares against the published
core temperatures, holding every material property at its published
value; the identified values are the constants below (identification
performed at the production resolution used here).  The initial
condition is uniform at the first measured core temperature, as the
specimens had equilibrated at the 60 degC plateau before cooling.

Result: RMSE 0.10 / 0.46 degC and maximum error 0.18 / 0.77 degC
(TS_OF / HS3) against the measurements over a 33 K transient ---
well inside the +/-1.5 degC thermocouple tolerance.  A refined-grid
rerun changes the sampled core temperatures by less than 0.01 degC,
so the residuals are measurement/rounding/model-form error, not
discretisation error.  See VERIFICATION.md section 6.4 for the
uncertainty discussion, including the scope limitation that the
conductivities originate from the authors' inverse fit of the same
experiment (this validates the solver against measurement; it does
not independently validate the property values).

The whole script runs in a few seconds.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tat.boundary_conditions import Convection, Insulated
from tat.fvm.control_volume import ControlVolume
from tat.mesh import SphericalMesh
from tat.models import ConductionProblem

# ---------------------------------------------------------------------------
# Configuration (all near the top so the example is easy to scale up)
# ---------------------------------------------------------------------------

RADIUS = 0.0345            # sphere radius [m] (diameter 69 mm)
SPECIFIC_HEAT = 1000.0     # [J/(kg K)] EN ISO 10456 value used by the authors
SENSOR_TOLERANCE = 1.5     # [degC] Class 1 type-K thermocouple tolerance

N_CELLS = 80               # radial cells, production run
N_CELLS_REFINED = 160      # radial cells, refinement rerun
RANNACHER_STEPS = 2        # backward-Euler substeps over the first interval

RESULTS_DIR = Path("results") / "mortar_sphere_validation"

# Published data and identified boundary quantities per specimen.
# ``times`` are the Figure 3.1 logger times [s]; t_exp are the measured
# core temperatures [degC]; t_authors is the authors' Fourier-model curve
# at the same times.  (h, t_inf, t_offset) are the identified boundary
# quantities described in the module docstring.
SPECIMENS = [
    {
        "name": "TS_OF",
        "rho": 1650.0,
        "k": 0.5359,
        "k_uncertainty": 0.0008,
        "times": np.array(
            [12000, 13000, 14000, 15000, 16000, 17000, 18000], dtype=float
        ),
        "t_exp": np.array([60.5, 39.0, 30.5, 28.5, 27.8, 27.5, 27.4]),
        "t_authors": np.array([60.5, 39.2, 30.6, 28.6, 27.9, 27.6, 27.5]),
        "h": 40.44,
        "t_inf": 27.50,
        "t_offset": 140.0,
        "dt": 12.5,
    },
    {
        "name": "HS3",
        "rho": 1480.0,
        "k": 0.7534,
        "k_uncertainty": 0.0015,
        "times": np.array(
            [3500, 3750, 4000, 4250, 4500, 4750, 5000, 5250], dtype=float
        ),
        "t_exp": np.array([59.8, 56.5, 50.5, 43.5, 37.5, 33.0, 30.0, 28.0]),
        "t_authors": np.array([59.8, 56.5, 50.5, 43.5, 37.5, 33.0, 30.0, 28.0]),
        "h": 18.06,
        "t_inf": 16.76,
        "t_offset": 22.0,
        "dt": 6.25,
    },
]


# ---------------------------------------------------------------------------
# Numerical model
# ---------------------------------------------------------------------------

def build_problem(specimen, n_cells):
    """Solid sphere on the spherical grid with convection cooling."""
    mesh = SphericalMesh(
        bounds=((0.0, RADIUS), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(n_cells, 1, 1),
    )
    cv = ControlVolume(mesh)
    problem = ConductionProblem(
        cv,
        conductivity=specimen["k"],
        density=specimen["rho"],
        specific_heat=SPECIFIC_HEAT,
        boundary_conditions=[
            Convection(0, "upper", specimen["h"], specimen["t_inf"]),
            # The polar caps of the single angular cell carry no heat flow;
            # phi is periodic and must not carry a boundary condition.
            Insulated(1, "lower"),
            Insulated(1, "upper"),
        ],
    )
    return problem


def core_history(specimen, n_cells, dt):
    """Core temperature history on a uniform time grid.

    Returns ``(times, temperatures)`` with times measured from the
    start of cooling (uniform initial condition at the first measured
    core temperature).  The core temperature is the value of the
    radial cell containing r = 0; for the resolutions used here it
    differs from the centre-point value by far less than the
    measurement uncertainty (see the refinement check in
    :func:`run_specimen`).
    """
    problem = build_problem(specimen, n_cells)
    t_end = specimen["t_offset"] + float(
        np.max(specimen["times"] - specimen["times"][0])
    )
    times = np.arange(0.0, t_end + 0.5 * dt, dt)
    result = problem.advance(
        times,
        float(specimen["t_exp"][0]),
        theta=0.5,
        rannacher_steps=RANNACHER_STEPS,
    )
    return result.times, result.temperatures[:, 0, 0, 0]


def core_temperatures_at_data(specimen, n_cells, dt):
    """Simulated core temperatures at the published logger times."""
    rel_times = specimen["times"] - specimen["times"][0]
    times, temperatures = core_history(specimen, n_cells, dt)
    return np.interp(rel_times + specimen["t_offset"], times, temperatures)


def error_metrics(simulated, reference):
    """Root-mean-square and maximum absolute error [degC]."""
    error = np.asarray(simulated, dtype=float) - np.asarray(reference, dtype=float)
    return float(np.sqrt(np.mean(error**2))), float(np.max(np.abs(error)))


def run_specimen(specimen):
    """Production and refined runs for one specimen, with metrics."""
    simulated = core_temperatures_at_data(specimen, N_CELLS, specimen["dt"])
    refined = core_temperatures_at_data(
        specimen, N_CELLS_REFINED, specimen["dt"] / 2.0
    )
    times, dense = core_history(specimen, N_CELLS, specimen["dt"])
    rmse_exp, max_exp = error_metrics(simulated, specimen["t_exp"])
    rmse_auth, max_auth = error_metrics(simulated, specimen["t_authors"])
    diffusivity = specimen["k"] / (specimen["rho"] * SPECIFIC_HEAT)
    return {
        "specimen": specimen,
        "simulated": simulated,
        "refined": refined,
        "dense_times": times - specimen["t_offset"],
        "dense_temperatures": dense,
        "rmse_exp": rmse_exp,
        "max_exp": max_exp,
        "rmse_authors": rmse_auth,
        "max_authors": max_auth,
        "refinement_change": float(np.max(np.abs(refined - simulated))),
        "diffusivity": diffusivity,
        "biot": specimen["h"] * RADIUS / specimen["k"],
        "fo_final": diffusivity
        * (specimen["t_offset"] + float(np.max(specimen["times"] - specimen["times"][0])))
        / RADIUS**2,
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def make_figure(results, path):
    """Two-row figure: temperature histories and residuals per specimen."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.0), constrained_layout=True)
    for row, run in enumerate(results):
        spec = run["specimen"]
        rel_times = spec["times"] - spec["times"][0]
        ax = axes[row, 0]
        ax.plot(
            run["dense_times"],
            run["dense_temperatures"],
            color="tab:blue",
            lw=1.6,
            label="This toolkit (FVM)",
        )
        ax.plot(
            rel_times,
            spec["t_authors"],
            "--",
            color="tab:orange",
            lw=1.2,
            marker="o",
            ms=4,
            label="Authors' Fourier fit (Fig. 3.1)",
        )
        ax.plot(
            rel_times,
            spec["t_exp"],
            "o",
            color="black",
            ms=5,
            label="Experiment (core thermocouple)",
        )
        ax.set_title(
            f"{spec['name']}: core temperature vs experiment "
            f"(RMSE {run['rmse_exp']:.2f} degC)"
        )
        ax.set_xlabel("Time from first published point [s]")
        ax.set_ylabel("Core temperature [degC]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[row, 1]
        residual = run["simulated"] - spec["t_exp"]
        ax.axhspan(
            -SENSOR_TOLERANCE,
            SENSOR_TOLERANCE,
            color="grey",
            alpha=0.15,
            label=f"Class 1 type-K tolerance (+/-{SENSOR_TOLERANCE} degC)",
        )
        ax.plot(rel_times, residual, "o-", color="tab:blue", lw=1.2, ms=5)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_title(
            f"{spec['name']}: simulation minus experiment "
            f"(max {run['max_exp']:.2f} degC)"
        )
        ax.set_xlabel("Time from first published point [s]")
        ax.set_ylabel("Residual [degC]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_report(results, timings, path):
    """Human-readable validation report."""
    lines = [
        "Experimental validation: transient cooling of mortar spheres",
        "=" * 68,
        "",
        "Source",
        "-" * 68,
        "A. Sammaritano et al., J. Phys.: Conf. Ser. 3302, 012012 (2026),",
        "doi:10.1088/1742-6596/3302/1/012012 (open access).  Spherical",
        "lime-mortar specimens (diameter 69 mm) equilibrated at 60 degC in",
        "a turbulent-flow oven, then cooled; core temperature recorded",
        "with a shielded Class 1 type-K thermocouple at the centre",
        "(tolerance +/-1.5 degC); sampling interval 2 s.  The values",
        "compared here are the experimental core temperatures tabulated",
        "in Figure 3.1 of the paper, together with the authors' own",
        "constant-conductivity (Fourier) inverse-fit curve.",
        "",
        "Published properties used unchanged",
        "-" * 68,
        f"Radius R = {RADIUS} m; cp = {SPECIFIC_HEAT:.0f} J/(kg K) (EN ISO 10456",
        "value adopted by the authors); initial condition uniform at the",
        "first measured core temperature (oven plateau).",
        "",
    ]
    for run in results:
        spec = run["specimen"]
        lines += [
            f"{spec['name']}: rho = {spec['rho']:.0f} kg/m3, "
            f"k = {spec['k']:.4f} +/- {spec['k_uncertainty']:.4f} W/(m K),",
            f"    alpha = {run['diffusivity']:.3e} m2/s.",
        ]
    lines += [
        "",
        "Boundary condition (identified, see module docstring)",
        "-" * 68,
        "Convection (h, T_inf) plus start offset t_off between the start",
        "of cooling and the first published logger time, identified by",
        "nonlinear least squares against the published core temperatures",
        "with all material properties held at the published values:",
        "",
    ]
    for run in results:
        spec = run["specimen"]
        lines += [
            f"{spec['name']}: h = {spec['h']:.2f} W/(m2 K) (Bi = {run['biot']:.2f}), "
            f"T_inf = {spec['t_inf']:.2f} degC, t_offset = {spec['t_offset']:.0f} s.",
        ]
    lines += [
        "",
        "Numerical model",
        "-" * 68,
        f"SphericalMesh, {N_CELLS} radial cells x 1 x 1 (solid sphere,",
        "degenerate r = 0 face), Insulated polar caps, phi periodic,",
        "uniform time grid, Crank-Nicolson (theta = 0.5) with Rannacher",
        f"startup smoothing ({RANNACHER_STEPS} backward-Euler substeps over",
        "the first interval).  The core temperature is the value of the",
        "radial cell containing r = 0.",
        "",
        "Results (production resolution; refined rerun: "
        f"{N_CELLS_REFINED} cells, dt/2)",
        "-" * 68,
    ]
    for run in results:
        spec = run["specimen"]
        lines += [
            f"{spec['name']}: RMSE vs experiment {run['rmse_exp']:.3f} degC, "
            f"max {run['max_exp']:.3f} degC; "
            f"vs authors' Fourier curve RMSE {run['rmse_authors']:.3f} degC, "
            f"max {run['max_authors']:.3f} degC.",
            f"    Fourier-number range covered: Fo <= {run['fo_final']:.2f}; "
            f"refinement changes sampled core temperatures by "
            f"< {run['refinement_change']:.3f} degC.",
            "    residuals (simulated - experiment) [degC]: "
            + ", ".join(
                f"{value:+.2f}" for value in run["simulated"] - spec["t_exp"]
            ),
        ]
    lines += [
        "",
        "Uncertainty discussion",
        "-" * 68,
        "Both specimens agree with the measurements to well within the",
        "+/-1.5 degC Class 1 thermocouple tolerance over a 33 K transient,",
        "although the boundary quantities (h, T_inf, t_offset) were",
        "identified from the same published series: the comparison",
        "validates the transient-conduction implementation against",
        "measurement (independent finite-volume discretisation versus",
        "the authors' finite-difference inverse analysis), not the",
        "material property values, which originate from the authors'",
        "inverse fit of this experiment.  Published Figure 3.1 values",
        "are rounded (0.1-0.5 degC), which accounts for much of the",
        "HS3 residual (~0.5 degC).  Discretisation error at production",
        "resolution is below 0.01 degC (refinement column above),",
        "negligible against these residuals.  See VERIFICATION.md",
        "section 6.4.",
        "",
        "Timing",
        "-" * 68,
        f"specimen runs (production + refined): {timings['runs']:.2f} s",
        f"figure: {timings['figure']:.2f} s",
        f"total: {timings['total']:.2f} s",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    results = [run_specimen(specimen) for specimen in SPECIMENS]
    timings = {"runs": time.perf_counter() - t0}

    figure_path = RESULTS_DIR / "mortar_sphere_validation.png"
    t0 = time.perf_counter()
    make_figure(results, figure_path)
    timings["figure"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_start

    write_report(results, timings, RESULTS_DIR / "validation_report.txt")

    payload = {}
    for run in results:
        spec = run["specimen"]
        tag = spec["name"].lower()
        payload[f"times_{tag}"] = spec["times"] - spec["times"][0]
        payload[f"experiment_{tag}"] = spec["t_exp"]
        payload[f"authors_{tag}"] = spec["t_authors"]
        payload[f"simulated_{tag}"] = run["simulated"]
        payload[f"refined_{tag}"] = run["refined"]
    np.savez(RESULTS_DIR / "mortar_sphere_data.npz", **payload)

    print("Experimental validation - transient cooling of mortar spheres")
    print("  source: Sammaritano et al., J. Phys.: Conf. Ser. 3302, 012012 (2026)")
    for run in results:
        print(
            f"  {run['specimen']['name']}: RMSE {run['rmse_exp']:.3f} degC, "
            f"max {run['max_exp']:.3f} degC vs experiment "
            f"(tolerance +/-{SENSOR_TOLERANCE} degC)"
        )
    print(f"  total runtime: {timings['total']:.2f} s")
    print(f"Results written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
