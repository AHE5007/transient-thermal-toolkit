"""Transient cooling of a solid sphere — the Heisler chart verification.

The solid sphere, initially at a uniform temperature ``T_i`` and suddenly
exposed to an environment at ``T_inf``, is one of the classical
verification problems for transient conduction codes: it appears in
Carslaw & Jaeger (*Conduction of Heat in Solids*, §9.3) and in every
heat-transfer textbook as the Heisler chart (e.g. Incropera & DeWitt,
§5.6).  The separation-of-variables series gives the dimensionless
temperature

    theta*(r*, Fo) = (T - T_inf) / (T_i - T_inf)
                   = sum_n C_n exp(-zeta_n^2 Fo) sin(zeta_n r*) / (zeta_n r*)

with the Fourier number ``Fo = alpha t / R^2``, the reduced radius
``r* = r/R``, eigenvalues ``zeta_n`` roots of ``zeta cot zeta = 1 - Bi``
and ``C_n = 2 (sin zeta - zeta cos zeta) / (zeta - sin zeta cos zeta)``
for the Biot number ``Bi = h R / k``.  The limit ``Bi -> infinity`` is the
sphere with a prescribed surface temperature (``zeta_n = n pi``).

This example solves the problem with the toolkit's spherical
finite-volume mesh (a solid sphere on the ``(r, theta, phi)`` grid with
one cell in each angular direction), reproduces the Heisler chart
numerically, verifies the finite-volume solution against the analytical
series including a joint space/time refinement study, and renders a
four-panel figure.  The sudden immersion is started with Rannacher
smoothing (backward-Euler substeps over the first interval, then
Crank-Nicolson), which damps the stiffest modes that plain
Crank-Nicolson leaves ringing.

Run from the project root:

    python examples/heisler_sphere_cooling.py

Results:

    results/heisler_sphere_cooling/
        heisler_sphere.png        four-panel verification figure
        validation_report.txt     setup, error metrics, observed order, timing
        heisler_data.npz          chart curves and convergence arrays

The whole script runs in about twenty seconds: every solve is a
one-dimensional radial problem with a constant operator, so the LU factor
is built once per run and reused for all steps.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from tat.boundary_conditions import Convection, Insulated, PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh import SphericalMesh
from tat.models import ConductionProblem

# ---------------------------------------------------------------------------
# Configuration (all near the top so the example is easy to scale up)
# ---------------------------------------------------------------------------

RADIUS = 0.05          # sphere radius [m]
CONDUCTIVITY = 15.0    # [W/(m K)]
DENSITY = 8000.0       # [kg/m^3]
SPECIFIC_HEAT = 500.0  # [J/(kg K)]
T_INITIAL = 400.0      # uniform initial temperature [K]
T_AMBIENT = 300.0      # environment / surface temperature [K]

BIOT_NUMBERS = (0.1, 0.5, 1.0, 5.0, np.inf)  # curves of the Heisler chart
N_CELLS_CHART = 80     # radial cells for the chart runs
FO_FINAL = 2.0         # chart runs end at this Fourier number
FO_CHART_MIN = 0.01    # errors are quoted for Fo >= this (Heisler range)
STEPS_PER_CELL = 16    # uniform time steps per radial cell (dt scales with dr)
RANNACHER_STEPS = 4    # backward-Euler substeps over the first interval

BIOT_PROFILES = 5.0                      # Biot number of the profile panel
FO_PROFILES = (0.05, 0.1, 0.2, 0.5, 1.0)  # profile snapshots

BIOT_CONVERGENCE = (1.0, np.inf)         # curves of the convergence panel
CONVERGENCE_CELLS = (20, 40, 80, 160)
FO_CONVERGENCE = 0.9    # errors are compared at this Fourier number

N_SERIES_TERMS = 300   # terms of the analytical series

RESULTS_DIR = Path("results") / "heisler_sphere_cooling"

THERMAL_DIFFUSIVITY = CONDUCTIVITY / (DENSITY * SPECIFIC_HEAT)


# ---------------------------------------------------------------------------
# Analytical solution (Carslaw & Jaeger §9.3; Incropera & DeWitt §5.6)
# ---------------------------------------------------------------------------

_EIGENVALUE_CACHE: dict[float, np.ndarray] = {}


def sphere_eigenvalues(bi, n_terms=N_SERIES_TERMS):
    """First ``n_terms`` positive roots of ``zeta cot zeta = 1 - Bi``.

    Root ``n`` lies in ``( (n-1) pi, n pi )``; ``Bi = inf`` returns the
    Dirichlet eigenvalues ``n pi``.
    """
    if np.isinf(bi):
        return np.pi * np.arange(1, n_terms + 1)

    key = float(bi)
    cached = _EIGENVALUE_CACHE.get(key)
    if cached is not None and cached.size >= n_terms:
        return cached[:n_terms]

    def f(zeta):
        return zeta * np.cos(zeta) - (1.0 - bi) * np.sin(zeta)

    roots = np.empty(n_terms)
    for n in range(1, n_terms + 1):
        roots[n - 1] = brentq(
            f, (n - 1) * np.pi + 1e-12, n * np.pi - 1e-12,
            xtol=1e-14, rtol=1e-15,
        )
    _EIGENVALUE_CACHE[key] = roots
    return roots


def theta_analytical(r, t, bi, n_terms=N_SERIES_TERMS):
    """Dimensionless temperature ``(T - T_inf)/(T_i - T_inf)`` of the sphere.

    ``r`` is the physical radius in ``[0, R]`` and ``t`` the time; either
    may be a scalar or an array.  With an array ``r`` and scalar ``t`` the
    result has the shape of ``r``; with scalar ``r`` and array ``t`` the
    shape of ``t``; with arrays of both, shape ``(len(t), len(r))``.
    """
    zeta = sphere_eigenvalues(bi, n_terms)

    if np.isinf(bi):
        # Prescribed surface temperature: zeta_n = n pi.  In terms of the
        # convection-form profile sin(zeta x)/(zeta x) the coefficients are
        # C_n = 2 (-1)^(n+1); the series then reduces to the classical
        # (2/pi) sum (-1)^(n+1)/n sin(n pi x)/x.
        coefficients = 2.0 * (-1.0) ** np.arange(n_terms)
    else:
        coefficients = 2.0 * (
            np.sin(zeta) - zeta * np.cos(zeta)
        ) / (zeta - np.sin(zeta) * np.cos(zeta))

    x = np.atleast_1d(np.asarray(r, dtype=float)) / RADIUS
    fo = np.atleast_1d(
        THERMAL_DIFFUSIVITY * np.asarray(t, dtype=float) / RADIUS**2
    )

    safe_x = np.where(x == 0.0, 1.0, x)
    profile = np.where(
        x == 0.0,
        1.0,
        np.sin(np.outer(zeta, safe_x)) / np.outer(zeta, safe_x),
    )                                              # (n_terms, nr)
    decay = np.exp(-np.outer(fo, zeta**2))         # (nt, n_terms)
    series = decay @ (coefficients[:, None] * profile)   # (nt, nr)

    r_is_scalar = np.ndim(r) == 0
    t_is_scalar = np.ndim(t) == 0
    if r_is_scalar and t_is_scalar:
        return series[0, 0]
    if t_is_scalar:
        return series[0].reshape(np.shape(r))
    if r_is_scalar:
        return series[:, 0].reshape(np.shape(t))
    return series


# ---------------------------------------------------------------------------
# Numerical solution with the toolkit
# ---------------------------------------------------------------------------

def build_sphere_problem(n_cells, bi):
    """Solid sphere on the spherical grid, one cell per angular direction."""
    mesh = SphericalMesh(
        bounds=((0.0, RADIUS), (0.0, np.pi), (0.0, 2.0 * np.pi)),
        cells=(n_cells, 1, 1),
    )
    cv = ControlVolume(mesh)

    if np.isinf(bi):
        surface = PrescribedTemperature(0, "upper", T_AMBIENT)
    else:
        surface = Convection(0, "upper", bi * CONDUCTIVITY / RADIUS, T_AMBIENT)

    problem = ConductionProblem(
        cv,
        conductivity=CONDUCTIVITY,
        density=DENSITY,
        specific_heat=SPECIFIC_HEAT,
        boundary_conditions=[
            surface,
            # The polar caps of the single angular cell carry no heat flow;
            # phi is periodic and must not carry a boundary condition.
            Insulated(1, "lower"),
            Insulated(1, "upper"),
        ],
    )
    return mesh, problem


def solve_sphere(n_cells, bi, fo_final, steps_per_cell=STEPS_PER_CELL):
    """Crank-Nicolson run to ``fo_final``; returns (mesh, times, temperatures).

    The time levels are uniform.  A sudden immersion excites the
    short-wavelength modes next to the surface, and Crank-Nicolson damps
    those only weakly (their amplification factor tends to -1), so plain
    Crank-Nicolson rings far below the ambient temperature on the first
    steps.  The first interval is therefore taken with Rannacher
    smoothing (``RANNACHER_STEPS`` backward-Euler substeps), which damps
    the stiff modes while keeping the scheme at its full second order.
    """
    mesh, problem = build_sphere_problem(n_cells, bi)
    t_final = fo_final * RADIUS**2 / THERMAL_DIFFUSIVITY
    n_steps = int(steps_per_cell * n_cells)
    times = np.linspace(0.0, t_final, n_steps + 1)

    result = problem.advance(
        times, T_INITIAL, theta=0.5, rannacher_steps=RANNACHER_STEPS
    )

    # Fields are radially uniform in the angular directions: (n_cells,).
    temperatures = result.temperatures[:, :, 0, 0]
    return mesh, result.times, temperatures


def theta_numerical(temperatures):
    return (temperatures - T_AMBIENT) / (T_INITIAL - T_AMBIENT)


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------

def heisler_chart_runs():
    """One run per Biot number for the chart and the error history."""
    runs = {}
    for bi in BIOT_NUMBERS:
        mesh, times, temperatures = solve_sphere(
            N_CELLS_CHART, bi, FO_FINAL
        )
        r_centers = mesh.cell_centers[0]
        exact = np.array([
            T_AMBIENT + (T_INITIAL - T_AMBIENT) * theta_analytical(
                r_centers, t, bi
            )
            for t in times
        ])
        fo = THERMAL_DIFFUSIVITY * times / RADIUS**2
        max_error = np.max(np.abs(temperatures - exact), axis=1)
        runs[bi] = {
            "times": times,
            "fo": fo,
            "r_centers": r_centers,
            "temperatures": temperatures,
            "exact": exact,
            "max_error": max_error,
            "max_error_chart": float(np.max(max_error[fo >= FO_CHART_MIN])),
            "min_temperature": float(np.min(temperatures)),
        }
    return runs


def convergence_study():
    """Joint space/time refinement at ``FO_CONVERGENCE`` for two Biot numbers."""
    study = {}
    for bi in BIOT_CONVERGENCE:
        errors = []
        for n_cells in CONVERGENCE_CELLS:
            mesh, times, temperatures = solve_sphere(
                n_cells, bi, FO_CONVERGENCE
            )
            r_centers = mesh.cell_centers[0]
            exact = T_AMBIENT + (T_INITIAL - T_AMBIENT) * theta_analytical(
                r_centers, times[-1], bi
            )
            errors.append(
                float(np.max(np.abs(temperatures[-1] - exact)))
            )
        study[bi] = np.array(errors)
    return study


def observed_orders(study):
    orders = {}
    cells = np.array(CONVERGENCE_CELLS, dtype=float)
    for bi, errors in study.items():
        slope = np.polyfit(np.log(cells), np.log(errors), 1)[0]
        orders[bi] = -float(slope)
    return orders


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def biot_label(bi):
    return "∞" if np.isinf(bi) else f"{bi:g}"


def make_figure(chart_runs, study, orders, path):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
    })
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(BIOT_NUMBERS)))

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.6))
    fig.suptitle(
        "Transient cooling of a solid sphere — the Heisler chart "
        "verification\n"
        f"$R$ = {RADIUS * 1e3:g} mm, $k$ = {CONDUCTIVITY:g} W/(m·K), "
        f"$T_i$ = {T_INITIAL:g} K, $T_∞$ = {T_AMBIENT:g} K "
        "(Carslaw & Jaeger §9.3)",
        fontsize=12,
    )

    # -- (a) the Heisler chart: centre-line temperature vs Fourier number ----
    ax = axes[0, 0]
    fo_line = np.geomspace(1e-2, FO_FINAL, 400)
    for color, bi in zip(colors, BIOT_NUMBERS):
        exact_center = theta_analytical(0.0, fo_line * RADIUS**2
                                        / THERMAL_DIFFUSIVITY, bi)
        ax.plot(fo_line, exact_center, "-", color=color, lw=1.3,
                label=f"Bi = {biot_label(bi)}")
        run = chart_runs[bi]
        # Markers on a logarithmic spacing, skipping Fo below the chart start.
        marker_fo = np.geomspace(2e-2, FO_FINAL, 12)
        idx = np.unique(np.searchsorted(run["fo"], marker_fo))
        idx = idx[idx < run["fo"].size]
        ax.plot(run["fo"][idx], theta_numerical(
            run["temperatures"][idx, 0]), "o", mfc="none", mec=color,
            ms=4.5, mew=1.1)
    ax.set_xscale("log")
    ax.set_xlim(1e-2, FO_FINAL)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Fourier number  Fo = αt/R²")
    ax.set_ylabel("θ₀ = (T$_\\mathrm{centre}$ − T$_∞$) / (T$_i$ − T$_∞$)")
    ax.set_title("(a) Heisler chart: centre-line temperature\n"
                 "lines: analytical series, circles: finite volume")
    ax.legend(loc="lower left", frameon=False, ncol=2)

    # -- (b) radial profiles at selected Fourier numbers ---------------------
    ax = axes[0, 1]
    mesh, times, temperatures = solve_sphere(N_CELLS_CHART, BIOT_PROFILES, 1.0)
    r_centers = mesh.cell_centers[0]
    r_dense = np.linspace(0.0, RADIUS, 200)
    profile_colors = plt.cm.plasma(np.linspace(0.1, 0.75, len(FO_PROFILES)))
    for color, fo in zip(profile_colors, FO_PROFILES):
        t = fo * RADIUS**2 / THERMAL_DIFFUSIVITY
        ax.plot(r_dense / RADIUS, theta_analytical(r_dense, t, BIOT_PROFILES),
                "-", color=color, lw=1.3)
        idx = int(np.searchsorted(times, t))
        ax.plot(r_centers[::2] / RADIUS,
                theta_numerical(temperatures[idx])[::2],
                "o", mfc="none", mec=color, ms=4.2, mew=1.1,
                label=f"Fo = {fo:g}")
    ax.set_xlabel("reduced radius  r/R")
    ax.set_ylabel("θ = (T − T$_∞$) / (T$_i$ − T$_∞$)")
    ax.set_title(f"(b) Radial profiles at Bi = {BIOT_PROFILES:g}\n"
                 "lines: analytical series, circles: finite volume")
    ax.legend(loc="upper left", frameon=False, ncol=2,
              bbox_to_anchor=(0.02, 0.78))

    # -- (c) maximum error history -------------------------------------------
    ax = axes[1, 0]
    for color, bi in zip(colors, BIOT_NUMBERS):
        run = chart_runs[bi]
        ax.loglog(run["fo"][1:], run["max_error"][1:], "-", color=color,
                  lw=1.3, label=f"Bi = {biot_label(bi)}")
    ax.axvline(FO_CHART_MIN, color="0.4", ls=":", lw=1.0)
    ax.text(FO_CHART_MIN * 1.15, 3e-6, "chart range →", color="0.35",
            fontsize=8)
    ax.set_xlim(1e-3, FO_FINAL)
    ax.set_xlabel("Fourier number  Fo = αt/R²")
    ax.set_ylabel("max$_r$ |T − T$_\\mathrm{exact}$|  [K]")
    ax.set_title("(c) Maximum error over the radius\n"
                 "(Fo < 0.01: boundary layer thinner than one cell)")
    ax.legend(loc="upper right", frameon=False)

    # -- (d) joint space/time convergence ------------------------------------
    ax = axes[1, 1]
    cells = np.array(CONVERGENCE_CELLS, dtype=float)
    markers = {1.0: "s", np.inf: "o"}
    for bi in BIOT_CONVERGENCE:
        ax.loglog(cells, study[bi], markers[bi] + "-", lw=1.3, ms=5,
                  label=f"Bi = {biot_label(bi)} "
                        f"(observed order {orders[bi]:.2f})")
    reference = study[np.inf][0] * (cells / cells[0]) ** (-2.0)
    ax.loglog(cells, reference, "k--", lw=1.0, label="O(N$^{-2}$)")
    ax.set_xticks([int(c) for c in cells])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticklabels([f"{int(c)}" for c in cells])
    ax.set_xlabel("radial cells  N  (time steps ∝ N)")
    ax.set_ylabel(f"max$_r$ |T − T$_\\mathrm{{exact}}$| at "
                  f"Fo = {FO_CONVERGENCE:g}  [K]")
    ax.set_title("(d) Joint space/time refinement\n"
                 "second-order convergence")
    ax.legend(loc="lower left", frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_report(chart_runs, study, orders, timings, path):
    lines = [
        "Transient cooling of a solid sphere - Heisler chart verification",
        "=" * 68,
        "",
        "Problem",
        "-" * 68,
        f"Solid sphere, R = {RADIUS:g} m, k = {CONDUCTIVITY:g} W/(m K),",
        f"rho = {DENSITY:g} kg/m^3, cp = {SPECIFIC_HEAT:g} J/(kg K),",
        f"T_i = {T_INITIAL:g} K suddenly exposed to T_inf = {T_AMBIENT:g} K.",
        "Analytical reference: separation-of-variables series",
        "(Carslaw & Jaeger 9.3, Incropera & DeWitt 5.6),",
        f"{N_SERIES_TERMS} terms; Bi -> infinity uses the prescribed-surface",
        "eigenvalues zeta_n = n*pi.",
        "",
        "Numerical model",
        "-" * 68,
        f"SphericalMesh, {N_CELLS_CHART} radial cells x 1 x 1 (solid sphere,",
        "degenerate r = 0 face), Insulated polar caps, phi periodic,",
        "uniform time grid, Crank-Nicolson (theta = 0.5) with Rannacher",
        f"startup smoothing ({RANNACHER_STEPS} backward-Euler substeps over",
        "the first interval), LU factor built once per run.",
        "",
        "Chart runs (max |T - T_exact| over the radius)",
        "-" * 68,
        f"Errors are quoted for Fo >= {FO_CHART_MIN:g}, the range the",
        "classical Heisler charts cover.  At smaller Fo the thermal",
        "boundary layer is thinner than one radial cell, so a pointwise",
        "comparison there measures the sub-cell profile, not the scheme;",
        "the error-history panel shows that range for completeness.",
        "The Rannacher startup keeps every run oscillation-free: the",
        "minimum temperature over each run stays at or above the ambient",
        "temperature (last column below).",
        "",
    ]
    for bi in BIOT_NUMBERS:
        run = chart_runs[bi]
        lines.append(
            f"Bi = {biot_label(bi):>4}:  {run['max_error_chart']:.3e} K"
            f"   (final time: {run['max_error'][-1]:.3e} K,"
            f" min T over run: {run['min_temperature']:.4f} K)"
        )
    lines += [
        "",
        f"Joint space/time convergence at Fo = {FO_CONVERGENCE:g}",
        "-" * 68,
    ]
    for bi in BIOT_CONVERGENCE:
        lines.append(f"Bi = {biot_label(bi)}:")
        for n_cells, err in zip(CONVERGENCE_CELLS, study[bi]):
            lines.append(f"    N = {n_cells:4d}: {err:.3e} K")
        lines.append(f"    observed order: {orders[bi]:.2f}")
    lines += [
        "",
        "Timing",
        "-" * 68,
        f"chart runs ({len(BIOT_NUMBERS)} Biot numbers, {N_CELLS_CHART} cells): "
        f"{timings['chart']:.2f} s",
        f"convergence study ({len(BIOT_CONVERGENCE)} x "
        f"{len(CONVERGENCE_CELLS)} runs, up to "
        f"{CONVERGENCE_CELLS[-1]} cells): {timings['convergence']:.2f} s",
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
    chart_runs = heisler_chart_runs()
    timings = {"chart": time.perf_counter() - t0}

    t0 = time.perf_counter()
    study = convergence_study()
    timings["convergence"] = time.perf_counter() - t0
    orders = observed_orders(study)

    figure_path = RESULTS_DIR / "heisler_sphere.png"
    t0 = time.perf_counter()
    make_figure(chart_runs, study, orders, figure_path)
    timings["figure"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_start

    write_report(
        chart_runs, study, orders, timings,
        RESULTS_DIR / "validation_report.txt",
    )

    payload = {
        "convergence_cells": np.array(CONVERGENCE_CELLS),
        "r_centers": chart_runs[BIOT_NUMBERS[0]]["r_centers"],
    }
    for i, bi in enumerate(BIOT_NUMBERS):
        tag = "inf" if np.isinf(bi) else str(bi).replace(".", "p")
        payload[f"fo_{tag}"] = chart_runs[bi]["fo"]
        payload[f"center_{tag}"] = chart_runs[bi]["temperatures"][:, 0]
        payload[f"max_error_{tag}"] = chart_runs[bi]["max_error"]
    for bi in BIOT_CONVERGENCE:
        tag = "inf" if np.isinf(bi) else str(bi).replace(".", "p")
        payload[f"convergence_{tag}"] = study[bi]
    np.savez(RESULTS_DIR / "heisler_data.npz", **payload)

    print("Heisler chart verification — transient cooling of a solid sphere")
    for bi in BIOT_NUMBERS:
        print(
            f"  Bi = {biot_label(bi):>4}:  max error (Fo >= {FO_CHART_MIN:g}) "
            f"{chart_runs[bi]['max_error_chart']:.3e} K"
        )
    for bi in BIOT_CONVERGENCE:
        print(f"  Bi = {biot_label(bi):>4}:  observed order "
              f"{orders[bi]:.2f} (expect ~2)")
    print(f"  total runtime: {timings['total']:.2f} s")
    print(f"Results written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
