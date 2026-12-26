"""Parametric design study: cold plate under flow and duty-cycle variation.

Companion to ``examples/electronics_cold_plate.py`` (VERIFICATION.md
6.8), which establishes mesh convergence and energy closure for a
120 x 80 x 10 mm aluminium 6061-T6 plate dissipating two 270 W
modules at a nominal coolant coefficient h = 5000 W/(m2 K).  This
study turns that single design point into the questions a designer
actually asks:

1. Flow sweep (steady): what does the coolant coefficient come to
   for a stated channel and flow rate, instead of the flat 5000?
   A wide-shallow rectangular channel (80 mm wide x 4 mm high)
   under the plate carries water at 25 degC inlet; h(Q) follows the
   Churchill-Bernstein-free route for internal flow — laminar
   constant-flux Nusselt (Nu = 5.38, one wall heated) below
   Re = 2300, Gnielinski above Re = 3000, linear blend between —
   with the streamwise bulk-temperature rise P/(mdot cp) applied
   to the convection boundary temperature.
2. Duty-cycle transients: 50% square-wave power at 20 s and 120 s
   periods.  The plate's thermal capacitance filters fast cycling;
   the peak-temperature swing, not the mean, sizes the interface.
3. Focused uncertainty: conductivity +/-10% and film coefficient
   +/-25% (correlation scatter) on the steady design point and on
   the fast duty cycle.

Production resolution is the 48 x 32 x 4 grid validated in
VERIFICATION.md 6.8 (peak temperature within 0.1 K of the finest-grid
extrapolation there) with dt = 0.25 s backward-Euler stepping for
the transients, so duty switches land on time-step boundaries.
The lumped film model (uniform h over the channel wall) follows the
same pre-design treatment as the parent example (Dietl & Vasel,
Modelica Conference 2008); coolant-side maldistribution and
two-phase effects are outside its scope.

Run from the project root:
    PYTHONPATH=src MPLBACKEND=Agg python examples/cold_plate_parametric_study.py

Results: results/cold_plate_parametric_study/
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

try:
    from electronics_cold_plate import (
        CP,
        FOOTPRINTS,
        H_SIDE,
        HEAT_FLUX,
        K_NOMINAL,
        LX,
        LY,
        LZ,
        RHO,
        T_COOLANT,
        footprint_flux,
    )
except ImportError:  # imported as a package by the test suite
    from examples.electronics_cold_plate import (
        CP,
        FOOTPRINTS,
        H_SIDE,
        HEAT_FLUX,
        K_NOMINAL,
        LX,
        LY,
        LZ,
        RHO,
        T_COOLANT,
        footprint_flux,
    )

from tat.boundary_conditions import Convection, HeatFlux
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

# ============================================================
# Channel model (stated assumptions; see module docstring)
# ============================================================

CH_WIDTH = 0.080        # m, channel width (plate width)
CH_HEIGHT = 0.004       # m, channel height (wide-shallow assumed)
CH_AREA = CH_WIDTH * CH_HEIGHT
CH_DH = 4.0 * CH_AREA / (2.0 * (CH_WIDTH + CH_HEIGHT))  # hydraulic diameter

# Water at 25 degC (standard property tables).
WATER_RHO, WATER_CP = 997.0, 4182.0
WATER_MU, WATER_K, WATER_PR = 8.90e-4, 0.607, 6.13

CELLS = (48, 32, 4)     # production grid (VERIFICATION.md 6.8)
DT = 0.25               # s, production transient step
T_END = 600.0           # s, transient horizon

RESULTS_DIR = Path("results") / "cold_plate_parametric_study"


def channel_h(flow_m3s):
    """Film coefficient and bulk rise at a volumetric flow rate.

    Returns ``(h, delta_t_bulk, reynolds, nusselt)`` for the full
    540 W dissipation used across the study.
    """
    mdot = WATER_RHO * flow_m3s
    velocity = flow_m3s / CH_AREA
    reynolds = WATER_RHO * velocity * CH_DH / WATER_MU
    delta_t_bulk = 2.0 * 270.0 / (mdot * WATER_CP)

    def gnielinski(re):
        friction = (0.79 * np.log(re) - 1.64) ** -2
        return (
            (friction / 8.0)
            * (re - 1000.0)
            * WATER_PR
            / (1.0 + 12.7 * (friction / 8.0) ** 0.5 * (WATER_PR ** (2.0 / 3.0) - 1.0))
        )

    if reynolds < 2300.0:
        nusselt = 5.38  # laminar, constant flux, one wall heated, wide aspect
    elif reynolds < 3000.0:
        weight = (reynolds - 2300.0) / 700.0
        nusselt = (1.0 - weight) * 5.38 + weight * gnielinski(3000.0)
    else:
        nusselt = gnielinski(reynolds)
    return nusselt * WATER_K / CH_DH, delta_t_bulk, reynolds, nusselt


def _coolant_temperature_field(mesh, delta_t_bulk_mean):
    """Streamwise coolant temperature on the bottom face, (nx, ny, 1)."""
    x_centres = mesh.cell_centers[0]
    profile = T_COOLANT + delta_t_bulk_mean * (x_centres / LX)
    return np.broadcast_to(profile[:, None, None], (len(x_centres), len(mesh.cell_centers[1]), 1)).copy()


def _build_problem(cells, *, conductivity, h_coolant, coolant_field, power_profile):
    mesh = CartesianMesh(bounds=((0.0, LX), (0.0, LY), (0.0, LZ)), cells=cells)
    flux_base = footprint_flux(mesh)[:, :, None]

    def flux(t):
        return flux_base * power_profile(t)

    return mesh, ConductionProblem(
        ControlVolume(mesh),
        conductivity=conductivity,
        density=RHO,
        specific_heat=CP,
        boundary_conditions=[
            HeatFlux(2, "upper", flux if power_profile is not None else flux_base),
            Convection(2, "lower", h_coolant, coolant_field),
            Convection(0, "lower", H_SIDE, T_COOLANT),
            Convection(0, "upper", H_SIDE, T_COOLANT),
            Convection(1, "lower", H_SIDE, T_COOLANT),
            Convection(1, "upper", H_SIDE, T_COOLANT),
        ],
    )


def _peak_interface(temperature, dz, conductivity, flux_now):
    """Peak reconstructed interface temperature over the footprints."""
    fine = temperature[:, :, -1] + flux_now * (dz / 2.0) / conductivity
    mask = _footprint_mask(temperature)
    return float(np.max(fine[mask]))


def _footprint_mask(temperature):
    # Rebuilt from the module-level footprints at the field's resolution.
    nx, ny = temperature.shape[0], temperature.shape[1]
    xs = (np.arange(nx) + 0.5) * (LX / nx)
    ys = (np.arange(ny) + 0.5) * (LY / ny)
    mask = np.zeros((nx, ny), dtype=bool)
    for (x0, x1), (y0, y1) in FOOTPRINTS:
        mask |= (
            (xs[:, None] >= x0) & (xs[:, None] < x1)
            & (ys[None, :] >= y0) & (ys[None, :] < y1)
        )
    return mask


def steady_case(flow_l_min, *, cells=CELLS, k=K_NOMINAL, h_factor=1.0, power=540.0):
    """Steady peak interface temperature at one flow rate."""
    flow = flow_l_min * 1e-3 / 60.0
    h_base, delta_t_bulk, reynolds, nusselt = channel_h(flow)
    h_coolant = h_factor * h_base
    delta_t_mean = delta_t_bulk * (power / 540.0)
    mesh_probe = CartesianMesh(bounds=((0.0, LX), (0.0, LY), (0.0, LZ)), cells=cells)
    mesh, problem = _build_problem(
        cells,
        conductivity=k,
        h_coolant=h_coolant,
        coolant_field=_coolant_temperature_field(mesh_probe, delta_t_mean),
        power_profile=None,
    )
    temperature = np.asarray(problem.solve_steady(), dtype=float)
    dz = LZ / cells[2]
    return {
        "flow_l_min": flow_l_min,
        "h": h_coolant,
        "h_correlation": h_base,
        "reynolds": reynolds,
        "nusselt": nusselt,
        "delta_t_bulk_K": delta_t_mean,
        "t_peak_C": _peak_interface(temperature, dz, k, HEAT_FLUX * (power / 540.0)),
    }


def duty_profile(period, fraction=0.5):
    """Square-wave power fraction: on at t = 0 for ``fraction`` of each period."""

    def profile(t):
        return 1.0 if (t % period) < fraction * period else 0.0

    return profile


def transient_case(
    profile,
    *,
    flow_l_min=8.0,
    cells=CELLS,
    dt=DT,
    t_end=T_END,
    k=K_NOMINAL,
    h_factor=1.0,
    mean_power_fraction=1.0,
):
    """Peak interface-temperature history under a power profile.

    ``profile`` is a callable power fraction of time (or ``None`` for
    continuous full power).  The coolant bulk rise uses the
    cycle-mean power (``mean_power_fraction`` of the 540 W design
    point), a stated simplification of the film model.
    """
    flow = flow_l_min * 1e-3 / 60.0
    h_base, delta_t_bulk, _, _ = channel_h(flow)
    mesh_probe = CartesianMesh(bounds=((0.0, LX), (0.0, LY), (0.0, LZ)), cells=cells)
    coolant_field = _coolant_temperature_field(
        mesh_probe, delta_t_bulk * mean_power_fraction
    )
    mesh, problem = _build_problem(
        cells,
        conductivity=k,
        h_coolant=h_factor * h_base,
        coolant_field=coolant_field,
        power_profile=profile if profile is not None else (lambda t: 1.0),
    )
    times = np.arange(0.0, t_end + 0.5 * dt, dt)
    result = problem.advance(times, T_COOLANT, theta=1.0)
    dz = LZ / cells[2]
    peaks = np.empty(len(times))
    for i, t in enumerate(times):
        fraction = 1.0 if profile is None else profile(float(t))
        peaks[i] = _peak_interface(
            np.asarray(result.temperatures[i], dtype=float),
            dz,
            k,
            HEAT_FLUX * fraction,
        )
    return times, peaks


def _swing(times, peaks, period, tail_cycles=3):
    """Peak-to-mean swing over the final cycles of a duty history."""
    start = times[-1] - tail_cycles * period
    window = peaks[times >= start]
    return float(window.max() - window.min()), float(window.max()), float(window.mean())


def _steady_line():
    return [
        "Steady flow sweep (540 W continuous; production grid 48x32x4)",
        "-" * 68,
        "flow [L/min]   Re        Nu      h [W/m2K]   bulk rise [K]   T_peak [C]",
    ]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    rows_csv = ["case,flow_l_min,h_W_m2K,t_peak_C,note"]

    lines = [
        "Cold-plate parametric design study (companion to VERIFICATION.md 6.8)",
        "=" * 68,
        "",
        f"channel: {CH_WIDTH * 1e3:.0f} mm wide x {CH_HEIGHT * 1e3:.0f} mm high, "
        f"Dh = {CH_DH * 1e3:.2f} mm; water at 25 C inlet",
        f"plate: 6061-T6 120x80x10 mm, k = {K_NOMINAL:.0f} W/(m K), "
        f"two 30 W/cm2 modules (540 W)",
        "",
    ]

    # --- steady flow sweep -------------------------------------------------
    lines += _steady_line()
    sweep = []
    for flow_l_min in (1.0, 2.0, 4.0, 8.0, 16.0):
        case = steady_case(flow_l_min)
        sweep.append(case)
        lines.append(
            f"{flow_l_min:11.0f}   {case['reynolds']:7.0f}   "
            f"{case['nusselt']:6.1f}   {case['h']:9.0f}   "
            f"{case['delta_t_bulk_K']:13.2f}   {case['t_peak_C']:10.2f}"
        )
        rows_csv.append(
            f"steady,{flow_l_min},{case['h']:.1f},{case['t_peak_C']:.3f},continuous"
        )
    # Flow rate at which the correlation reaches the parent study's h.
    lo, hi = 1.0, 200.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if channel_h(mid * 1e-3 / 60.0)[0] < 5000.0:
            lo = mid
        else:
            hi = mid
    lines.append(
        "reference: the parent study's flat h = 5000 W/(m2 K) at 25 C bulk "
        "gives 60.52 C on this grid (VERIFICATION.md 6.8); the correlation "
        f"reaches h = 5000 at about {0.5 * (lo + hi):.0f} L/min in this channel."
    )
    lines.append("")

    # --- steady uncertainty at the base flow -------------------------------
    lines += [
        "Steady uncertainty at 8 L/min (nominal peak from the sweep above)",
        "-" * 68,
    ]
    base_peak = next(c["t_peak_C"] for c in sweep if c["flow_l_min"] == 8.0)
    for label, kwargs in (
        ("k -10%", {"k": 0.9 * K_NOMINAL}),
        ("k +10%", {"k": 1.1 * K_NOMINAL}),
        ("h -25%", {"h_factor": 0.75}),
        ("h +25%", {"h_factor": 1.25}),
        ("worst corner (k -10%, h -25%)", {"k": 0.9 * K_NOMINAL, "h_factor": 0.75}),
    ):
        case = steady_case(8.0, **kwargs)
        lines.append(
            f"  {label:32s} T_peak {case['t_peak_C']:7.2f} C "
            f"({case['t_peak_C'] - base_peak:+.2f} K vs nominal)"
        )
        rows_csv.append(f"steady_U,{label},,,{case['t_peak_C']:.3f}")

    # --- transients ---------------------------------------------------------
    lines += ["", "Duty-cycle transients at 8 L/min (600 s, dt = 0.25 s, BE)", "-" * 68]
    histories = {}
    continuous_times, continuous = transient_case(None)
    histories["continuous"] = (continuous_times, continuous)
    lines.append(
        f"  continuous step: T_peak(600 s) = {continuous[-1]:.2f} C "
        f"(steady check: {base_peak:.2f} C)"
    )
    for label, period in (("duty 50%, period 20 s", 20.0), ("duty 50%, period 120 s", 120.0)):
        times, peaks = transient_case(
            duty_profile(period), mean_power_fraction=0.5
        )
        histories[label] = (times, peaks)
        swing, peak, mean = _swing(times, peaks, period)
        lines.append(
            f"  {label}: final-cycle swing {swing:.2f} K, "
            f"peak {peak:.2f} C, mean {mean:.2f} C"
        )
        rows_csv.append(f"transient,{label},,,{peak:.3f}")
    worst_times, worst = transient_case(
        duty_profile(20.0), mean_power_fraction=0.5,
        k=0.9 * K_NOMINAL, h_factor=0.75,
    )
    histories["worst corner, duty 20 s"] = (worst_times, worst)
    swing_w, peak_w, _ = _swing(worst_times, worst, 20.0)
    lines.append(
        f"  worst corner (k -10%, h -25%), duty 20 s: peak {peak_w:.2f} C, "
        f"swing {swing_w:.2f} K"
    )
    rows_csv.append(f"transient,worst_corner_duty20,,,{peak_w:.3f}")

    # --- plot ----------------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(
        [c["flow_l_min"] for c in sweep],
        [c["t_peak_C"] for c in sweep],
        marker="o",
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("coolant flow rate [L/min]")
    axes[0].set_ylabel("peak interface temperature [degC]")
    axes[0].set_title("Steady flow sweep (540 W)")
    axes[0].grid(alpha=0.3, which="both")
    style = {
        "continuous": ("tab:blue", "-"),
        "duty 50%, period 20 s": ("tab:orange", "-"),
        "duty 50%, period 120 s": ("tab:green", "-"),
        "worst corner, duty 20 s": ("tab:red", "--"),
    }
    for label, (times, peaks) in histories.items():
        color, linestyle = style[label]
        axes[1].plot(times, peaks, color=color, ls=linestyle, lw=1.1, label=label)
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("peak interface temperature [degC]")
    axes[1].set_title("Duty-cycle transients at 8 L/min")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "parametric_study.png", dpi=150)
    plt.close(fig)

    turbulent = next(c for c in sweep if c["reynolds"] >= 3000.0)
    lines += [
        "",
        "Design reading",
        "-" * 68,
        "Below transition (Q <= 4 L/min here, laminar Nu = 5.38) the peak",
        f"interface temperature exceeds {min(c['t_peak_C'] for c in sweep[:3]):.0f} C at 540 W:",
        "this channel sizing cannot remove the load in the laminar regime.",
        f"The first turbulent point ({turbulent['flow_l_min']:.0f} L/min, "
        f"h = {turbulent['h']:.0f}) brings the peak to {turbulent['t_peak_C']:.1f} C;",
        "further flow yields diminishing returns (film coefficient grows",
        "roughly with flow^0.8 while bulk rise falls as 1/flow).",
        "",
        f"Timing: total {time.perf_counter() - t_start:.1f} s",
        "",
    ]
    (RESULTS_DIR / "report.txt").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    (RESULTS_DIR / "results.csv").write_text(
        "\n".join(rows_csv), encoding="utf-8", newline="\n"
    )

    print("Cold-plate parametric design study")
    for case in sweep:
        print(
            f"  Q={case['flow_l_min']:.0f} L/min: h={case['h']:.0f} W/m2K, "
            f"T_peak={case['t_peak_C']:.2f} C"
        )
    print(f"Results written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
