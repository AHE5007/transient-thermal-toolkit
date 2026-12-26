"""Experimental validation: transient heating of a wind-tunnel rod.

This example reproduces a published *measurement*, not an exact
solution, and — unlike the mortar-sphere case — it fits no parameter to
the compared data.  Aluminium rods (diameter 3.175 mm, length 150 mm)
were heated at one end in a wind tunnel with a 5 m/s crossflow and
instrumented with six thermocouples along the axis; the dataset
(Tomanek & Stutts, Mendeley Data, DOI 10.17632/sbcf36976g.1, CC-BY 4.0)
publishes the raw excess-temperature histories.  Related paper:
doi:10.1016/j.applthermaleng.2020.116362.  The CSV files in
``examples/data/rod_wind_tunnel/`` are the repository conversions of
the original spreadsheets (distributed via the companion GitHub
mirror); runs ``50al1`` and ``100al1`` are used here (the filename
number is the dataset's nominal boundary-temperature class, which does
not enter the simulation — the measured TC1 history itself is imposed).

Model (one-dimensional fin equation on ``src/tat``):

- axial conduction with the published, directly measured density
  (2767.99 kg/m3) and specific heat (896 J/kg/K);
- conductivity from handbook values: nominal 167 W/(m K) (6061-T6,
  the grade whose cp matches the published 896), propagated as an
  uncertainty band k in [130, 237] W/(m K) spanning commercial
  aluminium alloys, because the rod stock grade is not reported;
- lateral cooling by the 5 m/s crossflow as a distributed sink
  -(hP/A)(T - T_inf) with h from the Churchill-Bernstein correlation
  (air at 300 K film temperature), propagated as h x [0.85, 1.20];
  in the toolkit the sink is a volumetric source lagged at the
  previous time level (the lag error is quantified by the refined
  rerun: at most 0.07 degC);
- hot end: the measured TC1 excess-temperature history (1 s moving
  average) imposed as the boundary temperature; tip: adiabatic;
  initial condition: uniform at ambient (zero excess).

Thermocouples TC2-TC6 are therefore genuine predictions.  Repeat runs
at the 100-class condition in the dataset agree within ~0.5 degC, which
sets the floor on any meaningful discrepancy.  As a reference only,
the dataset authors' inverse-fit estimates for the two runs used here
are k = 146.5 (h = 141.5) W/(m K) for 50al1 and k = 148.7 (h = 139.0)
for 100al1; their fitted curves are shown dashed but no toolkit
parameter was adjusted to obtain them.

Run it with
``PYTHONPATH=src MPLBACKEND=Agg python examples/validation_rod_wind_tunnel.py``;
``tests/verification/test_experimental_validation_rod.py`` guards a
coarse-resolution reproduction.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tat.boundary_conditions import Insulated, PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem

# Published rod data (Tomanek & Stutts dataset record).
RHO = 2767.99          # kg/m3, directly measured in the dataset
SPECIFIC_HEAT = 896.0  # J/(kg K), published value
DIAMETER = 0.003175    # m (1/8 inch rod stock)
LENGTH = 0.150         # m, heater face to tip
WIND_SPEED = 5.0       # m/s crossflow for the *_al1 runs
X_TC = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])  # thermocouple stations [m]

# A-priori inputs (nothing fitted to the compared histories).
K_NOMINAL = 167.0      # W/(m K), 6061-T6 handbook value
K_BAND = (130.0, 237.0)  # commercial aluminium alloy range [W/(m K)]
H_FACTORS = (0.85, 1.20)  # Churchill-Bernstein correlation scatter

N_CELLS = 150          # axial cells, production run (dx = 1 mm)
DT = 0.5               # s, production time step
N_CELLS_REFINED = 300
RANNACHER_STEPS = 2    # backward-Euler substeps over the first interval
SMOOTH_TC1 = 5         # samples (1 s at the 0.2 s logger rate)

DATA_DIR = Path(__file__).resolve().parent / "data" / "rod_wind_tunnel"
RESULTS_DIR = Path("results") / "validation_rod_wind_tunnel"

# Authors' inverse-fit estimates (reference only; see module docstring).
FITTED_REFERENCE = {
    "50al1": (146.47, 141.49),
    "100al1": (148.71, 139.01),
}


def churchill_bernstein_h(velocity=WIND_SPEED, diameter=DIAMETER):
    """Crossflow film coefficient for the bare rod [W/(m2 K)].

    Air properties at a 300 K film temperature (the dataset's own
    estimator uses the same correlation family); the correlation
    scatter is carried by :data:`H_FACTORS`, not hidden here.
    """
    rho_air, mu_air, prandtl, k_air = 1.177, 1.846e-5, 0.707, 0.0263
    reynolds = rho_air * velocity * diameter / mu_air
    nusselt = 0.3 + (
        0.62
        * reynolds**0.5
        * prandtl ** (1.0 / 3.0)
        / (1.0 + (0.4 / prandtl) ** (2.0 / 3.0)) ** 0.25
        * (1.0 + (reynolds / 282000.0) ** (5.0 / 8.0)) ** (4.0 / 5.0)
    )
    return nusselt * k_air / diameter


H_CB = churchill_bernstein_h()


def load_run(name):
    """Published excess-temperature histories for one run."""
    path = DATA_DIR / f"{name}.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    times = np.asarray(data["Time"], dtype=float)
    excess = {
        f"TC{i}": np.asarray(data[f"TC{i}"], dtype=float) for i in range(1, 7)
    }
    kernel = np.ones(SMOOTH_TC1) / SMOOTH_TC1
    tc1_smooth = np.convolve(
        np.pad(excess["TC1"], SMOOTH_TC1 // 2, mode="edge"), kernel, mode="valid"
    )
    return times, excess, tc1_smooth


def simulate(times_data, tc1_smooth, conductivity, h, n_cells=N_CELLS, dt=DT):
    """Excess-temperature histories at TC1-TC6 and the data times.

    The lateral-convection sink ``-(4h/D) * theta`` is imposed as a
    volumetric source evaluated at the previous time level; the
    refined rerun in :func:`run_case` bounds the lag error.
    """
    mesh = CartesianMesh(bounds=((0.0, LENGTH),), cells=(n_cells,))
    cv = ControlVolume(mesh)
    centres = mesh.cell_centers[0]
    sink_coefficient = 4.0 * h / DIAMETER  # h * perimeter / area [W/(m3 K)]
    state = {"theta": np.zeros(n_cells)}

    def sink(_cv, _time):
        return -sink_coefficient * state["theta"]

    def hot_end(time):
        return float(np.interp(time, times_data, tc1_smooth))

    problem = ConductionProblem(
        cv,
        conductivity=conductivity,
        density=RHO,
        specific_heat=SPECIFIC_HEAT,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", hot_end),
            Insulated(0, "upper"),
        ],
        volumetric_heat_generation=sink,
    )

    times_out = [0.0]
    profiles = [np.zeros(n_cells)]
    theta = np.zeros(n_cells)
    time = 0.0
    n_steps = int(np.ceil(float(times_data[-1]) / dt))
    for step in range(n_steps):
        state["theta"] = theta.copy()
        result = problem.advance(
            [time, time + dt],
            theta,
            theta=0.5,
            rannacher_steps=RANNACHER_STEPS if step == 0 else 0,
        )
        theta = np.asarray(result.temperatures[-1], dtype=float).reshape(n_cells)
        time += dt
        times_out.append(time)
        profiles.append(theta.copy())

    profiles = np.array(profiles)
    at_thermocouples = np.array(
        [np.interp(X_TC, centres, row) for row in profiles]
    )
    return np.array(
        [
            np.interp(times_data, times_out, at_thermocouples[:, j])
            for j in range(len(X_TC))
        ]
    ).T


def error_metrics(simulated, reference):
    """Root-mean-square and maximum absolute error [degC]."""
    error = np.asarray(simulated, dtype=float) - np.asarray(reference, dtype=float)
    return float(np.sqrt(np.mean(error**2))), float(np.max(np.abs(error)))


def run_case(name):
    """Nominal, uncertainty-envelope and refined runs for one dataset run."""
    times, excess, tc1_smooth = load_run(name)
    measured = np.column_stack([excess[f"TC{i}"] for i in range(1, 7)])

    nominal = simulate(times, tc1_smooth, K_NOMINAL, H_CB)
    corners = [
        simulate(times, tc1_smooth, k, H_CB * factor)
        for k in K_BAND
        for factor in H_FACTORS
    ]
    envelope_lo = np.min(corners, axis=0)
    envelope_hi = np.max(corners, axis=0)
    inside = (measured >= envelope_lo) & (measured <= envelope_hi)

    fitted_k, fitted_h = FITTED_REFERENCE[name]
    fitted = simulate(times, tc1_smooth, fitted_k, fitted_h)
    refined = simulate(
        times, tc1_smooth, K_NOMINAL, H_CB,
        n_cells=N_CELLS_REFINED, dt=DT / 2.0,
    )

    return {
        "name": name,
        "times": times,
        "measured": measured,
        "nominal": nominal,
        "envelope": (envelope_lo, envelope_hi),
        "coverage": inside.mean(axis=0),
        "fitted": fitted,
        "refined_change": np.max(np.abs(refined - nominal), axis=0),
        "rmse": [error_metrics(nominal[:, j], measured[:, j]) for j in range(6)],
        "rmse_fitted": [error_metrics(fitted[:, j], measured[:, j]) for j in range(6)],
    }


def write_report(cases, timings, path):
    lines = [
        "Experimental validation: transient heating of a wind-tunnel rod",
        "=" * 68,
        "",
        "Source: Tomanek & Stutts, Mendeley Data DOI 10.17632/sbcf36976g.1",
        "      (CC-BY 4.0); related paper doi:10.1016/j.applthermaleng.2020.116362.",
        "      CSV files converted from the original spreadsheets.",
        "",
        "Inputs (nothing fitted to the compared TC2-TC6 histories)",
        "-" * 68,
        f"rod: aluminium, D = {DIAMETER * 1e3:.3f} mm, L = {LENGTH * 1e3:.0f} mm, "
        f"crossflow {WIND_SPEED:.1f} m/s",
        f"rho = {RHO:.2f} kg/m3, cp = {SPECIFIC_HEAT:.0f} J/(kg K) (published)",
        f"k nominal {K_NOMINAL:.0f} W/(m K) (6061-T6 handbook); "
        f"band [{K_BAND[0]:.0f}, {K_BAND[1]:.0f}] W/(m K)",
        f"h Churchill-Bernstein = {H_CB:.1f} W/(m2 K); "
        f"band x[{H_FACTORS[0]}, {H_FACTORS[1]}]",
        "hot end: measured TC1 history imposed; tip adiabatic; "
        "lateral sink lagged one step",
        "",
    ]
    for case in cases:
        lines += [
            f"Run {case['name']}",
            "-" * 68,
            "station   RMSE nominal   max nominal   RMSE fitted*   "
            "envelope coverage   refined change",
        ]
        for j in range(1, 6):
            rmse, mx = case["rmse"][j]
            rmse_fit, _ = case["rmse_fitted"][j]
            lines.append(
                f"TC{j + 1} ({X_TC[j] * 1e3:.0f} mm)   {rmse:8.2f}      "
                f"{mx:8.2f}      {rmse_fit:8.2f}       "
                f"{case['coverage'][j]:8.1%}          "
                f"{case['refined_change'][j]:8.3f}"
            )
        lines += [
            "* fitted column: authors' inverse-fit (k, h) from the dataset's",
            "  companion analysis, shown as a reference only.",
            "",
        ]
    lines += [
        "Timing",
        "-" * 68,
        f"total: {timings['total']:.2f} s",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def create_plot(cases, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex="row")
    for row, case in enumerate(cases):
        times = case["times"]
        stride = max(1, len(times) // 300)
        for col, station in enumerate((2, 5)):  # TC3 and TC6
            ax = axes[row, col]
            ax.plot(
                times[::stride], case["measured"][::stride, station],
                color="black", lw=0.7, label="measured",
            )
            ax.plot(
                times, case["nominal"][:, station],
                color="tab:blue", lw=1.2, label=f"nominal ($k$={K_NOMINAL:.0f})",
            )
            lo, hi = case["envelope"]
            ax.fill_between(
                times, lo[:, station], hi[:, station],
                color="tab:blue", alpha=0.18, label="a-priori band",
            )
            ax.plot(
                times, case["fitted"][:, station],
                color="tab:red", ls="--", lw=1.0,
                label="authors' inverse fit (ref.)",
            )
            ax.set_title(f"{case['name']} - TC{station + 1}")
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("excess temperature [K]")
            if row == 1:
                ax.set_xlabel("time [s]")
            ax.legend(fontsize=7)
    fig.suptitle("Wind-tunnel rod validation: measured vs predicted (no fitted parameters)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cases = [run_case(name) for name in ("50al1", "100al1")]
    timings = {"total": time.perf_counter() - t_start}

    write_report(cases, timings, RESULTS_DIR / "validation_report.txt")
    payload = {}
    for case in cases:
        tag = case["name"]
        payload[f"times_{tag}"] = case["times"]
        payload[f"measured_{tag}"] = case["measured"]
        payload[f"nominal_{tag}"] = case["nominal"]
        payload[f"envelope_lo_{tag}"] = case["envelope"][0]
        payload[f"envelope_hi_{tag}"] = case["envelope"][1]
        payload[f"fitted_{tag}"] = case["fitted"]
    np.savez(RESULTS_DIR / "validation_data.npz", **payload)
    create_plot(cases, RESULTS_DIR / "measured_vs_predicted.png")

    print("Experimental validation - transient heating of a wind-tunnel rod")
    print("  source: Tomanek & Stutts, Mendeley Data doi:10.17632/sbcf36976g.1")
    for case in cases:
        worst = max(case["rmse"][j][0] for j in range(1, 6))
        cover = min(case["coverage"][j] for j in range(1, 6))
        print(
            f"  {case['name']}: worst nominal RMSE (TC2-TC6) {worst:.2f} degC, "
            f"envelope coverage >= {cover:.1%}"
        )
    print(f"  total runtime: {timings['total']:.2f} s")
    print(f"Results written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
