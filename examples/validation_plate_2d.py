"""Validation case: transient heating of a square plate (FVM vs Fourier series).

Model
-----
A homogeneous square plate initially at T_initial is suddenly held at the
uniform boundary temperature T_boundary. There is no internal generation.
The reference solution is the double Fourier series for a square with
Dirichlet boundaries and a uniform initial interior temperature.

Run from the project root with:
    uv run --extra visualization python examples/validation_plate_2d.py

Artifacts are written to ``results/validation_plate_2d/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tat.benchmarks import environment_report
from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

# ---------------------------------------------------------------------------
# Physical problem and numerical parameters (SI units)
# ---------------------------------------------------------------------------
L = 0.10  # square side length [m]
NX = NY = 40
K = 15.0  # thermal conductivity [W/(m K)]
RHO = 7800.0  # density [kg/m^3]
CP = 500.0  # specific heat [J/(kg K)]
ALPHA = K / (RHO * CP)  # thermal diffusivity [m^2/s]
T_INITIAL = 300.0  # [K]
T_BOUNDARY = 400.0  # [K]
DT = 5.0  # [s]
T_FINAL = 900.0  # [s]
N_STEPS = int(round(T_FINAL / DT))
SERIES_MAX_MODE = 81  # highest retained odd index; 41 odd modes per direction

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "validation_plate_2d"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Analytical reference solution
# ---------------------------------------------------------------------------
def analytical_temperature(x: np.ndarray, y: np.ndarray, time: float) -> np.ndarray:
    """Evaluate the double Fourier-series reference at (x, y) and time.

    Coordinates x and y are broadcast-compatible arrays. For t > 0,

      (T - Tb)/(Ti - Tb) = sum_{m,n odd} 16/(m n pi^2) sin(m pi x/L)
          sin(n pi y/L) exp[-alpha pi^2 (m^2+n^2)t/L^2].

    The exact initial condition is returned at t=0 to avoid finite-series
    truncation artifacts in the initial snapshot.
    """
    if time <= 0.0:
        return np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), T_INITIAL)

    odd = np.arange(1, SERIES_MAX_MODE + 1, 2, dtype=float)
    m, n = np.meshgrid(odd, odd, indexing="ij")
    coefficients = 16.0 / (np.pi**2 * m * n)
    decay = np.exp(-ALPHA * np.pi**2 * (m**2 + n**2) * time / L**2)

    sx = np.sin(m[..., None, None] * np.pi * np.asarray(x)[None, None, ...] / L)
    sy = np.sin(n[..., None, None] * np.pi * np.asarray(y)[None, None, ...] / L)
    series = np.sum(coefficients[..., None, None] * decay[..., None, None] * sx * sy, axis=(0, 1))
    return np.squeeze(T_BOUNDARY + (T_INITIAL - T_BOUNDARY) * series)


def cell_center_grid(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    x, y = mesh.cell_centers
    return np.meshgrid(x, y, indexing="ij")


# ---------------------------------------------------------------------------
# Solve with the toolkit's backward-Euler FVM implementation
# ---------------------------------------------------------------------------
mesh = CartesianMesh(bounds=((0.0, L), (0.0, L)), cells=(NX, NY))
cv = ControlVolume(mesh)
initial = np.full(cv.shape, T_INITIAL, dtype=float)

problem = ConductionProblem(
    cv,
    conductivity=K,
    density=RHO,
    specific_heat=CP,
    boundary_conditions=[
        PrescribedTemperature(axis, side, T_BOUNDARY)
        for axis in (0, 1)
        for side in ("lower", "upper")
    ],
)

result = problem.solve(dt=DT, n_steps=N_STEPS, initial_temperature=initial)

X, Y = cell_center_grid(mesh)
T_num = result.final_temperature
T_ref = analytical_temperature(X, Y, T_FINAL)
error = T_num - T_ref
mae = float(np.mean(np.abs(error)))
rmse = float(np.sqrt(np.mean(error**2)))
max_error = float(np.max(np.abs(error)))

# ---------------------------------------------------------------------------
# Figure 1: transient field montage (color scale shared across all panels)
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.titlesize": 16,
        "savefig.dpi": 220,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

snapshot_times = [0.0, 50.0, 150.0, 300.0, 600.0, T_FINAL]
snapshot_steps = [int(round(t / DT)) for t in snapshot_times]
all_snapshot_fields = [result.temperatures[s] for s in snapshot_steps]
levels = np.linspace(T_INITIAL, T_BOUNDARY, 32)
fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.5), constrained_layout=True)
contour = None
for ax, time, field in zip(axes.flat, snapshot_times, all_snapshot_fields):
    contour = ax.contourf(X, Y, field, levels=levels, cmap="inferno", extend="both")
    ax.contour(X, Y, field, levels=8, colors="white", linewidths=0.35, alpha=0.48)
    ax.set_title(f"t = {time:.0f} s")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
fig.colorbar(contour, ax=axes, label="Temperature [K]", shrink=0.88)
fig.suptitle("Transient heating of a square plate | Backward Euler FVM")
fig.savefig(OUTPUT_DIR / "temperature_evolution.png", bbox_inches="tight")

# ---------------------------------------------------------------------------
# Figure 2: numerical/reference/error comparison and 3D surface visualization
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(15.0, 5.3), constrained_layout=True)
ax_num = fig.add_subplot(1, 3, 1)
ax_ref = fig.add_subplot(1, 3, 2)
ax_err = fig.add_subplot(1, 3, 3)

c_num = ax_num.contourf(X, Y, T_num, levels=levels, cmap="inferno")
ax_num.contour(X, Y, T_num, levels=8, colors="white", linewidths=0.35, alpha=0.45)
ax_num.set_title("FVM numerical solution")
fig.colorbar(c_num, ax=ax_num, label="Temperature [K]")

c_ref = ax_ref.contourf(X, Y, T_ref, levels=levels, cmap="inferno")
ax_ref.contour(X, Y, T_ref, levels=8, colors="white", linewidths=0.35, alpha=0.45)
ax_ref.set_title("Analytical Fourier-series reference")
fig.colorbar(c_ref, ax=ax_ref, label="Temperature [K]")

error_levels = np.linspace(0.0, max(max_error, 1e-12), 24)
c_err = ax_err.contourf(X, Y, np.abs(error), levels=error_levels, cmap="viridis")
ax_err.set_title(f"Absolute error | max = {max_error:.3e} K")
fig.colorbar(c_err, ax=ax_err, label="|T_FVM − T_ref| [K]")

for ax in (ax_num, ax_ref, ax_err):
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
fig.suptitle(f"Benchmark validation at t = {T_FINAL:.0f} s | RMSE = {rmse:.3e} K")
fig.savefig(OUTPUT_DIR / "numerical_analytical_error.png", bbox_inches="tight")

# ---------------------------------------------------------------------------
# Figure 3: 3D surface + centerline temporal histories
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(13.0, 5.4), constrained_layout=True)
ax_surface = fig.add_subplot(1, 2, 1, projection="3d")
surface = ax_surface.plot_surface(
    X, Y, T_num, cmap="inferno", rstride=1, cstride=1,
    linewidth=0, antialiased=True, shade=True
)
ax_surface.set_title("Final temperature field")
ax_surface.set_xlabel("x [m]")
ax_surface.set_ylabel("y [m]")
ax_surface.set_zlabel("Temperature [K]")
ax_surface.view_init(elev=28, azim=-135)
fig.colorbar(surface, ax=ax_surface, shrink=0.70, pad=0.08, label="Temperature [K]")

ax_history = fig.add_subplot(1, 2, 2)
center_i, center_j = NX // 2, NY // 2
center_num = result.temperatures[:, center_i, center_j]
center_ref = np.array(
    [analytical_temperature(np.array(X[center_i, center_j]), np.array(Y[center_i, center_j]), t)
     for t in result.times],
    dtype=float,
).reshape(-1)
ax_history.plot(result.times, center_num, lw=2.4, label="FVM")
ax_history.plot(result.times, center_ref, "--", lw=2.0, label="Analytical")
ax_history.set_title("Center-point temperature history")
ax_history.set_xlabel("Time [s]")
ax_history.set_ylabel("Temperature [K]")
ax_history.grid(True, alpha=0.25)
ax_history.legend(frameon=False)
fig.savefig(OUTPUT_DIR / "surface_and_center_history.png", bbox_inches="tight")

# ---------------------------------------------------------------------------
# Save numerical data and concise validation report
# ---------------------------------------------------------------------------
np.savez_compressed(
    OUTPUT_DIR / "validation_data.npz",
    times=result.times,
    temperatures=result.temperatures,
    x=X,
    y=Y,
    final_numerical=T_num,
    final_analytical=T_ref,
    final_error=error,
)
report = (
    "2D transient square-plate validation\n"
    "==================================\n"
    f"Geometry: {L:g} m x {L:g} m\n"
    f"Mesh: {NX} x {NY} cells\n"
    f"Material: k={K:g} W/(m K), rho={RHO:g} kg/m^3, cp={CP:g} J/(kg K)\n"
    f"Thermal diffusivity: {ALPHA:.8e} m^2/s\n"
    f"Initial temperature: {T_INITIAL:g} K\n"
    f"Boundary temperature: {T_BOUNDARY:g} K (Dirichlet on all four sides)\n"
    f"Time step: {DT:g} s; final time: {T_FINAL:g} s; steps: {N_STEPS}\n"
    f"Reference: double Fourier series (41 odd modes per direction; max mode 81)\n\n"
    f"Final-time MAE: {mae:.8e} K\n"
    f"Final-time RMSE: {rmse:.8e} K\n"
    f"Final-time max absolute error: {max_error:.8e} K\n"
    f"Final-time min/max numerical temperature: {T_num.min():.8f} / {T_num.max():.8f} K\n"
    "\nEnvironment\n-----------\n"
    f"{environment_report()}\n"
)
(OUTPUT_DIR / "validation_report.txt").write_text(report, encoding="utf-8", newline="\n")
print(report)
print(f"Figures and data saved in: {OUTPUT_DIR.resolve()}")
plt.show()
