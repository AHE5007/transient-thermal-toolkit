# Examples

Benchmarks, validation studies, an application case, and short
guided demonstrations.  The demonstrations (last-but-one section) are
teaching aids with illustrative data, not validation results.

The examples use the same interface as the library. If you prefer
[`uv`](https://docs.astral.sh/uv/), the commands below work unchanged; plain
`python` with an editable install works just as well.

## 2D transient square plate

`validation_plate_2d.py` solves transient conduction in a homogeneous square
plate that starts at a uniform temperature and is suddenly subjected to a
uniform prescribed temperature on all four boundaries. The numerical solution
uses the toolkit's backward-Euler finite-volume solver. A double Fourier-series
solution provides an analytical reference at cell centers.

Run from the repository root:

```bash
uv sync --extra visualization
uv run --extra visualization python examples/validation_plate_2d.py
```

The example creates the following under `results/validation_plate_2d/`:

- `temperature_evolution.png` — six temperature contour snapshots
- `numerical_analytical_error.png` — FVM/reference/error contour comparison
- `surface_and_center_history.png` — 3D temperature surface and center history
- `validation_data.npz` — simulation arrays and final analytical comparison
- `validation_report.txt` — model setup and error metrics

The model, material, mesh, time step, and Fourier-series mode limit are
configurable near the top of the script.

## Transient cooling of a solid sphere — the Heisler chart

`heisler_sphere_cooling.py` reproduces one of the classical verification
problems for transient conduction codes: a solid sphere at uniform
temperature suddenly exposed to a cooler environment. The
separation-of-variables series solution (Carslaw & Jaeger, §9.3; the
Heisler charts of Incropera & DeWitt, §5.6) provides the analytical
reference for Biot numbers 0.1, 0.5, 1, 5 and the prescribed-surface
limit Bi → ∞.

The numerical model uses the toolkit's spherical finite-volume mesh (a
solid sphere as `(n, 1, 1)` cells on the `(r, θ, φ)` grid) with
Crank–Nicolson time integration on a uniform time grid, started with
Rannacher smoothing (`rannacher_steps=4` backward-Euler substeps over the
first interval) so the sudden immersion does not ring. The example draws
the Heisler chart (centre-line temperature vs Fourier number), compares
radial profiles with the series solution, plots the error history, and
runs a joint space/time refinement study at Fo = 0.9.

Run from the repository root:

```bash
uv sync --extra visualization
uv run --extra visualization python examples/heisler_sphere_cooling.py
```

(or `MPLBACKEND=Agg python examples/heisler_sphere_cooling.py` with an
editable install). The whole script — five chart runs, the eight
convergence runs and the figure — takes about 20 s on a laptop.

The example creates the following under `results/heisler_sphere_cooling/`:

- `heisler_sphere.png` — four-panel verification figure
- `validation_report.txt` — setup, error metrics, observed order, timing
- `heisler_data.npz` — chart curves and convergence arrays

Verification summary (80 radial cells, ΔT = 100 K, errors quoted over the
Heisler range Fo ≥ 0.01): max |T − T_exact| over the radius is 1.6e-3 K
(Bi = 0.1), 6.9e-3 K (Bi = 0.5), 1.2e-2 K (Bi = 1), 3.0e-2 K (Bi = 5) and
7.7e-2 K (Bi → ∞). Joint refinement in space and time confirms the
expected second order (observed 1.89 for Bi = 1, 1.96 for Bi → ∞), and
every run stays oscillation-free (minimum temperature at or above the
ambient temperature).

Geometry, material, mesh resolution, Biot numbers, and output times are
configurable near the top of the script.


## Experimental validation — cooling mortar spheres

`mortar_sphere_validation.py` reproduces a published measurement
rather than an analytical reference: the core-temperature histories
recorded during cooling of two 69 mm lime-mortar spheres (TS_OF and
HS3) by Sammaritano et al. (*J. Phys.: Conf. Ser.* 3302, 012012
(2026); see VERIFICATION.md §6.4). The specimens were equilibrated at
60 °C in a turbulent-flow oven and cooled while a Class 1 type-K
thermocouple at the centre recorded the transient.

The spherical finite-volume solver is run with the published
geometry and properties unchanged (densities from specimen mass,
cp = 1000 J/(kg K) per EN ISO 10456, conductivities from the authors'
inverse fits). The cooling-air history is not tabulated in the paper,
so it is represented by a convection condition whose coefficient,
ambient temperature and start offset were identified by least squares
(method and values: VERIFICATION.md §6.4).

Run from the repository root:

```bash
PYTHONPATH=src MPLBACKEND=Agg python examples/mortar_sphere_validation.py
```

(or `uv run --extra visualization python examples/mortar_sphere_validation.py`
with an editable install.) The script takes a few seconds.

The example creates the following under `results/mortar_sphere_validation/`:

- `mortar_sphere_validation.png` — temperature histories and residuals for both specimens
- `validation_report.txt` — setup, identified boundary quantities, error metrics, timing
- `mortar_sphere_data.npz` — sampled simulation, experiment and authors' curves

Both specimens are reproduced well within the ±1.5 °C thermocouple
tolerance (RMSE 0.10 °C for TS_OF, 0.47 °C for HS3, over a 33 K
transient), and refinement changes the sampled core temperatures by
less than 0.01 °C, so the residuals are measurement/rounding error,
not discretisation error.


## Experimental validation — wind-tunnel rod heating

`validation_rod_wind_tunnel.py` predicts thermocouple histories along
a 3.175 mm aluminium rod in a 5 m/s crossflow (Tomanek & Stutts,
Mendeley Data doi:10.17632/sbcf36976g.1) with no fitted parameters:
published density/specific heat, a handbook-conductivity band, a
Churchill–Bernstein film coefficient, and the measured TC1 history
imposed at the hot end. See VERIFICATION.md §6.11.

```bash
PYTHONPATH=src MPLBACKEND=Agg python examples/validation_rod_wind_tunnel.py
```

## Linear-solver scalability (2D and 3D)

`benchmark_iterative_scalability_2d.py` and
`benchmark_iterative_scalability_3d.py` time the direct solver against
CG, CG+Jacobi, GMRES+ILU and CG+AMG (PyAMG, needs the `amg` extra) on
transient conduction problems, flushing one CSV row set per mesh so
completed meshes survive an interruption. The 2D script reaches
400×400 cells; the 3D script reaches 40³. In 2D the direct solver wins
at small sizes, while in 3D its fill-in makes it the slowest option
from 24³ up and the AMG iteration count stays flat (4–6 per step)
while plain CG grows (20–65).

```bash
uv run --extra visualization python examples/benchmark_iterative_scalability_2d.py
uv run --extra visualization --extra amg python examples/benchmark_iterative_scalability_3d.py
```

Results land in `results/benchmark_iterative_scalability_2d/` and
`results/benchmark_iterative_scalability_3d/` (CSV, report, final
fields); see VERIFICATION.md §6.6 for the 3D numbers.

## Grid convergence study — NAFEMS T4

`gci_study_nafems_t4.py` solves the NAFEMS T4 plate (published
reference: 18.25 °C surface temperature at (0.6 m, 0.2 m)) on four
grids with refinement ratio 2 and analyses the quantity of interest
with the toolkit's own `tat.gci` module: observed order p ≈ 2,
asymptotic ratio ≈ 1, GCI_fine = 0.0026 % on the finest triple, and a
Richardson-extrapolated value of 18.2538 °C. Tables are in
VERIFICATION.md §6.7.

```bash
uv run --extra visualization python examples/gci_study_nafems_t4.py
```

## Application case — electronics cold plate

`electronics_cold_plate.py` is a worked application (not a demo): a
120 × 80 × 10 mm Al 6061-T6 cold plate under two 30 W/cm² power
modules, with published material data, a four-grid GCI mesh study
(extrapolated peak interface temperature 60.42 °C, GCI_fine = 0.005 %
on the finest triple), global energy-balance closure at solver
precision, and k/h sensitivity runs. See VERIFICATION.md §6.8 for the
tables and the stated simplifications.

`cold_plate_parametric_study.py` extends the case into a design
study: correlation-based h(Q) for an assumed channel (with the laminar
regime shown to be inadequate at 540 W), streamwise coolant warming,
50% duty-cycle transients and uncertainty corners (VERIFICATION.md §6.13).

```bash
uv run --extra visualization --extra amg python examples/electronics_cold_plate.py
```

## Interface benchmark — discontinuous k with contact resistance

`interface_contact_benchmark.py` solves steady conduction across a
composite slab (known interface, cell-wise discontinuous
conductivity) with an area-specific contact resistance applied at
the interface face only, on uniform and interface-graded meshes.
The exact resistance-network profile (piecewise linear with a
temperature jump) is reproduced at solver precision (~1e-12 K).
See VERIFICATION.md §6.14.

```bash
PYTHONPATH=src python examples/interface_contact_benchmark.py
```

## Adaptive-stepping estimator analysis

`adaptive_estimator_study.py` examines what the BE-CN difference
indicator inside `advance_adaptive` actually measures, against
step-doubling and embedded Dormand-Prince RK45 estimates on a problem
with a known exact solution, and sweeps `rtol` to show global-error
tracking (error ∝ rtol). Verdict: the indicator estimates the
backward-Euler local error closely and is conservative for the
accepted Crank-Nicolson value at resolved steps — a heuristic
controller, documented as such in VERIFICATION.md §6.9.

```bash
uv run python examples/adaptive_estimator_study.py
```

## Demonstration scripts

Short guided tours of the API on textbook problems.  They use
illustrative (not measured) data and are teaching aids, not validation
results; see `VERIFICATION.md` for the benchmark and application cases
above.  Each runs in a few seconds:

```bash
python examples/rod_1D.py          # 1-D rod: transient solve + profile plot
python examples/plate_2D.py        # 2-D plate: contours of the cooled plate
python examples/solid_3D.py        # 3-D block: slice plots at mid-planes
python examples/visualization_1D.py  # the 1-D history/profile plotting helpers
python examples/diagnostics.py     # energy-balance post-processing of a run
```

## Iterative linear solvers

The linear-system layer uses SciPy's sparse iterative solvers; the toolkit
does not reimplement Krylov algorithms. The direct solver remains the default.
For a transient conduction solve, select an iterative method and pass its
SciPy options separately:

```python
result = solve_transient_conduction(
    cv,
    density=rho,
    specific_heat=cp,
    dt=dt,
    old_temperature=temperature,
    internal_conductances=internal,
    boundary_conductances=boundary,
    boundary_temperatures=boundary_temperature,
    linear_solver="cg",
    solver_options={"rtol": 1e-9, "atol": 0.0, "maxiter": 2000},
)
```

Available methods are `cg`, `gmres`, `bicgstab`, and `minres`. Choose a method
according to the matrix properties: CG requires a symmetric positive-definite
system; MINRES requires a symmetric system; GMRES and BiCGSTAB support general
nonsymmetric systems. The result reports convergence status, iteration count,
and final residual. For multi-step runs, these diagnostics are available as
`result.converged` and `result.iterations` arrays.

Jacobi and ILU preconditioners are available from `tat.solvers.iterative`:

```python
from tat.solvers.iterative import make_jacobi_preconditioner

M = make_jacobi_preconditioner(matrix)
result = solve_iterative(matrix, rhs, method="cg", M=M)
```

SciPy's preconditioner convention is used: `M` approximates the inverse of
the system matrix. ILU is generally appropriate for GMRES/BiCGSTAB; it is not
automatically suitable for CG or MINRES because those methods impose symmetry
requirements on the preconditioner.
