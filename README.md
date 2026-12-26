# Transient Thermal Analysis Toolkit

Transient heat-conduction solver in Python: structured meshes (Cartesian,
axisymmetric, cylindrical, spherical), a finite-volume discretisation, a
theta time scheme, sparse direct and Krylov linear solvers, and simple
visualisation.

## Documentation

- **`docs/USER_GUIDE.md`** — the complete user guide and API reference:
  every feature with a runnable example, driver options, nonlinear and
  adaptive solves, contact resistance, diagnostics, GCI, plotting,
  performance notes and a troubleshooting table of error messages. Start
  here if you want to *use* the toolkit.
- **`docs/USER_GUIDE.html`** — the same guide as one self-contained HTML
  page (inline CSS/JS, no network requests): sidebar contents, syntax
  highlighting, copy buttons, dark mode, print/PDF styles. Open it in any
  browser. Rebuild it with `python docs/build_html.py` (needs pandoc ≥ 3);
  add `--pdf` to also render `docs/USER_GUIDE.pdf` (needs WeasyPrint).
- `docs/theory.md` — the finite-volume discretisation and the numerical
  method.
- `docs/COMPARISON.md` — capability comparison with FiPy, OpenFOAM,
  FEniCSx, MOOSE and COMSOL for transient conduction problems.
- `VERIFICATION.md` — convergence tables and the NAFEMS benchmarks.
- `examples/README.md` — what each example script produces.

## Installation

```bash
python -m pip install -e ".[visualization]"
```

For development:

```bash
python -m pip install -e ".[visualization]"
python -m pip install pytest ruff
python -m pytest
ruff check src tests examples
```

## Quick start

```python
import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

mesh = CartesianMesh(bounds=((0.0, 0.1),), cells=(40,))
cv = ControlVolume(mesh)

problem = ConductionProblem(
    cv,
    conductivity=15.0,
    density=7800.0,
    specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
)

result = problem.solve(
    dt=1.0,
    n_steps=200,
    initial_temperature=np.full(cv.shape, 300.0),
    theta=0.5,
)

print(result.final_temperature.min(), result.final_temperature.max())
```

For time-dependent boundary data pass callables and use `advance`:

```python
problem = ConductionProblem(
    cv,
    conductivity=15.0,
    density=7800.0,
    specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", lambda t: 300.0 + 10.0 * t),
        PrescribedTemperature(0, "upper", 400.0),
    ],
)
result = problem.advance(
    np.linspace(0.0, 10.0, 101),
    initial_temperature=300.0,
)
```

A temperature-dependent conductivity and a radiation boundary are solved
with the same interface:

```python
from tat.boundary_conditions import Radiation
from tat.properties import CallableProperty

problem = ConductionProblem(
    cv,
    conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0)),
    density=7800.0,
    specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 500.0),
        Radiation(0, "upper", 0.8, 300.0),
    ],
)
steady = problem.solve_steady()                    # nonlinear solve (Newton by default)
result = problem.solve(dt=1.0, n_steps=200, initial_temperature=300.0)
adaptive = problem.advance_adaptive(20.0, 300.0, rtol=1e-3)
```

The lower-level API in `tat.fvm.assembly` and `tat.fvm.solver` takes the
conductance and boundary dictionaries directly, which is useful when the
coefficients change from step to step.

## What is implemented

- Structured orthogonal meshes in 1D, 2D and 3D: Cartesian, axisymmetric
  (r, z), cylindrical (r, theta, z) and spherical (r, theta, phi), with
  coordinate-integrated radial conductances and periodic axes.  Any axis can
  be graded through ``face_positions=`` (explicit face coordinates).
- Finite-volume assembly of steady and transient conduction with internal
  conduction, prescribed temperature, prescribed heat flux, periodic
  connections and volumetric generation.  An area-specific contact
  resistance ``R_contact`` [m^2 K/W] can be placed on any internal face
  (``ConductionProblem.contact_resistance``).
- Theta scheme: backward Euler (default), Crank-Nicolson and forward Euler.
  The multi-step driver factorises the matrix once and reuses the factors.
- Sparse direct solver (SuperLU) with an optional condition-number estimate,
  and SciPy CG, MINRES, GMRES and BiCGSTAB wrappers with Jacobi, ILU and
  (optional PyAMG, `tat[amg]`) AMG preconditioners.
- Boundary condition objects (Dirichlet, convection, flux, insulated and a
  linearised radiation surface ``eps sigma (T_inf^4 - T_s^4)``); boundary
  values may be scalars, face arrays, or callables ``f(t)``.  Material
  property helpers (constant, tabulated, callable).
- `ConductionProblem.advance(times, ...)` for time-dependent boundary data
  and variable step sizes, reusing the LU factor while the operator is
  unchanged; `ConductionProblem.solve_steady()` for the steady problem;
  `ConductionProblem.advance_adaptive(t_end, ...)` for automatic time-step
  control from a backward-Euler / Crank-Nicolson heuristic indicator
  (conservative for Crank-Nicolson at resolved steps, not a strict bound;
  analysed in VERIFICATION.md §6.9).  All four
  drivers run a nonlinear iteration (Picard-primed Newton by default) for
  temperature-dependent `k(T)`/`cp(T)` and a `Radiation` boundary.
- Temperature-dependent conductivity ``k(T)`` and specific heat ``cp(T)``
  (the latter through the enthalpy storage form ``rho (H_new - H_old)/dt``)
  and the radiation boundary are solved by a nonlinear iteration:
  Picard-primed Newton with the analytic Jacobian by default, Picard
  fixed-point with ``nonlinear_solver="picard"``;
  ``picard_tolerance`` and ``picard_max_iterations`` control the outer loop.
- Long runs can keep only selected snapshots: ``store_steps=`` (an integer or
  a list of step indices) avoids storing the full history array, and
  ``callback(step, time, temperature)`` observes every step.  The true
  residual diagnostic is opt-in (``check_residuals=True``) because an LU
  solve is exact by construction.
- Grid-convergence analysis: ``tat.gci`` provides Richardson extrapolation
  and the three-grid Grid Convergence Index (`observed_order`,
  `grid_convergence_index`), exercised end-to-end on NAFEMS T4 in
  `examples/gci_study_nafems_t4.py` (VERIFICATION.md §6.7: p ≈ 2,
  asymptotic ratio ≈ 1, extrapolated 18.2538 °C vs published 18.25 °C).
- Direct-solver fill-in in 3-D: the SuperLU ordering defaults to
  `MMD_AT_PLUS_A` for a 3-D mesh (roughly half the fill-in of the default
  COLAMD) and can be set explicitly with ``permc_spec=``.
- Duck-typed boundary conditions: a user class exposing ``axis``, ``side``
  and the relevant methods needs no change to the library.
- Visualisation of 1D histories and profiles, 2D cell histories, 2D contours
  and 3D slices.

## Numerical notes

The system matrix is symmetric positive definite when every connected
component has a Dirichlet or Robin boundary. CG then applies; MINRES needs
only symmetry. GMRES and BiCGSTAB accept general nonsymmetric systems.
Iterative results expose `converged`, `iterations` and the true residual
norm through `solve_transient_conduction`.

## Verification

`VERIFICATION.md` holds the convergence tables from
`tests/verification/verification_report.py`: second-order spatial
accuracy, first-order temporal accuracy for backward Euler and second order
for Crank-Nicolson — including with time-dependent boundary data. It also
reports two published **NAFEMS** benchmarks (T3 transient 1D, T4 steady 2D
with convection) — see
`tests/verification/test_external_benchmarks.py`: the toolkit reproduces the
NAFEMS reference values (36.6 degC and 18.25 degC) within 0.12 % and 0.05 %
at moderate meshes. A manufactured-solutions suite
(`tests/verification/test_manufactured_solutions.py`) additionally verifies
second-order spatial and temporal accuracy with spatially varying sources,
temperature-dependent conductivity, convection and radiation on uniform,
graded and curved meshes, and on a 3-D Cartesian cube (VERIFICATION.md
§6.10). An experimental validation case
(`examples/mortar_sphere_validation.py`, VERIFICATION.md §6.4) reproduces
the published cooling curves of two mortar spheres to within
0.10/0.47 degC RMSE. A second validation
(`examples/validation_rod_wind_tunnel.py`, VERIFICATION.md §6.11)
predicts thermocouple histories along a wind-tunnel-heated aluminium
rod with no fitted parameters (published density/specific heat,
handbook-conductivity band, Churchill-Bernstein film coefficient,
measured hot-end history imposed): worst nominal RMSE 2.9 degC on
an 82 K transient, with at least 96% of points inside the a-priori
uncertainty envelope. An application case study
(`examples/electronics_cold_plate.py`, VERIFICATION.md §6.8) applies the
toolkit to a liquid-cooled power-electronics cold plate with literature
data, a three-grid GCI mesh study, global energy-balance closure at
solver precision, and k/h (±%) sensitivity. A parametric companion study
(`examples/cold_plate_parametric_study.py`, VERIFICATION.md §6.13)
replaces the flat film coefficient with a channel-correlation h(Q)
(exposing a laminar-to-turbulent design cliff), adds streamwise
coolant warming, duty-cycle transients and focused uncertainty corners. `docs/theory.md` describes the discretisation, and
`VERIFICATION.md` §8 lists the 0.3.1 corrections to the discretisation.

## Publication plans

Venue assessment (IJHMT path vs. the software journals), mapped
against the current verification assets: see
[`docs/PUBLICATION.md`](docs/PUBLICATION.md).

## How to cite

If you use the toolkit in your research, please cite the archived
software release. Metadata live in the repository-root `CITATION.cff`
(rendered by GitHub as a "Cite this repository" button once merged to
the default branch); the intended form is:

> Ekrami, A. H. (2026). *Transient Thermal Analysis Toolkit (tat)*
> (Version 0.3.4) [Software]. Zenodo. doi:10.5281/zenodo.XXXXXXX

```bibtex
@software{ekrami2026tat,
  author    = {Ekrami, Amir H.},
  title     = {{Transient Thermal Analysis Toolkit (tat)}},
  version   = {0.3.4},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},  % replace once minted
  url       = {https://github.com/AHE5007/transient-thermal-toolkit}
}
```

### Archiving releases on Zenodo (maintainers)

1. Create a free account at [zenodo.org](https://zenodo.org) and sign
   in with GitHub.
2. In Zenodo, open the **GitHub** page (user menu) and switch on the
   webhook for `AHE5007/transient-thermal-toolkit`. Release metadata
   are taken from `.zenodo.json` in the repository root.
3. Publish a GitHub release (tag, e.g. `v0.3.4`): Zenodo archives the
   source automatically and mints a version DOI for that release plus
   an all-versions concept DOI.
4. Paste the concept DOI into the `identifiers` field of
   `CITATION.cff` (template included as a comment) and into the
   citation block above, then commit.

## Performance notes

Every solve is single-threaded: SuperLU is not threaded and sparse
matrix-vector products are `scipy.sparse` C loops. Independent cases
therefore parallelise trivially with `concurrent.futures.ProcessPoolExecutor`
over separate `ConductionProblem` objects (threads do not help; processes
do). 3-D cost is a direct-solver fill-in limit, not a Python limit: a 40^3
mesh needs about 1.2 GB and 75 s to factorise with SuperLU. The default
ordering for a 3-D mesh is `MMD_AT_PLUS_A`, which roughly halves that fill
relative to COLAMD. For large 3-D systems an AMG-preconditioned Krylov path
is available via the optional PyAMG extra (`pip install tat[amg]`, then
`linear_solver="cg"`, `solver_options={"preconditioner": "amg"}`): its
iteration count is essentially mesh-independent (see
`examples/benchmark_iterative_scalability_3d.py` and VERIFICATION.md §6.6).

## Scope

This package performs numerical heat-conduction calculations. It is not a
validated safety-critical engineering design tool. Validate material data,
boundary conditions, mesh convergence and results independently for each
application.

Headline limitations (full list: USER_GUIDE §20, `docs/theory.md` §8):

- structured tensor-product meshes only (Cartesian, axisymmetric,
  cylindrical, spherical) — no unstructured meshes;
- conduction only: no phase change, moving boundaries, advection,
  anisotropic conductivity tensors, multi-domain coupling or
  view-factor/enclosure radiation;
- constant density (temperature-dependent `k(T)` and `cp(T)` supported;
  the transient drivers reject a temperature-dependent density);
- the analytic Newton Jacobian covers the built-in boundary conditions —
  custom `conductances` conditions fall back to Picard iteration;
- SI units throughout, radiation in absolute temperature (kelvin).

## Running with uv

[uv](https://docs.astral.sh/uv/) manages the environment from `uv.lock`.

```bash
uv sync --extra visualization      # create .venv with runtime deps + matplotlib
uv sync --extra visualization --dev  # also pytest and ruff (the dev group)
uv run pytest -q                    # 671 tests passed, 1 skipped
uv run ruff check src tests examples
uv run python examples/rod_1D.py
```

`uv run` installs the project in editable mode into `.venv`, so `import tat`
works without a separate install step. To drop into the environment:

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -c "import tat; print(tat.__version__)"
```
