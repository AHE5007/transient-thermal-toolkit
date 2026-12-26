# Transient Thermal Analysis Toolkit (`tat`) — User Guide and API Reference

Version 0.3.4 · Python ≥ 3.10 · MIT licence

---

## 0. What this document is for

This is the complete user guide to the `tat` package. It is written for
someone who has just opened the repository and wants to go from
"installed" to "my first real transient solve" in a few minutes, and then
to every advanced feature without reading the source.

Every code block below is executed as part of the documentation test
(`tests/test_docs_examples.py`, see §22) so the examples are known to
work against this version of the library.

Reading order:

| You want to… | Read |
|---|---|
| install and run the smoke test | §1, §2 |
| solve your first problem | §3, §4 |
| build a mesh (1D/2D/3D, cylinders, spheres, grading) | §5 |
| set material properties, including `k(T)` | §6 |
| apply boundary conditions individually | §7 |
| pick the right time driver and its options | §8 |
| understand nonlinear `k(T)` / radiation iteration | §9 |
| model a joint / interface thermal resistance | §10 |
| choose and tune a linear solver | §11 |
| audit energy balance and heat rates | §12 |
| run a grid-convergence study | §13 |
| plot results | §14 |
| understand speed, memory and parallelism | §15 |
| check accuracy claims and benchmarks | §16 |
| look up a function signature | §17 |
| copy a complete worked recipe | §18 |
| decode an error message | §19 |
| know what the package is *not* | §20 |

### 0.1 What changed in 0.3.1

A source-code review corrected four discretisation defects that changed
computed results; existing runs near the affected cases will move by the
amounts documented in `VERIFICATION.md §8`. In short:

- the radial face areas of `AxisymmetricMesh` were missing the axial cell
  width (`r_f` instead of `r_f dz` per radian), so axisymmetric problems
  with genuine r–z coupling were wrong and did not converge; the radial
  direction now also uses the coordinate-integrated (logarithmic)
  resistance, so the steady radial profile is exact;
- the two-point conductance split the cell-centre distance halfway instead
  of at the face position, which was wrong on graded meshes whenever the
  conductivity differs between neighbouring cells (including every `k(T)`
  problem on a graded mesh); it now uses the actual face-to-centre
  distances and is exact there;
- the theta scheme in `advance()` was only first order for time-dependent
  boundary data with `theta=0.5`; it now weights the operator and source
  between both ends of each interval and is second order in the linear and
  the Picard path (constant-data results are unchanged);
- the radiation linearisation used the adjacent cell-centre temperature
  instead of the true face temperature; `h_rad` is now evaluated at the
  face temperature obtained from the local conduction–radiation balance,
  so the converged solution satisfies the exact discrete boundary balance.

`advance()` additionally gained the explicit-stability guard for
`theta < 0.5`, exact operator comparison before reusing an LU factor, and a
factor cache that survives the floating-point noise in `np.linspace` step
sizes; it accepts `picard_tolerance` and `picard_max_iterations` like the
other drivers. `solve()` now rejects a callable `volumetric_heat_generation`
with a clear error (use `advance()` for time-dependent sources) and honours
`t0` on the nonlinear path.

### 0.2 What changed in 0.3.2

The remaining efficiency findings of the same review were implemented and
the drivers were made consistent; computed solutions are unchanged (the
small exceptions are listed below). Measured numbers are in
`VERIFICATION.md §9`. In short:

- the **iterative multi-step driver** now assembles the conduction
  operator once per run instead of re-assembling (and re-validating) the
  whole system at every step — a `linear_solver="cg"` run of 50 small
  steps dropped from 50 assemblies to 1 and ran about 4× faster, with
  bit-identical results; a preconditioner passed in `solver_options` is
  built once and reused by every Krylov solve;
- the **Picard path of `solve()`** assembles and solves each sweep inline
  instead of re-entering `solve_transient_conduction_steps(n_steps=1)`
  with full validation and result allocation on every sweep (bit-identical
  results; the explicit-stability guard and all error messages are
  preserved);
- **`advance_adaptive`** no longer factorises the backward-Euler system
  inside every Picard iteration — only the Crank-Nicolson system takes
  part in the iteration and backward Euler is solved once per trial from
  the converged state (37 % fewer factorisations and 1.5× faster on the
  measured nonlinear run; results move within the Picard tolerance).
  With time-independent boundary data and source the conduction operator
  is assembled once per run instead of twice per trial, bit-for-bit the
  same result (2.8× faster on the measured run);
- **`solve_iterative`** no longer computes a true residual norm inside
  every CG/BiCGSTAB/MINRES iteration — that extra sparse matrix-vector
  product per iteration roughly doubled the cost of every iterative
  solve. The per-iteration `residual_history` of those methods is now
  opt-in via `track_residual_history=True` (GMRES is unaffected, its
  history was always free). Solutions, iteration counts and the final
  residual are unchanged; the measured 400×400 CG solve dropped from
  2317 to 1159 matrix-vector products;
- **`advance()` follows the residual policy of `solve()`**: with the
  direct solver, `residual_norms` and `relative_residuals` are NaN by
  default (an LU solve is exact; the diagnostic costs a matrix-vector
  product per step) and are computed when `check_residuals=True` is
  passed. The iterative solvers always report the true residual, as
  before. **If you read `result.residual_norms` after `advance()` with
  the direct solver, pass `check_residuals=True`** — this is the one
  default-behaviour change of 0.3.2;
- the explicit-stability guard reads the operator diagonal directly from
  the conductance arrays instead of assembling the sparse system for it,
  and `ControlVolume.cell_ids` caches the cell index array that every
  assembly call used to rebuild.

---

### 0.3 What changed in the face-group fix

The face-group layout convention in the finite-volume core was made
unambiguous; computed conductance **values are unchanged** (every formula
is identical to before), but any code that read or wrote a boundary face
group now sees the layout the mesh already stores its geometry in.

- Every boundary, periodic and internal face group has the layout of the
  mesh with the group's own axis kept as a **length-1** slice (internal
  groups: `n − 1` on their axis).  `ControlVolume.boundary_face_slices`
  and `periodic_face_slices` return slices of that form instead of
  dropping the axis, and `face_areas`, `face_distances`, conductance and
  heat-rate arrays all agree.  Code that assumed the old slices dropped
  the axis must index with `slice(None, 1)`/`slice(-1, None)` on the face
  axis and add the length-1 dimension when shaping arrays.
- Boundary-condition fields (`temperature`, `h`, `inward_heat_flux`,
  `emissivity`, `ambient_temperature`) may be a **0-d scalar**, which is
  broadcast to the group shape, or an array of exactly the group shape —
  there is no other accepted shape and anything else raises `ValueError`.
  Previously a value could silently match a wrong layout and attach to
  the wrong cell.
- **Boundary conditions on a face of zero area are now rejected loudly.**
  A prescribed temperature, flux, convection or radiation condition on a
  face of zero area (the axis of a solid body, a pole cap) was previously
  accepted and silently had no effect, because no heat can flow through a
  zero-area face.  It now raises `ValueError` with the axis and side named;
  `Insulated` on such a face remains valid and is the way to state it.
- `cell_heat_balance` accumulates boundary and periodic rates with
  explicit broadcasting, so a rate value can no longer be dropped on a
  mesh with a single-cell transverse axis.
- `boundary_face_heat_rate` on a 1-D mesh returns a length-1 array, and
  the conductances a boundary condition returns can be fed straight back
  into `tat.fvm.assembly`.

Existing solutions that used the documented scalars, or the previously
documented exact-shape per-face arrays, are unaffected in value; the
layout change affects the exact shape arguments and the slicing helpers.

---

### 0.4 What changed in 0.3.4

Journal-targeted additions on top of 0.3.3 (see
`docs/JOURNAL_REVIEW.md` for the venue analysis behind them):

- **Second experimental validation** (§6.11): thermocouple histories
  along an aluminium rod in a wind tunnel (Tomanek & Stutts,
  Mendeley Data doi:10.17632/sbcf36976g.1) predicted with no fitted
  parameters — published rho/cp, a handbook-conductivity band and a
  Churchill-Bernstein film coefficient, with the measured hot-end
  history imposed and five downstream sensors predicted (worst
  nominal RMSE 2.9 degC, >=96% envelope coverage).
- **Measured head-to-head benchmark vs FiPy** (§6.12): three
  exact-reference problems (transient Fourier, steady k(T),
  steady radiation boundary) showing identical errors to FiPy's
  backward-Euler discretisation and second-order convergence of
  the toolkit's Crank-Nicolson path.  The benchmark uses direct LU
  solves on the FiPy side, after finding FiPy's default iterative
  tolerance stagnates steady errors well above discretisation
  level (documented in the benchmark).
- **Parametric cold-plate study** (§6.13): the §6.8 application
  extended to a correlation-based h(Q) under an assumed channel
  geometry, exposing a laminar-to-turbulent design cliff at
  540 W, plus uncertainty corners and duty-cycle transients.
- Test suite grows to 669 tests (1 skipped).

---

### 0.5 What changed in 0.3.3

The journal-readiness programme: nonlinear-solver capability,
verification depth, and documentation honesty.  No public API was
removed; nonlinear solves change default path (below).

- **Picard-primed Newton** with the analytic flux Jacobian is now the
  default nonlinear solver (`nonlinear_solver="auto"`): a few Picard
  sweeps prime the iterate, Newton finishes quadratically.
  `nonlinear_solver="picard"` restores the previous fixed-point path;
  an explicit `"newton"` raises where the Jacobian is unavailable
  (duck-typed `conductances` conditions, CG/MINRES).  `cp(T)` is
  supported through the enthalpy storage form; only `density` must
  stay temperature-independent.  The radiation boundary now solves
  its surface balance at the face temperature, so the converged
  fixed point satisfies the exact Stefan-Boltzmann balance.
- **`advance()` gained Rannacher startup smoothing**
  (`rannacher_steps=`): backward-Euler substeps over the first
  interval damp Crank-Nicolson ringing from incompatible initial
  data.
- **PyAMG preconditioning** (`tat[amg]` extra,
  `linear_solver="cg"` with `solver_options={"preconditioner":
  "amg"}`) with mesh-independent iteration counts in 3-D, plus a
  bundled scalability benchmark; constructed NAFEMS-type 3-D
  steady/transient cases join T3/T4.
- **Verification breadth**: a manufactured-solutions suite across
  2-D/3-D Cartesian, graded, axisymmetric, cylindrical and
  spherical geometries (VERIFICATION.md §6.10), an experimental
  validations against published mortar-sphere cooling data (§6.4)
  and a no-fitted-parameter wind-tunnel rod dataset (§6.11),
  and an analysis of the adaptive BE-CN indicator showing it is a
  heuristic controller - conservative for Crank-Nicolson at
  resolved steps, not an error bound (§6.9).
- **Studies**: a three-grid GCI study on NAFEMS T4 (§6.7) and an
  electronics cold-plate application case with energy-balance
  closure and sensitivities (§6.8), extended by a correlation-based
flow-sweep and duty-cycle parametric study (§6.13).
- **Performance**: matrix assembly reuses cached CSR sparsity
  patterns per control volume (roughly 5x faster assembly;
  bit-identical matrices), and the internal `models.py` drivers were
  split into `drivers`/`nonlinear`/`adaptive` behind the same
  facade.
- **Documentation**: §20 rewritten as an audited limitations list;
  new `docs/COMPARISON.md` (vs FiPy/OpenFOAM/FEniCSx/MOOSE/COMSOL)
  and `docs/PUBLICATION.md` (venue paths).

---

## 1. Installation

### 1.1 Runtime dependencies

*numpy* ≥ 1.26 and *scipy* ≥ 1.15.2 are the only hard requirements.
*matplotlib* ≥ 3.10.9 is optional and only needed for the plotting helpers
and the scripts in `examples/`.

### 1.2 pip (recommended)

```bash
# from the repository root, i.e. the folder containing pyproject.toml
python -m pip install -e ".[visualization]"
```

An editable install is the normal case: the package is pure Python, and the
examples import `tat` directly. For development additionally install the test
tooling:

```bash
python -m pip install pytest ruff
```

### 1.3 uv

`uv.lock` pins the whole environment.

```bash
uv sync --extra visualization          # runtime deps + matplotlib
uv sync --extra visualization --dev    # also pytest and ruff
uv run pytest -q                       # 675 tests
uv run ruff check src tests examples
uv run python examples/rod_1D.py
```

`uv run` installs the project into `.venv` in editable mode, so `import tat`
works with no separate install step. To use the environment interactively:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -c "import tat; print(tat.__version__)"
```

### 1.4 Running without installing

Every module reads `pythonpath = ["src", "."]` from `pyproject.toml` for
pytest, so the test suite runs from a checkout with no install at all:

```bash
PYTHONPATH=src python examples/rod_1D.py
```

Scripts need `PYTHONPATH=src` (or an editable install) because they are not
inside the package; that is the only reason the examples are one command
longer than the library import.

### 1.5 Smoke test

```python
import tat

from tat.mesh import CartesianMesh
from tat.fvm.control_volume import ControlVolume
from tat.models import ConductionProblem
from tat.boundary_conditions import PrescribedTemperature

print(tat.__version__)                     # 0.3.4

cv = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(40,)))
problem = ConductionProblem(
    cv,
    conductivity=15.0,          # W/(m K)
    density=7800.0,             # kg/m^3
    specific_heat=500.0,        # J/(kg K)
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
)
result = problem.solve(dt=1.0, n_steps=200, initial_temperature=300.0)
print(result.final_temperature.min(), result.final_temperature.max())
```

Expected output: `0.3.4` followed by a temperature range that has relaxed
from 300 K towards the linear 300–400 K steady profile (the transient has
not yet reached it — see §8.5 for `solve_steady`).

---

## 2. The mental model in one page

The package has four stacked layers. You can stop at any one of them; each
layer is a strict superset of the control that the layer below offers.

```
┌─────────────────────────────────────────────────────────────────────────┐
│  ConductionProblem  (tat.models)                                        │
│  mesh + material + boundary objects + source                            │
│      .solve() .advance() .advance_adaptive() .solve_steady()            │
│      .from_material()                                                   │
├─────────────────────────────────────────────────────────────────────────┤
│  Driver functions  (tat.fvm.solver)                                     │
│  solve_transient_conduction()         — one step                        │
│  solve_transient_conduction_steps()   — n steps, factor-once            │
├─────────────────────────────────────────────────────────────────────────┤
│  Assembly  (tat.fvm.assembly, tat.fvm.face_flux)                        │
│  conductance dicts → sparse matrix + rhs                                │
├─────────────────────────────────────────────────────────────────────────┤
│  Geometry  (tat.mesh, tat.fvm.control_volume)                           │
│  CartesianMesh / CylindricalMesh / SphericalMesh / AxisymmetricMesh     │
│  ControlVolume — volumes, face areas, distances, face slices            │
└─────────────────────────────────────────────────────────────────────────┘
```

**`ConductionProblem` is the intended entry point.** It owns the mesh, the
material, the list of boundary-condition objects and the volumetric source,
and it knows which time driver to call and whether the problem is nonlinear.
The lower layers are used when the coefficients change from step to step in
a way the problem object cannot express (for example, you want to re-assemble
a different source field at every step yourself).

### 2.1 The equation being solved

For every cell *P* with volume *V*ₚ, thermal capacitance *C*ₚ = ρ cₚ Vₚ, and
faces *f*:

```
ρ c_p dT/dt = div(k grad T) + q'''

C_P dT_P/dt = Σ_f G_f (T_N − T_P) + q'''_P V_P + boundary terms
```

`G_f` is a face conductance (W/K) produced from the mesh geometry and the
conductivity. Boundary conditions enter either as an extra conductance
(Dirichlet via a large-but-finite conduction path, convection, radiation), or
directly on the right-hand side (prescribed heat flux). The theta scheme
weights the old and new time levels by θ ∈ [0, 1].

Axis units are 0, 1, 2 in order. `side` is always `"lower"` or `"upper"`
along that axis. Nothing in the API ever takes a coordinate for a boundary —
only `(axis, side)`.

---

## 3. Your first problem, step by step

This walks through every object that a complete solve involves. The physics
is a 1-D stainless-steel slab with a volumetric heat source and both faces
held at 300 K.

### 3.1 Mesh

```python
from tat.mesh import CartesianMesh

mesh = CartesianMesh(
    bounds=((0.0, 0.5),),   # one axis, from 0 to 0.5 m
    cells=(40,),            # 40 cells of 12.5 mm
)
print(mesh.ndim, mesh.shape)          # 1 (40,)
print(mesh.cell_centers[0][:3])       # [0.00625 0.01875 0.03125]
```

`bounds` is a tuple of `(lo, hi)` pairs, one per axis. `cells` is a tuple of
cell counts with the same length. `mesh.shape` is `(40,)`.

### 3.2 Control volume view

`ControlVolume` wraps a mesh with the indexing helpers the assembly needs.

```python
from tat.fvm.control_volume import ControlVolume

cv = ControlVolume(mesh)
print(cv.shape)                       # (40,)
print(cv.cell_volumes[:3])            # m^3 per cell
print(cv.face_areas[0][:3])           # m^2 of the faces normal to axis 0
```

`cv.shape` is the same tuple as `mesh.shape` and is what you pass as
`initial_temperature` shape (or in place of it, see §8.4).

### 3.3 Boundary conditions

A boundary condition is an object, not a dictionary. The object knows its
`(axis, side)` and knows how to turn itself into a conductance and/or a
right-hand-side contribution **given** the local conductivity.

```python
from tat.boundary_conditions import PrescribedTemperature

bc_hot = PrescribedTemperature(0, "lower", 300.0)   # x = 0 held at 300 K
bc_cool = PrescribedTemperature(0, "upper", 300.0)  # x = 0.5 held at 300 K
```

A boundary is identified by its axis and side; the coordinate is implied by
the axis bounds. See §7 for every type.

### 3.4 The problem

```python
import numpy as np
from tat.models import ConductionProblem

problem = ConductionProblem(
    cv,
    conductivity=15.0,        # W/(m K)
    density=8000.0,           # kg/m^3
    specific_heat=500.0,      # J/(kg K)
    boundary_conditions=[bc_hot, bc_cool],
    volumetric_heat_generation=np.full(cv.shape, 2.0e5),   # W/m^3
)
```

`volumetric_heat_generation` defaults to `0.0`; scalar, cell-shaped array,
or a callable `q(cv, t)` are all accepted. A callable needs a driver that
evaluates time — `advance()` or `advance_adaptive()` — and is rejected by
`solve()`, which needs constant data.

### 3.5 Solve and inspect

```python
result = problem.solve(dt=1.0, n_steps=300, initial_temperature=300.0)
# a scalar initial_temperature is expanded to cv.shape

print(type(result).__name__)            # TransientTimeSeriesResult
print(result.times[:3])                 # [0. 1. 2.]
print(result.temperatures.shape)        # (301, 40)
print(result.temperatures[-1].min())    # final field, minimum
print(result.final_temperature.max())   # same thing, last step
```

`result` carries the whole history: `times` (length `n_steps + 1`),
`temperatures` (shape `(n_steps + 1, *cv.shape)`), and per-step arrays
`residual_norms`, `relative_residuals`, `iterations`, `converged`.

The steady state can be computed directly instead of integrating to it:

```python
steady = problem.solve_steady()
print(steady.max(), "W/m^3 source, k=15, L=0.5 →",
      "expected peak rise", 2.0e5 * 0.5**2 / (8 * 15.0), "K above 300")
```

That is the parabolic profile of a constant-source slab, so the peak cell
centre is about `q L² / (8 k)` ≈ 416.7 K above 300 K. The finite-volume
result reproduces it.

---

## 4. Quick reference: the five common calls

| Task | Call |
|---|---|
| steady state | `problem.solve_steady()` |
| fixed step, constant data | `problem.solve(dt, n_steps, initial_temperature, theta=…)` |
| arbitrary time levels, time-dependent data | `problem.advance(times, initial_temperature, theta=…)` |
| automatic step control | `problem.advance_adaptive(t_end, initial_temperature, rtol=…)` |
| one low-level step | `solve_transient_conduction(cv, …)` |

`theta` values (§8.2): `1.0` backward Euler (default, first order,
unconditionally stable), `0.5` Crank-Nicolson (second order, unconditionally
stable), `0.0` forward Euler (explicit, conditionally stable — a step above
the stability limit is rejected with a clear `ValueError`).

---

## 5. Meshes

All four meshes are structured orthogonal grids. They share the interface in
`tat.mesh.structured.StructuredMesh`:

- `mesh.ndim`, `mesh.shape`
- `mesh.cell_centers` — a tuple with one coordinate array per axis
- `mesh.cell_volumes` — array of shape `mesh.shape`
- `mesh.face_areas` — a tuple of face-area arrays, one per axis
- `mesh.face_distances` — a tuple of distances from cell centre to face
- `mesh.face_coordinates` — face coordinate values per axis (length
  `n + 1` on that axis)
- `mesh.periodic_axes` — tuple of bools
- `mesh.degenerate_faces` — masks of zero-area faces (the r = 0 ring)

### 5.1 `CartesianMesh`

```python
from tat.mesh import CartesianMesh

slab = CartesianMesh(bounds=((0.0, 0.1),), cells=(20,))
plate = CartesianMesh(bounds=((0.0, 0.2), (0.0, 0.12)), cells=(40, 24))
block = CartesianMesh(bounds=((0.0, 0.1), (0.0, 0.08), (0.0, 0.06)),
                      cells=(10, 8, 6))

print(slab.shape, plate.shape, block.shape)
print(plate.cell_volumes.sum())     # 0.024 m^2 × 1 m depth
```

The 2-D plate solver treats the out-of-plane direction as unit depth, so
areas are metres and volumes are m².

#### Periodic axes

```python
ring = CartesianMesh(
    bounds=((0.0, 0.1), (0.0, 0.1)),
    cells=(20, 20),
    periodic_axes=(True, False),   # axis 0 wraps: upper face → lower face
)
print(ring.periodic_axes)          # (True, False)
```

A periodic axis has no boundary: its two seam faces are connected by a
conductance. **Applying a boundary condition to a periodic axis is rejected**
with `ValueError` naming the offending condition — this is deliberate, since
the seam is not a boundary (§19).

#### Graded (non-uniform) axes

Any axis can be stretched by supplying explicit **face** coordinates with
`face_positions`. The tuple has the same length as the number of axes; an
entry of `None` keeps that axis uniform.

```python
import numpy as np
from tat.mesh import CartesianMesh

# 6 cells, clustered near x = 0 and stretched towards x = 0.1
faces = np.array([0.0, 0.002, 0.006, 0.014, 0.03, 0.06, 0.1])
graded = CartesianMesh(
    bounds=((0.0, 0.1),),
    cells=(6,),
    face_positions=(faces,),
)
print(np.diff(faces))                  # cell widths
print(graded.cell_centers[0])          # midpoints of those widths
```

`face_positions` must be a monotone sequence from the lower to the upper
bound; `cells` still says how many cells there are. Geometry (volumes, face
areas, face distances) and every conductance are derived from the face
coordinates and cell centres, so a graded mesh is exact, not an
approximation. In particular the two-point resistance of an internal face
splits the distance between the two cell centres at the actual face position
rather than in the middle, which keeps the scheme exact on graded meshes even
when the conductivity jumps from one cell to the next.

A useful helper for a mildly stretched mesh (first cell `ratio` times wider
than the last) is in the test suite at `tests/test_graded_mesh.py`; copy the
four-line `graded_faces()` function:

```python
def graded_faces(lower, upper, n, ratio=1.5):
    widths = np.linspace(ratio, 1.0, n)
    return lower + (upper - lower) * np.cumsum(
        np.concatenate(([0.0], widths))
    ) / widths.sum()

faces = graded_faces(0.0, 1.0, 8)
```

### 5.2 `CylindricalMesh` — 3-D (r, θ, z)

```python
from tat.mesh import CylindricalMesh

# hollow cylinder: inner radius 10 mm, outer 50 mm, height 0.1 m
cyl = CylindricalMesh(
    bounds=((0.01, 0.05), (0.0, 2.0 * np.pi), (0.0, 0.1)),
    cells=(20, 16, 4),
)
print(cyl.shape)                       # (20, 16, 4)
print(cyl.periodic_axes)               # (False, True, False)
print(cyl.cell_volumes.sum())          # ≈ π (0.05² − 0.01²) × 0.1
```

The θ axis is periodic automatically; you do not pass `periodic_axes`.
Boundary conditions into a cylindrical problem go on the r ends (axis 0) and
the z ends (axis 2). You cannot put a BC on the θ axis — it is periodic.

Radial conductances are integrated analytically between cell centres:

- cylinder: `R = r_f ln(r_f / r_P) / (k A_f)`
- sphere:   `R = r_f² (1/r_P − 1/r_f) / (k A_f)`

so coarse radial meshes still get the exact log profile.

### 5.3 `SphericalMesh` — 3-D (r, θ, φ)

```python
from tat.mesh import SphericalMesh

sphere = SphericalMesh(
    bounds=((0.005, 0.02), (0.0, np.pi), (0.0, 2.0 * np.pi)),
    cells=(8, 12, 16),
)
print(sphere.shape, sphere.periodic_axes)      # (8,12,16) (False, False, True)
```

φ is periodic; θ runs from pole to pole. Cells at the poles (r-axis? no —
θ = 0 and θ = π) have vanishing area in the φ direction, which is why
`degenerate_faces` exists.

### 5.4 `AxisymmetricMesh` — 2-D (r, z)

When the solution does not depend on θ, the problem reduces to a 2-D (r, z)
field. `AxisymmetricMesh` exposes exactly that, so the solver sees shape
`(nr, nz)` with r on axis 0 and z on axis 1, and the per-radian geometry is
integrated analytically. The radial conductances use the same
coordinate-integrated (logarithmic) resistance as the cylindrical mesh, so a
radial temperature profile is reproduced exactly on any radial grading.

```python
from tat.mesh import AxisymmetricMesh

ax = AxisymmetricMesh(bounds=((0.01, 0.05), (0.0, 0.2)), cells=(20, 10))
print(ax.shape)                            # (20, 10)
print(ax.cell_volumes.sum())               # per radian: 0.5 (0.05² − 0.01²) × 0.2
```

Axisymmetric cases are the cheapest realistic geometry the toolkit has: one
20 × 10 solve is 200 unknowns instead of 20 × 16 × 10 = 3,200.

A worked annulus:

```python
from tat.fvm.control_volume import ControlVolume
from tat.models import ConductionProblem
from tat.boundary_conditions import PrescribedTemperature

cv_ax = ControlVolume(ax)
p_ax = ConductionProblem(
    cv_ax, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),   # inner radius
        PrescribedTemperature(0, "upper", 300.0),   # outer radius
    ],
)
T_ax = p_ax.solve_steady()
print(T_ax.min(), T_ax.max())
```

The z ends are insulated by default in the sense that no BC there means no
conductance and no flux: **a face with no boundary condition is treated as
zero-flux.** (Only a *connected component with no Dirichlet or Robin BC at
all* is a singular problem — see §19.)

### 5.5 Mesh build checklist

- `bounds` and `cells` must have equal length (`mesh.ndim`).
- `face_positions`, if given, must be a tuple of length `mesh.ndim`, each
  entry either `None` or a strictly increasing 1-D array of length
  `cells[axis] + 1` covering the bounds.
- A periodic axis cannot also carry a boundary condition.
- Every boundary you care about needs an object; an uncovered face is
  adiabatic.

---

## 6. Material properties and `k(T)`

Material data goes into `ConductionProblem(conductivity=…, density=…,
specific_heat=…)`. Each may be:

| Form | Meaning |
|---|---|
| a float | constant over the mesh |
| an array shaped `cv.shape` | cell-by-cell (a tabulated field) |
| `ConstantProperty(value)` | explicit constant |
| `TabulatedProperty(temperatures, values)` | piecewise-linear `f(T)` |
| `CallableProperty(function)` | arbitrary `f(T)` |

`density` and `specific_heat` must be **constant over a run** (see §20). A
`CallableProperty`/`TabulatedProperty` for `k` is supported and triggers the
Picard loop (§9).

### 6.1 Constant and cell-wise arrays

```python
problem = ConductionProblem(cv, conductivity=15.0, density=7800.0, specific_heat=500.0,
                            boundary_conditions=[])
```

### 6.2 `CallableProperty` — k(T)

```python
from tat.properties import CallableProperty

k_t = CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0), name="k")
```

The callable receives a cell-centred temperature array (or scalar) and must
return the conductivity in W/(m K). The `name=` argument is only used in
error messages and `repr`.

### 6.3 `TabulatedProperty` — piecewise-linear k(T)

```python
from tat.properties import TabulatedProperty

k_tab = TabulatedProperty(
    temperatures=[300.0, 400.0, 500.0],
    values=[15.0, 17.0, 19.0],
)
```

Between table points the value is linearly interpolated; outside the table
the end values are clamped (no extrapolation blow-up).

### 6.4 A named material — `Material` and `from_material`

```python
from tat.properties import Material

steel = Material(
    conductivity=k_tab,
    density=7800.0,
    specific_heat=500.0,
    name="AISI-304-ish",
)
problem = ConductionProblem.from_material(
    cv,
    steel,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
)
print(problem.solve_steady()[[0, -1]])      # end-cell temperatures
```

`from_material` is a classmethod and accepts the same `volumetric_heat_generation`
and `contact_resistance` keywords as the constructor. `Material` also exposes
a `properties_at(T)`-style evaluation through `evaluate_property` if you need
the raw numbers.

### 6.5 What validation to expect

- Conductivity must be positive; `ConstantProperty` / `TabulatedProperty` /
  `CallableProperty` take `positive=True` by default and reject non-positive
  values at evaluation.
- An array property must have exactly `cv.shape` — anything else raises
  `ValueError` naming the offending argument.
- `density` or `specific_heat` given as a property object raises
  `NotImplementedError` from `_check_constant_storage()`: variable storage is
  out of scope (§20).

---

## 7. Boundary conditions

All boundary-condition objects live in `tat.boundary_conditions`.

| Class | Physical meaning | Enters the system as |
|---|---|---|
| `PrescribedTemperature(axis, side, temperature)` | Dirichlet: face held at T | conductance × T_b on the RHS |
| `Convection(axis, side, h, T_inf)` | Robin: q = h (T_inf − T_face) inward | series conductance with conduction |
| `HeatFlux(axis, side, inward_heat_flux)` | Neumann: prescribed inward flux [W/m²] | RHS only |
| `Insulated(axis, side)` | adiabatic | nothing |
| `Radiation(axis, side, emissivity, T_inf)` | linearised εσ(T_inf⁴ − T_s⁴) | linearised conductance, refreshed per Picard sweep |

Every *value* argument — `temperature`, `h`, `ambient_temperature`,
`inward_heat_flux`, `emissivity` — may be a **scalar**, a **face-shaped
array**, or a **callable `f(t)`** (in which case it requires a driver that
evaluates time: `advance`, `advance_adaptive`, or an explicit `time=`).

A face-shaped array has the **face-group layout**: the shape of the mesh
with the group's own axis kept as a length-1 slice
(`cv.face_areas[axis][cv.boundary_face_slices(axis, side)[1]].shape`).
A **0-d scalar is broadcast** across the whole group; any other shape is
rejected.  A condition prescribed on a face of zero area (the axis of a
solid body, a pole cap) is rejected — use `Insulated` there instead.

`side` is `"lower"` or `"upper"`. An axis side may carry only one condition;
a duplicated `(axis, side)` is rejected.

### 7.1 `PrescribedTemperature`

```python
PrescribedTemperature(0, "lower", 373.15)                   # scalar
PrescribedTemperature(0, "upper", lambda t: 300.0 + 10.0 * t)  # ramp
```

The additional conductance is the conduction path from the last cell centre
to the face. Since `T_face` is known, the term `G (T_face − T_P)` goes to the
RHS and `G` to the matrix diagonal.

Works with `solve_steady()` **only when the value is constant**; a callable
raises `TypeError("… is time-dependent; a steady solve needs constant
boundary data.")`.

### 7.2 `Convection`

```python
from tat.boundary_conditions import Convection

Convection(0, "lower", heat_transfer_coefficient=25.0, ambient_temperature=500.0)
Convection(0, "lower",
           heat_transfer_coefficient=lambda t: 10.0 + 2.0 * t,
           ambient_temperature=500.0)
```

The convection resistance 1/(h A) is placed in series with the conduction
resistance to the face, exactly like a Dirichlet boundary with a finite
surface coefficient. This is the Robin condition that makes the matrix SPD
without any Dirichlet condition, so it is the standard way to avoid a
singular steady problem.

### 7.3 `HeatFlux`

```python
import numpy as np
from tat.boundary_conditions import HeatFlux

HeatFlux(0, "lower", 2000.0)                                    # W/m² inward
HeatFlux(0, "lower", lambda t: 5e3 * np.sin(np.pi * t / 10.0))
```

**Positive means heat flows *into* the domain.** In one dimension the steady
rise through a slab of length L with only this flux (and an insulated far
face) is `q L / k` — but a pure-Neumann steady problem is singular, so pair
it with a temperature or convection condition somewhere, or use the transient
driver.

### 7.4 `Insulated`

```python
from tat.boundary_conditions import Insulated

Insulated(1, "upper")
```

Explicitly declares an adiabatic face. It is available so that a symmetric
or half-domain model reads self-documentingly; omitting the condition is
equivalent.

### 7.5 `Radiation`

```python
from tat.boundary_conditions import Radiation

# emissivity 0.8, ambient 300 K, default σ = 5.670374419e-8 W/(m² K⁴)
Radiation(0, "upper", 0.8, 300.0)
Radiation(0, "upper", emissivity=lambda t: 0.8, ambient_temperature=300.0)
```

The net flux εσ(T_inf⁴ − T_face⁴) is linearised about the true face
temperature `T_face` on every Picard sweep:

```
h_rad = ε σ (T_inf² + T_face²)(T_inf + T_face)
```

and enters as `h_rad A` in series with the conduction resistance, exactly
like `Convection`. Before every assembly the local surface balance
`G_c (T_cell − T_face) = ε σ (T_face⁴ − T_inf⁴)` is solved for `T_face`
(a few vectorised Newton iterations) from the adjacent cell temperature,
so at convergence the linearised flux reproduces the nonlinear one exactly
— the radiating surface is treated at the face, not at the cell centre.

`emissivity` must be in [0, 1]; the constructor validates it. The object
accepts an optional `surface_temperature` dict on `assemble_boundary_inputs`
(the temperature of the cell adjacent to the face), but the
`ConductionProblem` drivers feed it automatically from the Picard iterate —
you never pass it yourself in the normal API.

A complete radiation-cooled plate (§9.4) shows the full picture.

### 7.6 Mixed conditions — a complete example

```python
import numpy as np
from tat.boundary_conditions import Convection, HeatFlux, Insulated
from tat.fvm.control_volume import ControlVolume
from tat.mesh import CartesianMesh
from tat.models import ConductionProblem

cv2 = ControlVolume(CartesianMesh(bounds=((0.0, 0.1), (0.0, 0.05)), cells=(20, 10)))

p_mixed = ConductionProblem(
    cv2, conductivity=20.0, density=2700.0, specific_heat=900.0,
    boundary_conditions=[
        Convection(0, "lower", 25.0, 500.0),   # cooled/ heated from x=0
        HeatFlux(0, "upper", 2000.0),          # injected across x = L
        Insulated(1, "lower"),                 # bottom adiabatic
        Convection(1, "upper", 10.0, 300.0),   # top to cool air
    ],
)
T_mixed = p_mixed.solve_steady()
print(T_mixed.min(), T_mixed.max())
```

### 7.7 Duck-typed custom boundary conditions

Dispatch is duck-typed. A class that exposes `axis`, `side` and the methods
that `assemble_boundary_inputs` needs behaves as a first-class condition with
no library modification. The methods are:

| Method | Return | Used when |
|---|---|---|
| `conductances(cv, conductivity, time=None)` | array over the condition's own face | the BC contributes a conductance |
| `temperature_field(cv, time=None)` | array (scalar/face) | the BC contributes a temperature |
| `flux_field(cv, time=None)` | array (scalar/face) | the BC contributes a flux |

A minimal worked example — a fixed flux that is recast as a `PrescribedTemperature`
backed by a large conductance:

```python
class BigConductanceDirichlet:
    PRESCRIBED = 1e6

    def __init__(self, axis, side, temperature):
        self.axis, self.side = axis, side
        self._temperature = temperature

    def conductances(self, cv, conductivity, time=None):
        # use a fixed, very large conductance instead of the conduction path
        face = cv.boundary_face_slices(self.axis, self.side)[1]
        return np.full(cv.face_areas[self.axis][face].shape, self.PRESCRIBED)

    def temperature_field(self, cv, time=None):
        return self._temperature


duck_cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(5,)))
duck_problem = ConductionProblem(
    duck_cv,
    conductivity=100.0, density=1000.0, specific_heat=500.0,
    boundary_conditions=[
        BigConductanceDirichlet(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
)
duck_temperature = duck_problem.solve_steady()
print(duck_temperature[0])  # ~400 K at the prescribed face
```

In practice you would only reach for this when the built-in classes do not
have the right physics; for everything in the table above they do.

Two protocol points matter for nonlinear problems (§9). A condition whose
conductance depends on the (unknown) surface temperature should set
``needs_surface_temperature = True``; the condition is then re-evaluated
inside the nonlinear iteration (with ``surface_temperature=`` passed to
``conductances``). And because a duck-typed ``conductances`` method can
depend on temperature in a way the library cannot differentiate, such a
condition rules out the analytic Newton Jacobian: ``nonlinear_solver=
"auto"`` uses Picard iteration for the whole problem, and an explicit
``nonlinear_solver="newton"`` raises `ValueError`. A ``flux_field``-only
condition carries no temperature dependence and keeps the Jacobian
available.

---

## 8. Time drivers in detail

### 8.1 `problem.solve(dt, n_steps, initial_temperature, **options)`

Fixed step, constant operator — the fast path. The matrix is factorised once
and the LU factors reused for every step.

```python
result = problem.solve(
    dt=1.0,
    n_steps=300,
    initial_temperature=300.0,
    theta=0.5,              # Crank-Nicolson, second order
    linear_solver="direct",
    store_steps=10,         # keep only 10 evenly spaced snapshots
    check_residuals=True,   # compute the true residual diagnostic
)
print(result.temperatures.shape)        # (10, *cv.shape)
print(result.snapshot_steps)            # [0, 33, 66, …, 300]
```

`**options` are forwarded to `solve_transient_conduction_steps`:
`theta`, `linear_solver`, `solver_options`, `permc_spec`, `store_steps`,
`check_residuals`, `callback`, `t0`, `estimate_condition`, and the Picard
options when the problem is nonlinear.

**Order of accuracy:** backward Euler is first order, Crank-Nicolson second
order in *time* and gamma-oscillation-free only when the step is small
relative to the boundary change. A step-function boundary temperature is
better resolved with backward Euler, many small CN steps, or Crank-Nicolson
with Rannacher startup smoothing (`rannacher_steps`, §8.3); a smooth ramp is
the CN sweet spot.

### 8.2 `theta` and stability

| theta | Scheme | Order | Stability |
|---|---|---|---|
| `1.0` | backward Euler | 1 | unconditional |
| `0.5` | Crank-Nicolson | 2 | unconditional |
| `0.0` | forward Euler (explicit) | 1 | conditional: `dt ≤ …` |

For `theta < 0.5`, the step is checked against the explicit stability limit;
a too-large step is **rejected** with a message naming the permitted `dt`.
This guard is active in `solve()` and in `advance()` alike — you can never
silently diverge:

```python
try:
    problem.solve(dt=100.0, n_steps=2, initial_temperature=300.0, theta=0.0)
except ValueError as exc:
    print(exc)
    # theta=0.0 with dt=100.0 exceeds the explicit stability limit;
    # use dt <= 13.5417 s or theta >= 0.5.
```

`theta` must lie in `[0, 1]`; anything else raises `ValueError`.

### 8.3 `problem.advance(times, initial_temperature, *, theta=1.0, …)`

Use this when boundary data or the source depend on time, or when the time
levels are uneven.

```python
times = np.linspace(0.0, 10.0, 101)                       # 0.1 s steps

p_ramp = ConductionProblem(
    cv, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", lambda t: 300.0 + 10.0 * t),
        PrescribedTemperature(0, "upper", 400.0),
    ],
)
r_ramp = p_ramp.advance(times, initial_temperature=300.0)
print(r_ramp.times[-1], r_ramp.temperatures.shape)         # 10.0 (101, 40)
```

Properties of `advance`:

- `times` must be strictly increasing with at least two entries; the step
  size may vary from step to step.
- Boundary values and the source are evaluated at **both ends of each
  interval** and weighted by the theta scheme, so `theta=0.5` keeps its
  second-order accuracy when the data vary in time. With `theta=1.0`
  (backward Euler) they enter at `t = times[k+1]`, the end of the interval;
  the operator and source of the old level are carried over from the
  previous step, so each step needs exactly one new assembly.
- `rannacher_steps=N` (with `theta < 1`) covers the **first interval with
  `N` backward-Euler substeps** and the rest with the requested theta scheme
  (Rannacher startup smoothing). Crank-Nicolson damps the stiffest modes
  only weakly — their amplification factor tends to −1 — so a sudden
  boundary change from a step initial field rings for many steps (on a
  uniform grid the Heisler sphere at Bi → ∞ undershoots the ambient
  temperature by tens of kelvin without it; see
  `examples/heisler_sphere_cooling.py`). Two backward-Euler half-steps
  (`rannacher_steps=2`) damp those modes while keeping the scheme
  second-order overall. The returned series is sampled at `times` only,
  and the diagnostics of the first interval are aggregated onto its single
  step. `rannacher_steps` with `theta=1` is rejected: backward Euler needs
  no smoothing.
- The LU factor is reused as long as the *operator* is unchanged — a
  time-dependent ambient temperature or heat flux keeps the same factor, and
  a time-dependent Dirichlet value does too. Only a changing conductance set
  (a time-dependent `h`, a time-dependent k, a recovering mesh) triggers a
  refactor. The operator is compared exactly, and step sizes that differ
  from the previous one only by floating-point noise (as `np.linspace`
  produces) also keep the factor.
- `volumetric_heat_generation` may be `q(cv, t)` and is re-evaluated at each
  step.
- The true-residual diagnostic follows the same opt-in policy as `solve()`:
  with the direct solver `residual_norms` and `relative_residuals` are NaN
  unless `check_residuals=True`; the iterative solvers always report the
  true residual of every Krylov solve (§8.10).

### 8.4 `initial_temperature`

Accepted by every driver: a scalar (expanded to `cv.shape`) or an array of
exactly `cv.shape` (a field, e.g. to restart from a previous result):

```python
restart = problem.advance(np.linspace(10.0, 20.0, 101), r_ramp.final_temperature)
```

### 8.5 `solve_steady()`

Solves `K T = b` directly.

```python
T_steady = problem.solve_steady()
```

- With a linear problem, it is a single sparse direct solve — no time
  integration and no `dt` accuracy question.
- With a nonlinear problem (`k(T)` or `Radiation`) it runs Picard to
  convergence (`picard_tolerance`, `picard_max_iterations`).
- Time-dependent boundary values raise `TypeError`; a steady solve has no
  "time" to evaluate them at.
- `permc_spec=` accepts the direct-solver ordering (§11.4).

### 8.6 `advance_adaptive(t_end, …)`

Automatic step-size control from a backward-Euler vs Crank-Nicolson estimate.

```python
result = problem.advance_adaptive(
    20.0,                    # final time
    300.0,                   # initial temperature (scalar or field)
    dt0=1e-3,                # first trial step (default: scale of the problem)
    dt_min=1e-6, dt_max=0.5, # step-size clamp (dt_min=0.0 means "no clamp")
    rtol=1e-3, atol=1e-6,    # per-cell tolerance on the local error
    safety=0.9,              # step growth/shrink factor
    max_steps=10000,         # hard budget; refused beyond it
)
print(result.n_steps, result.times[-1], result.rejected_steps)
print(result.step_sizes[:5])
print(result.error_estimates[:5])
```

How it works: for each trial step it solves **both** a backward-Euler and a
Crank-Nicolson linearisation of the same step. Their difference
`|T_cn − T_be|` estimates the O(dt²) local error of backward Euler (the
Crank-Nicolson error is one order higher, so the difference is conservative
for the accepted solution at resolved step sizes). It is a **heuristic
controller, not a rigorous local-error bound** — see
`examples/adaptive_estimator_study.py` and VERIFICATION.md §6.9 for the
comparison against step-doubling and embedded Runge–Kutta estimates and
the observed `rtol` → global-error tracking (global error decreases in
proportion to `rtol`). The step is accepted when the indicator is below
`atol + rtol · max(|T_cn|, |T_be|)` **in every cell**;
the accepted solution is the Crank-Nicolson one. The next step is scaled by
`safety · err^(−1/2)` (clamped to `dt_min`/`dt_max`). A rejected step is
counted and the step size is halved and retried. When the estimate passes,
the step size grows — which is what you want after a ramp turns off.

Return fields (`AdaptiveTimeSeriesResult`): `times`, `temperatures`,
`step_sizes` (length `n_steps`), `error_estimates` (length `n_steps`),
`rejected_steps`, `final_temperature`, `n_steps`.

The adaptive stepper runs the Picard loop for a `k(T)` and for `Radiation`
(`picard_tolerance`, `picard_max_iterations` are accepted) — the same as the
other drivers. Only the Crank-Nicolson system takes part in the iteration;
the backward-Euler solution that enters the error estimate is solved once
per trial from the converged state. With time-independent boundary data and
source the conduction operator is assembled once for the whole run instead
of twice per trial. Before 0.3.0 it froze the conductivity at the initial
state; that was fixed and is covered by regression tests.

A nonlinear adaptive run:

```python
from tat.boundary_conditions import Radiation
from tat.properties import CallableProperty

cv_long = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(40,)))
p_nl = ConductionProblem(
    cv_long,
    conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0), name="k"),
    density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 500.0),
        Radiation(0, "upper", 0.8, 300.0),
    ],
)
steady_nl = p_nl.solve_steady()
adaptive_nl = p_nl.advance_adaptive(20.0, 300.0, rtol=1e-3)
print(steady_nl.min(), steady_nl.max())                # ~491 to ~500 K
print(adaptive_nl.n_steps, adaptive_nl.rejected_steps)  # ~53, 2
```

### 8.7 Low-level drivers

Use these when the coefficients change from step to step in a way you want to
control yourself.

```python
from tat.fvm.solver import (
    solve_transient_conduction,
    solve_transient_conduction_steps,
)
from tat.models import internal_conductances

conductances = internal_conductances(cv, 15.0)        # {axis: array}

one_step = solve_transient_conduction(
    cv,
    density=7800.0, specific_heat=500.0,
    dt=1.0,
    old_temperature=np.full(cv.shape, 300.0),
    internal_conductances=conductances,
    boundary_conductances={},          # per (axis, side)
    boundary_temperatures={},          # per (axis, side)
    inward_heat_fluxes={},             # per (axis, side)
    volumetric_heat_generation=0.0,
    theta=1.0,
)
print(type(one_step).__name__)         # TransientSolveResult
print(one_step.temperature.shape, one_step.residual_norm)
```

`TransientSolveResult` carries `temperature`, `residual_norm`,
`relative_residual`, `matrix`, `rhs`, `condition_estimate`, `linear_solver`,
`converged`, `iterations`, `residual_history` (empty for CG/BiCGSTAB/MINRES unless `track_residual_history=True`, see §11.2).

`solve_transient_conduction_steps` behaves like `problem.solve` but takes
raw dictionaries:

```python
from tat.boundary_conditions import assemble_boundary_inputs

conds = [
    PrescribedTemperature(0, "lower", 400.0),
    PrescribedTemperature(0, "upper", 300.0),
]
b_cond, b_temp, b_flux = assemble_boundary_inputs(cv_long, 15.0, conds)

seen = []
series = solve_transient_conduction_steps(
    cv_long,
    density=7800.0, specific_heat=500.0, dt=1.0,
    initial_temperature=np.full(cv_long.shape, 300.0),
    n_steps=10,
    internal_conductances=internal_conductances(cv_long, 15.0),
    boundary_conductances=b_cond,
    boundary_temperatures=b_temp,
    inward_heat_fluxes=b_flux,
    store_steps=[0, 5, 10],
    callback=lambda step, time, temperature: seen.append(step),
)
print(series.snapshot_steps, series.temperatures.shape)   # [0 5 10] (3, 40)
print(seen[:3])                                            # [1, 2, 3]
```

`assemble_boundary_inputs(cv, conductivity, conditions, time=None,
surface_temperature=None)` returns the three dictionaries individually so you
can pass them onward; it is also what `ConductionProblem` uses internally.

### 8.8 Snapshot storage: `store_steps`

`store_steps` is an argument of `solve_transient_conduction_steps` (and hence
of `problem.solve` via `**options`). It has three modes:

| Value | Effect |
|---|---|
| `"all"` (default) | store every step; `snapshot_steps is None` |
| integer `k ≥ 2` | store `k` evenly spaced snapshots including initial and final |
| sequence of indices | store exactly those; must include `0` and `n_steps` |

Diagnostic arrays (`times`, `residual_norms`, `iterations`, `converged`)
always cover every step; only the temperature history is thinned.

```python
series = solve_transient_conduction_steps(
    cv_long, density=7800.0, specific_heat=500.0, dt=1.0,
    initial_temperature=np.full(cv_long.shape, 300.0), n_steps=10,
    internal_conductances=internal_conductances(cv_long, 15.0),
    boundary_conductances=b_cond, boundary_temperatures=b_temp,
    store_steps=2,
)
print(series.snapshot_steps)               # [0 10]
print(series.temperature_at_step(10).shape)
```

### 8.9 Per-step callback

`callback(step, time, temperature)` is called after each accepted step with
the step index (1-based), the time reached, and the cell field. It is called
whether or not the step is stored, and works for both direct and iterative
linear solvers.

### 8.10 `check_residuals`

For the direct solver the true residual is a machine-precision quantity by
construction, so computing it (one extra sparse mat-vec per step) is off by
default: `residual_norms` and `relative_residuals` are NaN unless
`check_residuals=True`. The iterative driver always reports the true
residual of every Krylov solve. `advance()` follows exactly the same
policy (since 0.3.2): its `check_residuals` parameter defaults to `False`
and the direct solver leaves the diagnostic arrays NaN unless you ask for
them.

---

## 9. Nonlinear problems: `k(T)`, `cp(T)` and radiation

### 9.1 What turns a problem nonlinear

`ConductionProblem._needs_nonlinear()` is true when any of the following
holds:

1. `conductivity` is temperature-dependent — an object with ``evaluate``
   (`CallableProperty`, `TabulatedProperty`, or a custom property object);
2. `specific_heat` is temperature-dependent (same forms) — handled
   through the enthalpy storage form ``rho (H(T_new) - H(T_old)) / dt``;
3. any boundary condition declares ``needs_surface_temperature``
   (`Radiation` does, as can a duck-typed condition, §7.7).

In all four drivers (`solve`, `advance`, `advance_adaptive`,
`solve_steady`) an outer nonlinear iteration then runs per step or solve.
`density` must be a scalar or a cell-centred array: a
temperature-dependent density is rejected by the transient drivers with
`TypeError`, because with ``rho(T)`` the enthalpy product ``rho(T) H(T)``
would depend on the arbitrary enthalpy reference (`docs/theory.md §8`).
A temperature-dependent `specific_heat`, by contrast, is supported
through the enthalpy form.

### 9.2 Picard-primed Newton (default) and Picard

``nonlinear_solver="auto"`` (the default) runs **Picard-primed Newton**:
a few Picard sweeps first bring the iterate into Newton's basin, then
Newton iterations with the analytic flux Jacobian - differentiating the
face conductances through ``k(T)`` and the radiation surface balance -
converge quadratically. ``nonlinear_solver="picard"`` forces the plain
Picard fixed-point iteration of §9.3. The resolution rules are:

- ``"auto"`` falls back to Picard when the analytic Jacobian is
  unavailable — a duck-typed boundary condition with a ``conductances``
  method (§7.7) — or when the linear solver assumes a symmetric operator
  (`linear_solver="cg"` / `"minres"`): the Newton Jacobian of a ``k(T)``
  problem is non-symmetric.
- An explicit ``nonlinear_solver="newton"`` that cannot be honoured
  raises `ValueError` instead of silently degrading.

```python
problem = ConductionProblem(
    cv_long,
    conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0), name="k"),
    density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 500.0),
        Radiation(0, "upper", 0.8, 300.0),
    ],
)

T_nonlinear = problem.solve_steady(
    picard_tolerance=1e-10,
    picard_max_iterations=200,
)
```

For `solve`, `advance`, `advance_adaptive` the same two options are accepted
(the latter two as keyword arguments in the signature; both are validated:
`picard_tolerance > 0`, `picard_max_iterations ≥ 1`). Non-convergence raises
`RuntimeError` naming the last change in kelvin, not a silent wrong answer -
with a hint to raise the iteration budget, shrink the step, or use
`nonlinear_solver="picard"`, whichever applies.

### 9.3 How the Picard sweeps work, and step-size advice

Per Picard sweep `m`:

1. Evaluate `k` at `T^(m)` (cell field).
2. Reassemble the conductances, including the linearised radiation
   conductance at `T_s^(m)`.
3. Solve the linear system for `T^(m+1)`.
4. Stop when `max |T^(m+1) − T^(m)| ≤ picard_tolerance`
   (default `1e-8`), or raise after `picard_max_iterations` (default `100`).

Under ``"auto"`` the sweeps stop as soon as the iterate is primed and
Newton takes over (§9.2); under ``"picard"`` they run to the tolerance.

- Picard converges linearly; the stronger the `k(T)` dependence and the larger
  the temperature swing per step, the more sweeps. If you see
  `picard_max_iterations` failures, reduce `dt` — the fixed-point map
  shrinks with the step.
- `k(T)` is evaluated at the *cell field*, so a spatially varying `k` is
  natural.
- `specific_heat(T)` is supported through the enthalpy form; only
  `density` must stay temperature-independent (§9.1).
- `TabulatedProperty` *clamps* values outside its table to the nearest
  end point (with zero derivative there), so a transient overshoot does
  not fail — but extend the table to cover the temperatures you expect
  rather than relying on the clamp for accuracy.
- `CallableProperty` without an analytic ``derivative=`` is
  differentiated by central finite differences for the Newton Jacobian;
  supply the derivative for strongly nonlinear ``k(T)``.

### 9.4 Worked radiation balance

A thin plate with one face held at 500 K and the other radiating to a 300 K
surround loses heat by radiation only:

```python
cv_rad = ControlVolume(CartesianMesh(bounds=((0.0, 0.01),), cells=(10,)))
p_rad = ConductionProblem(
    cv_rad, conductivity=150.0, density=8000.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 500.0),
        Radiation(0, "upper", 0.8, 300.0),
    ],
)
T_rad = p_rad.solve_steady()
print(T_rad[0], T_rad[-1])      # ~500 K and somewhat below

# check the flux against εσ(500⁴ − T_s⁴) at the surface
sigma = 5.670374419e-8
print("radiative flux range:",
      sigma * 0.8 * (500.0**4 - T_rad[-1]**4),
      "to", sigma * 0.8 * (500.0**4 - T_rad[0]**4))
```

The linearised conductance reproduces the exact Stefan-Boltzmann balance at
convergence (the library's own test closes the balance to 1e-3).

---

## 10. Contact resistance

An area-specific `R_contact` [m² K/W] can be placed on every internal face of
a chosen axis. It is a `ConductionProblem` attribute:

```python
problem = ConductionProblem(
    cv, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
    contact_resistance={0: 1e-3},       # scalar → every internal face of axis 0
)
```

The value may be

- a **scalar** — applied to every internal face of that axis, or
- an **array** shaped like the internal faces of that axis
  (`cv.face_areas[axis][cv.internal_face_slices(axis)[2]].shape`),
  so a single joint at a given plane is expressed as a zero array with the
  joint entry set.

Validation at construction: dict-only, integer axis keys inside the mesh,
finite and non-negative values, the array shape must match the internal faces
of the axis. All four drivers honour `contact_resistance`, including
`advance_adaptive`.

### 10.1 A single joint plane

A 20-cell slab with one resistive face at the mid-plane (`contact[9]`):

```python
n = 20
contact = np.zeros(n - 1)
contact[9] = 1e-3              # m² K/W at the face between cells 9 and 10

cv_c = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(n,)))
p_c = ConductionProblem(
    cv_c, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
    contact_resistance={0: contact},
)
T_c = p_c.solve_steady()
print(T_c[9], T_c[10])               # 358.66 K, 341.30 K
print("interface jump:", T_c[9] - T_c[10])   # 17.39 K
```

The interface jump equals `q'' (dx/k + R_c)`: the sealed flux is
`(400 − 300)/(0.1/15 + 1e-3) = 12 000 W/m²`, and with `dx = 0.005 m`,
`q''(dx/k) = 4 K`, `q'' R_c = 12 K`, total 16 K plus the cell-centre
offset geometry — the analytic check in `tests/test_contact_resistance.py`
closes to 1e-6 relative.

### 10.2 When to use `contact_resistance` rather than a thin k=500 layer

`contact_resistance` is exact for the interface condition
`q'' = ΔT / (R_c + conduction)` and does not add cells or a stiff
conductivity contrast. Use it for bolted joints, thermal pastes, coatings.

---

## 11. Linear solvers

### 11.1 The default: direct

`linear_solver="direct"` (the default everywhere) assembles a CSR matrix and
solves with SuperLU. In the multi-step driver the matrix is factorised once
and the factors reused for every step where the operator is unchanged, so the
per-step cost is a triangular solve.

A 40×40 plate at 180 steps is ~0.06 s excluding factorisation; the LU
factorisation itself is ~0.007 s.

### 11.2 Iterative methods

`linear_solver` accepts `"cg"`, `"minres"`, `"gmres"`, `"bicgstab"`, and
`solver_options` is forwarded to SciPy:

```python
import numpy as np

cv_iter = ControlVolume(CartesianMesh(bounds=((0.0, 0.1), (0.0, 0.05)), cells=(20, 10)))
p_iter = ConductionProblem(
    cv_iter, conductivity=20.0, density=2700.0, specific_heat=900.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
        PrescribedTemperature(1, "lower", 400.0),
        PrescribedTemperature(1, "upper", 300.0),
    ],
)

result = p_iter.solve(
    dt=0.1, n_steps=10, initial_temperature=np.full(cv_iter.shape, 300.0),
    linear_solver="cg",
    solver_options={"rtol": 1e-10, "maxiter": 2000},
)
print(result.converged[:3], result.iterations[:3])
```

Choose by matrix property:

| Method | Requires | Notes |
|---|---|---|
| `cg` | SPD matrix | natural choice: the conduction matrix is SPD once every connected component has a Dirichlet or Robin condition |
| `minres` | symmetric | for symmetric indefinite the CG proof does not apply |
| `gmres` | general | robust to nonsymmetry; can stall on hard systems without a preconditioner |
| `bicgstab` | general | cheap matvecs, irregular residual norm |

`result.converged`, `result.iterations`, `result.residual_norms` are
available either as arrays (per step) or scalars (one-step `solve_transient_conduction`).

`solve_iterative` computes the true residual norm of the final iterate but
does not record a residual history for CG, BiCGSTAB and MINRES unless you
ask for it with `track_residual_history=True` (directly or through
`solver_options=`): recording `‖rhs − A·x_k‖` at every iteration costs one
extra sparse matrix-vector product per iteration and used to double the
cost of every iterative solve. The iteration count, the convergence flag
and the final residual norm are always exact either way. GMRES always
records SciPy's own preconditioned residual estimates, which come free.

Interactive use through the low-level API:

```python
import numpy as np
from tat.fvm.assembly import assemble_transient_conduction_system
from tat.solvers.iterative import (
    make_ilu_preconditioner,
    make_jacobi_preconditioner,
    solve_iterative,
)

# one assembled step (matrix, rhs) from the low-level assembly
matrix, rhs = assemble_transient_conduction_system(
    cv_long, density=7800.0, specific_heat=500.0, dt=1.0,
    old_temperature=np.full(cv_long.shape, 300.0),
    internal_conductances=internal_conductances(cv_long, 15.0),
    boundary_conductances=b_cond, boundary_temperatures=b_temp,
    theta=1.0,
)

# M approximates A^{-1} (SciPy convention)
M_jac = make_jacobi_preconditioner(matrix)
M_ilu = make_ilu_preconditioner(matrix, drop_tol=1e-4, fill_factor=10.0)

sol = solve_iterative(matrix, rhs, method="cg", M=M_jac, rtol=1e-9, maxiter=1000)
print(sol.converged, sol.iterations, sol.residual_norm)
```

Preconditioner advice: Jacobi keeps the preconditioner symmetric and is safe
for CG/MINRES; ILU is generally suitable for GMRES/BiCGSTAB but is **not**
automatically symmetric, so do not hand it to CG/MINRES without knowing what
you are doing.

### 11.3 When iterative beats direct

From the bundled scalability benchmark (40×40 to 400×400, 180 steps each;
its wall times predate 0.3.2, where the iterative multi-step driver stopped
re-assembling the operator every step and CG/BiCGSTAB/MINRES stopped paying
a second matrix-vector product per iteration — iterative runs are now
substantially faster than the bundled report, with identical iteration
counts and solutions):

- Direct is fastest for 2-D up to a few thousand unknowns, and its factor
  cost grows with fill-in (see §15).
- GMRES+ILU costs the fewest matvecs per step (~3 at 100×100 versus ~103 for
  unpreconditioned CG) and is the cheapest iterative candidate when memory is
  the constraint.
- CG+Jacobi barely helps CG on these problems (the conduction matrix is
  already well conditioned per cell; the missing ingredient is the global
  low-frequency mode).
- In 3-D the picture flips: beyond ~20^3 cells the direct factorisation's
  fill-in dominates everything, and CG+AMG (optional `tat[amg]` extra,
  `solver_options={"preconditioner": "amg"}`) is the scalable choice - its
  iteration count stays at ~4-6 per step from 12^3 to 40^3 cells while
  unpreconditioned CG grows from 20 to 65. See
  `examples/benchmark_iterative_scalability_3d.py` and VERIFICATION.md §6.6.

Matrix assembly reuses a cached CSR sparsity pattern per control volume:
the mesh fixes which entries can be nonzero, so repeated assemblies -
every Picard/Newton sweep and time step - fill values into the existing
pattern instead of rebuilding index arrays and converting COO to CSR.
On a 48^3-cell problem this makes steady assembly roughly 5x faster than
the former per-call COO-to-CSR path, with identical matrices.

### 11.4 SuperLU ordering: `permc_spec`

`permc_spec=` is accepted by `solve_transient_conduction`,
`solve_transient_conduction_steps`, `solve_steady`, `advance`,
`advance_adaptive`, and the driver methods.

- `None` (default) uses `default_permc_spec(shape)`: `MMD_AT_PLUS_A` for a
  3-D mesh, SciPy's default (`COLAMD`) for 1-D/2-D.
- For 3-D, `MMD_AT_PLUS_A` roughly halves the fill-in compared with COLAMD.
- You can pin any SuperLU ordering explicitly; `MMD_AT_PLUS_A` and
  `COLAMD` give the same answer to round-off (verified in
  `tests/verification/test_external_benchmarks.py`).

### 11.5 Condition number estimate

`estimate_condition=True` on the one-step solver (or
`solve_sparse_direct(..., estimate_condition=True)`) computes a 1-norm
condition estimate and stores it in `condition_estimate`; it costs an extra
factorisation-scale operation, so it is opt-in.

---

## 12. Diagnostics: heat rates and energy balance

The helpers in `tat.fvm.face_flux` turn a temperature field into face-by-face
heat rates (W), so an energy audit is three lines.

```python
from tat.fvm.face_flux import (
    boundary_face_heat_rate,
    cell_heat_balance,
    internal_face_heat_rate,
)

hot, cold = 400.0, 300.0
cv_d = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(40,)))
p_d = ConductionProblem(
    cv_d, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", hot),
        PrescribedTemperature(0, "upper", cold),
    ],
)
T_d = p_d.solve_steady()

internal = {axis: internal_face_heat_rate(cv_d, T_d, 15.0, axis)
            for axis in range(cv_d.ndim)}
boundary = {
    (0, "lower"): boundary_face_heat_rate(cv_d, T_d, hot, 15.0, 0, "lower"),
    (0, "upper"): boundary_face_heat_rate(cv_d, T_d, cold, 15.0, 0, "upper"),
}
net = cell_heat_balance(cv_d, internal_heat_rates=internal,
                        boundary_heat_rates=boundary)

analytic_flux = 15.0 * (hot - cold) / 0.1
print("analytic heat rate [W]:", analytic_flux)
print("boundary lower:", boundary[(0, "lower")].item())
print("max |net cell balance| [W]:", np.abs(net).max())
```

`net` is the net heat input to each cell from all faces; for a converged
steady field it is zero to round-off, and summing it over the domain equals
the total boundary inflow. The full runnable version is
`examples/diagnostics.py`.

Helper signatures:

- `internal_face_heat_rate(cv, temperature, conductivity, axis)` — positive
  from lower-index cell to higher-index cell.
- `boundary_face_heat_rate(cv, temperature, boundary_temperature,
  conductivity, axis, side)` — positive inward.
- `boundary_heat_flux_rate(cv, inward_heat_flux, axis, side)`.
- `periodic_face_heat_rate(cv, temperature, conductivity, axis)` — positive
  from the last cell to the first.
- `cell_heat_balance(cv, internal_heat_rates=None, boundary_heat_rates=None,
  periodic_heat_rates=None)` → ndarray of shape `cv.shape`.
  Each rate argument is a **0-d scalar** (broadcast across the group) or
  an array of exactly the group shape — internal groups carry `n − 1` on
  their axis, boundary and periodic groups carry `1`.

---

## 13. Grid convergence (GCI)

`tat.gci` implements the standard three-grid study (Roache 1998; Celik et
al. 2008).

```python
from tat.gci import observed_order, grid_convergence_index, richardson_extrapolation

# a scalar quantity on three successively refined grids (r = 2 halving)
fine, medium, coarse = 0.2644, 1.070, 4.870

p_obs = observed_order(fine, medium, coarse)          # ≈ 2.24
result = grid_convergence_index(fine, medium, coarse)
print(result.observed_order, result.extrapolated, result.gci_fine)
print(result.gci_medium, result.asymptotic_ratio)
print(richardson_extrapolation(fine, coarse, 2.0))
```

Functions:

- `observed_order(fine, medium, coarse, r21=2.0, r32=None)` — `p` from
  `ln((f_3 − f_2)/(f_2 − f_1)) / ln r`. `r21` is `h_medium/h_fine`; `r32`
  defaults to `r21`.
- `richardson_extrapolation(fine, coarse, order, r=2.0)` —
  `value = fine + (fine − coarse)/(r^p − 1)`.
- `grid_convergence_index(fine, medium, coarse, *, r21=2.0, r32=None,
  safety_factor=1.25)` → `GridConvergenceResult(observed_order,
  extrapolated, gci_fine, gci_medium, asymptotic_ratio, refinement_fine,
  refinement_coarse)`. `safety_factor` is 1.25 for three or more grids (the
  default) and 3.0 for a two-grid estimate. The GCI values are relative
  fractions of the corresponding grid value.

### 13.1 A real study with the toolkit

A consistent way to generate the three values: solve the same scalar probe on
three mesh resolutions and feed the probe values to `gci`:

```python
from tat.gci import observed_order as obs_order

def probe_centre(nx):
    cv_i = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(nx,)))
    p_i = ConductionProblem(
        cv_i, conductivity=15.0, density=7800.0, specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    T_i = p_i.solve_steady()
    return float(T_i[(nx - 1) // 2])

vals = [probe_centre(n) for n in (80, 40, 20)]
print(vals)                                    # 350.625, 351.25, 352.5
print("observed order:", obs_order(*vals))     # 1.0 on a linear-profile cell-centre probe
```

Interpretation note: the centre-cell probe of a linear profile sits exactly
on the analytic solution for even `nx`, so the difference between grids is
pure cell-centre offset and converges at first order; a face-flux or
interior-gradient probe converges at two. The convergence tables in §16 use
the maximum error of the field, which is second order.

A complete worked study is bundled as `examples/gci_study_nafems_t4.py`:
the NAFEMS T4 plate on four grids (30×60 to 240×480, r = 2) with the
surface-temperature quantity of interest analysed through
`grid_convergence_index`. Both triples are in the asymptotic range
(p = 1.99, asymptotic ratio 0.9997-0.9999, GCI_fine = 0.0026 % on the
finest triple) and extrapolate to 18.2538 degC against the published
18.25 degC. See VERIFICATION.md §6.7 for the tables.

---

## 14. Visualization

All plotting helpers live in `tat.visualization` and accept an optional `ax=`
so you can compose panels yourself. `matplotlib` is an optional dependency;
import only if you plot.

### 14.1 1-D histories and profiles

```python
import matplotlib
matplotlib.use("Agg")             # headless / CI
import matplotlib.pyplot as plt
from tat.visualization import plot_cell_temperature_history, plot_temperature_profiles

# the 40-cell 0–0.5 m slab from §3
mesh = CartesianMesh(bounds=((0.0, 0.5),), cells=(40,))
cv_vis = ControlVolume(mesh)
p_vis = ConductionProblem(
    cv_vis, conductivity=15.0, density=8000.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 300.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
    volumetric_heat_generation=np.full(cv_vis.shape, 2.0e5),
)
result = p_vis.solve(dt=1.0, n_steps=300, initial_temperature=300.0)

fig1, ax1 = plot_cell_temperature_history(result, cell_indices=[0, 10, 20, 39])
fig2, ax2 = plot_temperature_profiles(
    result,
    coordinates=mesh.cell_centers[0],
    steps=[0, 30, 120, 300],
)
plt.close(fig1); plt.close(fig2)
```

`plot_cell_temperature_history(result, cell_indices, *, labels=None, ax=None)`
plots T(t) at cells of a 1-D run. `plot_temperature_profiles(result,
coordinates, steps, *, labels=None, ax=None)` plots T(x) at selected steps
(`steps` indices into `result.times`).

### 14.2 2-D cell histories

New in 0.3.0:

```python
from tat.visualization import plot_cell_temperature_history_2d

nx, ny = 20, 20
mesh_2d = CartesianMesh(bounds=((0.0, 0.1), (0.0, 0.1)), cells=(nx, ny))
cv_2d = ControlVolume(mesh_2d)
p_2d = ConductionProblem(
    cv_2d, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(a, s, 400.0)
        for a in range(2) for s in ("lower", "upper")
    ],
)
result_2d = p_2d.solve(dt=5.0, n_steps=40, initial_temperature=300.0)

fig, ax = plot_cell_temperature_history_2d(
    result_2d,
    cells=[(0, 0), (10, 10), (nx - 1, ny - 1)],
)
plt.close(fig)
```

`cells` is a list of `(i, j)` index tuples; `labels=` renames the curves.

### 14.3 2-D contours

```python
from tat.visualization import plot_temperature_contours

fig, axes = plot_temperature_contours(
    mesh_2d,
    result_2d,
    steps=[0, 20, 40],
    levels=25,
)
plt.close(fig)
```

`plot_temperature_contours(mesh, result, steps, *, labels=None, ax=None,
levels=20, vmin=None, vmax=None)` returns `(fig, axes)`. The mesh carries the
cell-centre coordinates; `steps` are indices into `result.times`.

### 14.4 3-D slices

```python
from tat.visualization import plot_temperature_slices

mesh3d = CartesianMesh(bounds=((0.0, 0.1), (0.0, 0.1), (0.0, 0.1)),
                       cells=(8, 8, 8))
cv3d = ControlVolume(mesh3d)
p3d = ConductionProblem(
    cv3d, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(a, s, 400.0)
        for a in range(3) for s in ("lower", "upper")
    ],
)
result3d = p3d.solve(dt=10.0, n_steps=50, initial_temperature=300.0)
fig, axes = plot_temperature_slices(
    mesh3d, result3d, step=50,
    xy_index=4, xz_index=4, yz_index=4,
    levels=20,
)
plt.close(fig)
```

`step` is an index into `result3d.times`; at least one of the three slice
indices selects the slice plane(s) to draw.  Slice planes are the 3-D
visualization offered: there is no volumetric or isosurface rendering
(the visualization extra is matplotlib-only), so draw slices at several
indices for a fuller picture of a 3-D field.

All `*_2d`/contour/slice functions raise a clear `ValueError` when the mesh
dimensionality does not match the plotting function.

---

## 15. Performance, memory and parallelism

### 15.1 Per-step cost is dominated by the LU factor

Measured with `solve_transient_conduction_steps`, direct solver, uniform
Cartesian, Dirichlet all round. "Per step" excludes the one-off LU
factorisation.

| Mesh | Unknowns | Per step | LU factor | LU fill (nnz) | Fill memory |
|---|---|---|---|---|---|
| 40×40 | 1,600 | 0.24 ms | 0.007 s | 0.16 M | 2 MB |
| 80×80 | 6,400 | 1.05 ms | 0.028 s | 0.6 M | 7 MB |
| 160×160 | 25,600 | 11.5 ms | 0.17 s | 1.4 M | 17 MB |
| 200×200 | 40,000 | 18.3 ms | 0.33 s | 3.5 M | 42 MB |
| 300×300 | 90,000 | 44 ms | 0.92 s | 7.9 M | 95 MB |
| 400×400 | 160,000 | 67 ms | 2.24 s | 17.5 M | 210 MB |

The fill-in is the wall: 3-D is limited by the direct solver, not by Python.
A 40³ mesh needs about 1.2 GB and ~75 s to factorise with SuperLU even with
the reduced-fill ordering.

### 15.2 Memory-saving knobs

- `store_steps=k` or snapshots list (§8.8) — do not keep the whole history.
- `check_residuals=False` (default) — avoids one mat-vec per step.
- Iterative solver with `M=make_ilu_preconditioner(A)` for large 3-D (still
  memory-heavy per Krylov step but no dense factors).
- `permc_spec="MMD_AT_PLUS_A"` for 3-D (the default already).

### 15.3 Parallelism

Every solve is single-threaded: SuperLU is not threaded and sparse
mat-vecs are `scipy.sparse` C loops. The right parallelism is **one
`ConductionProblem` per process** — independent cases parallelise
trivially with `concurrent.futures.ProcessPoolExecutor`. Threads do not help
because Python's C extensions here hold the GIL or are single-threaded
internally.

```python
def run_case(params):
    k, bc_value = params
    cv_p = ControlVolume(CartesianMesh(bounds=((0.0, 0.1),), cells=(40,)))
    p = ConductionProblem(
        cv_p, conductivity=k, density=7800.0, specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", bc_value),
            PrescribedTemperature(0, "upper", 300.0),
        ],
    )
    return p.solve_steady().max()

cases = [(k, bc) for k in (10.0, 15.0, 20.0) for bc in (400.0, 450.0)]
peaks = [run_case(case) for case in cases]      # sequential reference
print(peaks)
```

Swapping the last line for a process pool is the whole parallel version:

```text
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        peaks = list(ex.map(run_case, cases))
```

The pool is deliberately *not* executed inside the documentation test: some
sandboxes mount `/dev/shm` with noexec, which makes `ProcessPoolExecutor`
fail with `FileNotFoundError` on the semaphore — a host limitation, not a
problem with the cases. On a normal Linux/macOS machine, or under WSL, the
pool version works as written.

There is no helper wrapping this yet (it is the top item in the backlog); the
function above is the whole pattern.

---

## 16. Verification and accuracy

Everything in `VERIFICATION.md` is reproducible:

```bash
PYTHONPATH=src python tests/verification/verification_report.py
MPLBACKEND=Agg PYTHONPATH=src python examples/validation_plate_2d.py
```

### 16.1 Spatial order

1-D transient slab, square-wave initial condition, both faces at 400 K,
θ = 0.5, dt = 0.02 s, T = 20 s, against the Fourier series:

| nx | max error [K] | order |
|---|---|---|
| 10 | 4.870 | – |
| 40 | 0.2644 | 2.02 |
| 160 | 0.01648 | 2.00 |
| 320 | 0.004116 | 2.00 |

Second-order spatial accuracy, as expected for a cell-centred finite-volume
discretisation with two-point face fluxes.

### 16.2 Temporal order

Lumped capacitance (one cell), exact exponential, T = 1 s:

| dt [s] | backward Euler error | order | Crank-Nicolson error | order |
|---|---|---|---|---|
| 0.2 | 2.141 | – | 5.082e-2 | – |
| 0.1 | 1.104 | 0.95 | 1.268e-2 | 2.00 |
| 0.05 | 0.5611 | 0.98 | 3.170e-3 | 2.00 |
| 0.025 | 0.2829 | 0.99 | 7.923e-4 | 2.00 |
| 0.0125 | 0.1420 | 0.99 | 1.981e-4 | 2.00 |

### 16.3 External benchmarks (NAFEMS)

**T3 — 1-D transient conduction, sinusoidal boundary.** Bar 0.1 m,
k = 35, ρ = 7200, c_p = 440.5; T(0,t) = 0, T(L,t) = 100 sin(πt/40) °C;
reference **36.6 °C at x = 0.08 m, t = 32 s**, Crank–Nicolson dt = 0.01 s:

| nx | T at x=0.08 [°C] | relative error |
|---|---|---|
| 20 | 36.423 | 0.48 % |
| 40 | 36.558 | 0.11 % |
| 80 | 36.593 | 0.02 % |
| 160 | 36.602 | 0.01 % |

The published acceptance limit is 2 %; 40 cells gives 0.11 %.

**T4 — 2-D steady conduction with convection.** Plate 0.6 × 1.0 m, k = 52,
bottom 100 °C, left insulated, top/right h = 750 to 0 °C; reference
**18.25 °C at (0.6, 0.2) m**:

| nx × ny | T [°C] | relative error |
|---|---|---|
| 30 × 60 | 18.2780 | 0.153 % |
| 60 × 120 | 18.2598 | 0.054 % |
| 120 × 240 | 18.2553 | 0.029 % |
| 240 × 480 | 18.2541 | 0.023 % |

Both direct-solver orderings give the same result.

### 16.4 The 2-D plate reference

`examples/validation_plate_2d.py` compares a 40×40 backward-Euler plate solve
with a double Fourier series at t = 900 s: **max absolute error 2.43e-2 K**
(MAE 9.87e-3 K). This is the regression guard for the solver.

A companion example, `examples/heisler_sphere_cooling.py`, reproduces the
classical Heisler chart for transient cooling of a solid sphere against
the Carslaw & Jaeger series (Biot numbers 0.1 to ∞): errors over the
chart range stay below 5e-2 K on an 80-cell radial mesh and joint
space/time refinement confirms second order (observed 1.9).

### 16.5 Internal analytic checks (test suite)

- 1-D slab vs Fourier series (order > 1.9); steady hollow-cylinder log
  profile (< 1 %); transient sphere vs series (order > 1.9); energy
  conservation on a 2π-periodic cylindrical annulus.
- Steady nonlinear `k(T) = 15 + 0.5(T−300)` recovers `q'' = (1/L)∫k dT`
  = 40 000 W/m² to rtol 1e-8; tabulated k matches to 1e-6.
- Radiation conductance matches `h_rad = εσ(T_inf² + T_s²)(T_inf + T_s)`
  and closes the radiation/conduction balance to 1e-3.
- Contact-resistance jump equals `q''(dx/k + R_c)` to rtol 1e-6.
- Graded-mesh solution converges at second order (> 1.9).
- Adaptive global error tracks `rtol`: 2.8e-1 at 1e-2, 3.7e-2 at 1e-3,
  3.8e-3 at 1e-4, 3.9e-4 at 1e-5 in 9/19/54/169 steps.

### 16.6 Full test suite

```bash
python -m pytest -q          # 675 passed
ruff check src tests examples  # All checks passed
```

Coverage is 92 % of `src/` (2,211 statements, 178 missed).

---

## 17. API reference (compact)

### 17.1 Meshes — `tat.mesh`

| Class | Constructor | Geometry |
|---|---|---|
| `CartesianMesh` | `(bounds, cells, periodic_axes=None, face_positions=None)` | x / x,y / x,y,z |
| `CylindricalMesh` | `(bounds, cells, face_positions=None)` | r, θ, z (θ periodic) |
| `SphericalMesh` | `(bounds, cells, face_positions=None)` | r, θ, φ (φ periodic) |
| `AxisymmetricMesh` | `(bounds, cells, face_positions=None)` | r, z (2-D) |

All expose the `StructuredMesh` interface in §5.

### 17.2 Control volume — `tat.fvm.control_volume`

`ControlVolume(mesh)` with `mesh`, `ndim`, `shape`, `cell_volumes`,
`face_areas`, `face_distances`, `face_coordinates`, `periodic_axes`,
`degenerate_faces`, `internal_face_slices(axis)`,
`boundary_face_slices(axis, side)`, `periodic_face_slices(axis)`.

`face_areas` and `face_distances` are stored so that the faces normal to
axis `a` have `cells[a] + 1` entries along `a` (`cells[a] - 1` for internal
faces), and every face group — internal, boundary or periodic — is
indexed with slices that keep `a` as a length-1 slice (`slice(None, 1)` or
`slice(-1, None)` for boundary/periodic groups, `slice(1, N)`/`slice(0, N-1)`
for internal faces).  This is the same layout `face_areas[axis][face]`,
the conductance functions of `tat.fvm.face_flux` and every
boundary-condition field use, so a value can never be attached to the
wrong cell of a mesh with a single-cell transverse axis.

### 17.3 Boundary conditions — `tat.boundary_conditions`

| Class | Constructor |
|---|---|
| `PrescribedTemperature` | `(axis, side, temperature)` |
| `Convection` | `(axis, side, heat_transfer_coefficient, ambient_temperature)` |
| `HeatFlux` | `(axis, side, inward_heat_flux)` |
| `Insulated` | `(axis, side)` |
| `Radiation` | `(axis, side, emissivity, ambient_temperature, sigma=5.670374419e-8)` |

`assemble_boundary_inputs(cv, conductivity, conditions, time=None,
surface_temperature=None)` → `(boundary_conductances, boundary_temperatures,
inward_heat_fluxes)`.

### 17.4 Properties — `tat.properties`

| Object | Constructor |
|---|---|
| `ConstantProperty` | `(value, name='property', positive=True)` |
| `TabulatedProperty` | `(temperatures, values, name='property', positive=True)` |
| `CallableProperty` | `(function, name='property', positive=True)` |
| `Material` | `(conductivity, density, specific_heat, name=None)` |

`evaluate_property(property_or_value, temperature)` returns a cell-centred
array for any of the forms above.

### 17.5 `ConductionProblem` — `tat.models`

```
ConductionProblem(cv, conductivity, density, specific_heat,
                  boundary_conditions=[], volumetric_heat_generation=0.0,
                  contact_resistance=None)

.from_material(cv, material, boundary_conditions=None, *,
               volumetric_heat_generation=0.0, contact_resistance=None)

.solve(dt, n_steps, initial_temperature, **options)
.advance(times, initial_temperature, *, theta=1.0, linear_solver="direct",
         solver_options=None, permc_spec=None, picard_tolerance=1e-8,
         picard_max_iterations=100, check_residuals=False,
         rannacher_steps=0)
.advance_adaptive(t_end, initial_temperature, *, dt0=None, dt_min=0.0,
                  dt_max=None, rtol=1e-3, atol=1e-6, safety=0.9,
                  max_steps=10000, picard_tolerance=1e-8,
                  picard_max_iterations=100)
.solve_steady(*, permc_spec=None, picard_tolerance=1e-8,
              picard_max_iterations=100)
```

Result objects: `TransientTimeSeriesResult` (`times`, `temperatures`,
`residual_norms`, `relative_residuals`, `iterations`, `converged`,
`condition_estimate`, `snapshot_steps`, `n_steps`, `final_temperature`,
`temperature_at_step(step)`, `n_snapshots`), `AdaptiveTimeSeriesResult`
(`times`, `temperatures`, `step_sizes`, `error_estimates`, `rejected_steps`,
`n_steps`, `final_temperature`), `PicardResult` (`temperature`, `iterations`,
`delta_temperature`, `converged`), `TransientSolveResult`.

### 17.6 Solver functions — `tat.fvm.solver`

```
solve_transient_conduction(cv, density, specific_heat, dt, old_temperature,
    internal_conductances=None, boundary_conductances=None,
    boundary_temperatures=None, inward_heat_fluxes=None,
    periodic_conductances=None, volumetric_heat_generation=None, *,
    theta=1.0, estimate_condition=False, linear_solver="direct",
    solver_options=None, permc_spec=None)

solve_transient_conduction_steps(cv, density, specific_heat, dt,
    initial_temperature, n_steps, internal_conductances=None,
    boundary_conductances=None, boundary_temperatures=None,
    inward_heat_fluxes=None, periodic_conductances=None,
    volumetric_heat_generation=None, *, t0=0.0, theta=1.0,
    estimate_condition=False, linear_solver="direct", solver_options=None,
    permc_spec=None, store_steps="all", check_residuals=False, callback=None)
```

### 17.7 Linear algebra — `tat.solvers`

```
solve_sparse_direct(matrix, rhs, *, estimate_condition=False, permc_spec=None)
    → LinearSolveResult

solve_iterative(matrix, rhs, *, method="cg", x0=None, rtol=1e-8, atol=0.0,
                maxiter=None, M=None, restart=None)
    → IterativeSolveResult

make_jacobi_preconditioner(matrix)
make_ilu_preconditioner(matrix, *, drop_tol=1e-4, fill_factor=10.0)
default_permc_spec(shape)
```

### 17.8 GCI — `tat.gci`

`observed_order(fine, medium, coarse, r21=2.0, r32=None)`,
`richardson_extrapolation(fine, coarse, order, r=2.0)`,
`grid_convergence_index(fine, medium, coarse, *, r21=2.0, r32=None,
safety_factor=1.25)`, `GridConvergenceResult`.

### 17.9 Visualization — `tat.visualization`

```
plot_cell_temperature_history(result, cell_indices, *, labels=None, ax=None)
plot_cell_temperature_history_2d(result, cells, *, labels=None, ax=None)
plot_temperature_profiles(result, coordinates, steps, *, labels=None, ax=None)
plot_temperature_contours(mesh, result, steps, *, labels=None, ax=None,
                          levels=20, vmin=None, vmax=None)
plot_temperature_slices(mesh, result, step, *, xy_index=None, xz_index=None,
                        yz_index=None, levels=20, vmin=None, vmax=None)
```

### 17.10 Top-level exports — `tat`

`ConductionProblem`, `PrescribedTemperature`, `Convection`, `HeatFlux`,
`Insulated`, `Radiation`, `ControlVolume`, `CartesianMesh`,
`CylindricalMesh`, `SphericalMesh`, `AxisymmetricMesh`,
`solve_transient_conduction`, `solve_transient_conduction_steps`,
`TransientSolveResult`, `TransientTimeSeriesResult`,
`AdaptiveTimeSeriesResult`, `PicardResult`, `__version__`.

```python
from tat import ConductionProblem, CartesianMesh, ControlVolume, PrescribedTemperature
```

---

## 18. Complete worked recipes

Each recipe is self-contained; all of them were executed when this guide was
written.

### 18.1 Steady conduction with a volumetric source

```python
cv = ControlVolume(CartesianMesh(bounds=((0.0, 0.5),), cells=(40,)))
problem = ConductionProblem(
    cv, conductivity=15.0, density=8000.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 300.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
    volumetric_heat_generation=np.full(cv.shape, 2.0e5),
)
T = problem.solve_steady()
print("peak:", T.max(), "analytic:", 300.0 + 2.0e5 * 0.5**2 / (8 * 15.0))
```

### 18.2 Transient plate with a localised heat source

```python
cv_plate = ControlVolume(
    CartesianMesh(bounds=((0.0, 0.2), (0.0, 0.12)), cells=(40, 24))
)
x, y = cv_plate.mesh.cell_centers
X, Y = np.meshgrid(x, y, indexing="ij")
source = np.zeros(cv_plate.shape)
source[(X >= 0.08) & (X <= 0.12) & (Y >= 0.045) & (Y <= 0.075)] = 5.0e6

p_plate = ConductionProblem(
    cv_plate, conductivity=20.0, density=2700.0, specific_heat=900.0,
    boundary_conditions=[
        PrescribedTemperature(axis, side, 300.0)
        for axis in range(2) for side in ("lower", "upper")
    ],
    volumetric_heat_generation=source,
)
r_plate = p_plate.solve(dt=0.5, n_steps=200, initial_temperature=300.0)
print(r_plate.final_temperature.min(), r_plate.final_temperature.max())
```

### 18.3 Time-dependent boundary and heat flux

```python
p_al = ConductionProblem(
    cv, conductivity=20.0, density=2700.0, specific_heat=900.0,
    boundary_conditions=[
        HeatFlux(0, "lower", lambda t: 5000.0 * np.sin(np.pi * t / 10.0)),
        Insulated(0, "upper"),
    ],
)
r_al = p_al.advance(np.linspace(0.0, 10.0, 101), 300.0, theta=0.5)
print(r_al.times[-1], r_al.final_temperature.max())
```

### 18.4 Time-dependent convection

```python
p_conv = ConductionProblem(
    cv, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        Convection(0, "lower",
                   heat_transfer_coefficient=lambda t: 10.0 + 2.0 * t,
                   ambient_temperature=500.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
)
r_conv = p_conv.advance(np.linspace(0.0, 5.0, 51), 300.0)
print(r_conv.final_temperature.max())
```

### 18.5 Hollow cylinder — radial steady conduction

```python
from tat.mesh import CylindricalMesh

cyl = ControlVolume(
    CylindricalMesh(bounds=((0.01, 0.05), (0.0, 2.0 * np.pi), (0.0, 0.1)),
                    cells=(20, 16, 4))
)
p_cyl = ConductionProblem(
    cyl, conductivity=15.0, density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
)
T_cyl = p_cyl.solve_steady()
print(T_cyl.min(), T_cyl.max())          # 300–400, radial log profile
```

### 18.6 Nonlinear k(T) with radiation and adaptive time stepping

```python
p_nl_adapt = ConductionProblem(
    cv, conductivity=CallableProperty(lambda T: 15.0 + 0.05 * (T - 300.0), name="k"),
    density=7800.0, specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 500.0),
        Radiation(0, "upper", 0.8, 300.0),
    ],
)
print(p_nl_adapt.solve_steady().max())
adapt = p_nl_adapt.advance_adaptive(20.0, 300.0, rtol=1e-3)
print(adapt.n_steps, adapt.rejected_steps, adapt.times[-1])
```

### 18.7 Restart from a previous result

```python
first = p_nl_adapt.advance(np.linspace(0.0, 5.0, 51), 300.0)
second = p_nl_adapt.advance(
    np.linspace(5.0, 10.0, 51), first.final_temperature
)
print(second.times[0], second.times[-1])
```

### 18.8 Energy audit

See §12 — the `examples/diagnostics.py` script is the canonical form.

---

## 19. Troubleshooting: error messages and their causes

| Message (abbreviated) | Cause | Fix |
|---|---|---|
| `Boundary temperature is callable but no time was supplied` | used `solve()`/`solve_steady()` with a callable BC | use `advance()` (or `advance_adaptive()`), which evaluates time |
| `PrescribedTemperature.temperature is time-dependent; a steady solve needs constant boundary data` | `solve_steady()` with a callable BC | pass a constant, or use `advance()` to a large time |
| `Boundary condition PrescribedTemperature on axis 0 (lower): axis 0 is periodic…` | BC on a periodic axis | remove the condition; the seam is connected internally |
| `theta=0.0 with dt=100.0 exceeds the explicit stability limit; use dt <= …` | explicit step too large | reduce `dt` or use `theta ≥ 0.5` |
| `Volumetric heat generation must have shape (…)` / `must be finite` | wrong-shaped or NaN source array | reshape to `cv.shape`, check for NaN |
| `Conductivity must be scalar or have shape (…)` | array property shape mismatch | match `cv.shape` or pass a scalar |
| `contact_resistance must be a dict {axis: R_contact} or None` | passed a scalar or array directly | wrap in `{axis: value}` |
| `contact_resistance for axis 0 must be scalar or have shape (…)` | array length != internal faces of that axis | `len = cells[axis] − 1` or the full face slice shape |
| `The steady Picard iteration did not converge within …` | strong nonlinearity, too few sweeps | raise `picard_max_iterations`, shrink the step in transient runs |
| `… did not converge …` (RuntimeError from `advance_adaptive`) | Picard failed on a trial step | reduce `dt0`/`dt_max`, raise `picard_max_iterations` |
| Direct solver `RuntimeError`/singular-warning | connected component with **no** Dirichlet or Robin BC | add a `PrescribedTemperature`/`Convection`, or replace the pure-Neumann steady problem with a transient one |
| `initial_temperature must match the control-volume shape` | array of wrong shape | use `np.full(cv.shape, T0)` or a scalar |
| `times must be strictly increasing` | duplicated or decreasing times | sort / de-duplicate the array |
| `store_steps` snapshot error | a sequence that omits 0 or `n_steps` | include both endpoints |
| `A boundary condition is already set for (axis, side)` | two conditions on the same face | keep one condition per face |
| `A temperature-dependent density is not supported …` | `density` passed as `CallableProperty` to a transient driver | pass a scalar or cell array; use `specific_heat` (enthalpy form) for temperature-dependent storage |

Note on pure-Neumann steady problems: a domain whose only conditions are
`HeatFlux`/`Insulated` has a singular steady matrix (the temperature is
determined only up to a constant). This is a physics statement, not a bug.
Use a Dirichlet or convection face somewhere, or solve transiently.

---

## 20. Scope, limitations, and honest non-goals

This package performs numerical heat-conduction calculations. **It is not a
validated safety-critical engineering design tool.** Validate material data,
boundary conditions, mesh convergence and results independently for each
application.

Supported:

- one heat-conduction equation in 1-D, 2-D and 3-D structured orthogonal
  meshes (Cartesian, axisymmetric, cylindrical, spherical);
- graded axes, periodic axes, internal contact resistance;
- Dirichlet, Robin (convection and linearised radiation), Neumann,
  insulated; time-dependent scalar/array values;
- backward Euler, Crank-Nicolson, forward Euler; adaptive stepping;
- temperature-dependent `k(T)` and `cp(T)` (enthalpy form) via
  Picard-primed Newton (Picard fallback, §9.2); `density` a scalar or
  cell array, constant over a run;
- sparse direct (SuperLU) and Krylov (CG/MINRES/GMRES/BiCGSTAB) solvers,
  with Jacobi/ILU and optional PyAMG (`tat[amg]`) preconditioning;
- grid-convergence analysis (`tat.gci`) and visualisation helpers.

Explicitly out of scope (documented in `VERIFICATION.md §7` and
`docs/theory.md §8`):

- phase change (enthalpy method) and moving boundaries;
- advection / convection of the fluid (this is conduction only — `Convection`
  is a surface film, not a flow solver);
- anisotropic conductivity tensors;
- multi-domain coupling and view-factor / enclosure radiation;
- MPI / GPU parallelism (process-level parallelism works for independent
  cases);
- a manufactured-solution test for spatially varying sources;
- temperature-dependent density: the transient drivers raise `TypeError`
  for a property-object density (a scalar or cell array is fine);
- temperature-dependent heat *sources*: callable generation is
  `q(cv, t)` — there is no temperature argument;
- time-dependent data in `solve()` / `solve_steady()`: callable boundary
  values or coefficients, and callable heat-generation sources, raise
  `ValueError`/`TypeError` — use `advance()` / `advance_adaptive()`,
  which carry a time level at which to evaluate them;
- Newton iteration where its Jacobian is unavailable or inapplicable:
  duck-typed `conductances` boundary conditions, and the
  symmetric-only `cg`/`minres` linear solvers, fall back to Picard
  under `"auto"`; an explicit `nonlinear_solver="newton"` raises
  instead (§9.2);
- extrapolation of material tables: `TabulatedProperty` clamps outside
  its temperature range by design (§6.3).

Units are SI throughout, with no conversion layer: in particular the
`Radiation` balance is in absolute temperature (kelvin), so do not feed
it Celsius-scale fields.

3-D cost is a direct-solver fill-in limit: 40³ cells needs about 1.2 GB and
~75 s to factorise with SuperLU (the default 3-D ordering roughly halves that
against COLAMD). An AMG-preconditioned Krylov path is available with the
optional PyAMG extra (`tat[amg]`): `linear_solver="cg"` with
`solver_options={"preconditioner": "amg"}` keeps iteration counts
mesh-independent in 3-D (VERIFICATION.md §6.6).

---

## 21. Development and testing

```bash
python -m pip install -e ".[visualization]" pytest ruff

python -m pytest -q                      # 675 tests, ~175 s
ruff check src tests examples            # lint

# heavier checks, only if you touch the numerics:
PYTHONPATH=src python tests/verification/verification_report.py
MPLBACKEND=Agg PYTHONPATH=src python examples/validation_plate_2d.py
```

Layout:

```
src/tat/
  models.py                 ConductionProblem facade (re-exports below)
  drivers.py                solve/advance/solve_steady + assembly builders
  nonlinear.py              Picard-primed Newton, Jacobian, cp(T) enthalpy
  adaptive.py               advance_adaptive (BE-CN heuristic controller)
  boundary_conditions.py    BC objects + assemble_boundary_inputs
  properties.py             constants, tables, callables, Material
  gci.py                    Richardson / GCI
  benchmarks.py             error metrics + solver configurations
  visualization.py          1-D/2-D/3-D plots
  mesh/structured.py        the four meshes, graded axes, periodicity
  fvm/control_volume.py     indexing/geometry view
  fvm/assembly.py           steady & transient assembly helpers
  fvm/face_flux.py          conductances, heat rates, cell_heat_balance
  fvm/solver.py             one-step and multi-step drivers
  solvers/linear.py         SuperLU + permc_spec default
  solvers/iterative.py      CG/MINRES/GMRES/BiCGSTAB + preconditioners
tests/                      unit, fvm, solver, verification, benchmarks
examples/                   runnable scripts (see examples/README.md)
docs/theory.md              discretisation and method notes
VERIFICATION.md             convergence tables and NAFEMS benchmarks
CHANGELOG.md                0.2.0 → 0.3.0 history
```

### 21.1 Adding a new feature — suggested order

1. Geometry change → `mesh/structured.py` + geometry tests.
2. Discretisation change → `fvm/face_flux.py` / `fvm/assembly.py` + an
   analytic check in `tests/fvm/`.
3. New BC → `boundary_conditions.py`, implement `conductances` /
   `temperature_field` / `flux_field`, add a test in
   `tests/test_boundary_conditions.py`.
4. New driver option → the matching driver module (`drivers.py` /
   `nonlinear.py` / `adaptive.py`, re-exported through `models.py`) +
   `fvm/solver.py` + a test in the matching `tests/test_*.py`.
5. Update `VERIFICATION.md` if accuracy claims change and `CHANGELOG.md`
   always.

### 21.2 CI

`.github/workflows/ci.yml` runs on Python 3.10–3.12: install editable with
`[visualization]`, `ruff check src tests examples`, `pytest -q`.

---

## 22. Documentation verification

This guide also has a single-file HTML edition, `docs/USER_GUIDE.html`
(sidebar contents, syntax highlighting, light/dark toggle, print styles).
It is generated from this Markdown and committed; rebuild it after editing
the guide with:

```bash
python docs/build_html.py        # needs pandoc >= 3; writes docs/USER_GUIDE.html
python docs/build_html.py --pdf  # also renders docs/USER_GUIDE.pdf (WeasyPrint)
```

`tests/test_html_guide.py` checks that the HTML is self-contained, that
every heading and code block of this file is present in it, that all
in-page anchors resolve, and (when pandoc is installed) that the committed
HTML is not stale.

Every fenced `python` block in this guide (except the intentionally failing
snippets under §8.2 and §19, which are wrapped in `try/except`) is exercised
by a documentation test. To run it:

```bash
PYTHONPATH=src python -m pytest -q tests/test_docs_examples.py
```

If an example in this file needs changing because the API changed, that test
is the one that tells you.

---

*End of guide. For method details see `docs/theory.md`; for the evidence
behind the accuracy claims see `VERIFICATION.md`; for version history see
`CHANGELOG.md`.*
