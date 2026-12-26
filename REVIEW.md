# Scientific / mathematical / efficiency review of the source code

Review of `src/tat` (v0.3.0) with respect to numerical correctness,
mathematical consistency and computational efficiency.  Every finding below
was verified with a runnable experiment against the current code; the
numbers quoted were measured, not estimated.  Line references are to the
code as it stood at v0.3.0.

Baseline: `python -m pytest -q` → **484 passed, 1 skipped**.

> **Implementation status.** All findings have been fixed.  #1, #3, #2,
> #4, #5 and #8 were implemented first (in the order #1 → #3 → #2,
> including #6 and #7 → #4 → #5/#8) and shipped as 0.3.1; the remaining
> efficiency findings #9–#12 and the `AdaptiveTimeSeriesResult` docstring
> attribution followed in 0.3.2.  Every fix has regression tests and the
> measured improvements quoted below were reproduced after the fixes (for
> example `advance()` with a constant operator: 281 → 1 LU factorisations,
> 1.76 s → 0.56 s; the 400×400 CG solve: 2317 → 1159 matrix-vector
> products).  See `VERIFICATION.md §8` and `§9` for the measured
> before/after numbers and `USER_GUIDE.md §0.1`/`§0.2` for the user-facing
> summaries.  The findings below are kept unchanged as the historical
> record of the review.

**Publication planning** lives in `docs/JOURNAL_REVIEW.md` (journal
fit, current at v0.3.4) and `docs/PUBLICATION.md` (venue strategy);
this file is the v0.3.0 code-review record.

---

## Summary

| # | Area | Location | Severity |
|---|------|----------|----------|
| 1 | Axisymmetric radial face areas missing `dz` | `mesh/structured.py:775` | **Critical — wrong answers, no convergence** |
| 2 | Crank–Nicolson in `advance()` is first order for time-dependent data | `models.py:626-629` | **High — documented 2nd order is not delivered** |
| 3 | Two-point conductance wrong on graded meshes with varying `k` | `fvm/face_flux.py:111-112` | **High — 1st-order error where scheme should be exact** |
| 4 | Radiation fixed point does not solve the stated discrete balance | `boundary_conditions.py:206` | **High — O(h) error, 1st-order convergence** |
| 5 | `advance()` reuses a stale LU factor (unsound cache key) | `models.py:631-636` | **Medium — silent wrong results** |
| 6 | Nonlinear drivers drop inputs (source, `t0`, Picard options) | `models.py:314,710,718` | Medium — TypeError / silently ignored options |
| 7 | No explicit-stability guard in `advance()` | `models.py:601` vs `solver.py:255` | Medium — silent blow-up |
| 8 | `advance()` factor cache defeated by ulp-level `dt` noise | `models.py:624,631-636` | **Efficiency — 281 LU factors where 1 suffices** |
| 9 | Iterative multi-step driver re-assembles the operator every step | `fvm/solver.py:584` | Efficiency — assembly is ~70 % of CG run time |
| 10 | Adaptive stepper: BE system factorised inside every Picard sweep | `models.py:917-961` | Efficiency — ~2× waste in nonlinear runs |
| 11 | CG/MINRES/BiCGSTAB callback doubles the matvec count | `solvers/iterative.py:182-184` | Efficiency — 2× SpMVs per solve |
| 12 | Minor: index arrays rebuilt per call; doc inconsistencies | several | Low |

All proposed fixes (1–5, 8) were implemented in a scratch copy of the repository and
validated: **483 of 484 existing tests still pass** (the one failure is the test
that pins the old radiation formula, see #4), and the measured improvements below
were reproduced there.  Nothing in the working tree was modified.

---

## 1. `AxisymmetricMesh` radial face areas are missing `dz` (critical)

`src/tat/mesh/structured.py:775`:

```python
radial_areas = self._r_faces[:, None] * np.ones((1, nz))   # should be * dz[None, :]
```

The mesh is documented "per radian" (`cell_volumes = 0.5 (r₂²−r₁²) Δz` is correct),
and the area of a face normal to *r* per radian is `r_f · Δz`, not `r_f`.  Every
downstream quantity inherits the missing factor: internal radial conductances,
radial boundary conductances, prescribed heat fluxes on radial faces, and
`cell_heat_balance`.  The discrete balance becomes `(1/Δz)·(radial operator) + (axial
operator) = 0`, i.e. radial conduction is overstated by `1/Δz`.

**Measured impact** — steady problem with the exact harmonic solution
`T = r² − 2z²`, Dirichlet data on all four sides, uniform refinement:

| nr = nz | max error, current code | with fix |
|--------:|------------------------:|---------:|
| 20 | 4.9e-01 | 1.2e-03 |
| 40 | 5.0e-01 | 3.0e-04 |
| 80 | 5.1e-01 | 7.7e-05 |

The error **does not converge at all** — axisymmetric problems with genuine *r–z*
coupling are simply wrong.  The existing tests never caught it because both
axisymmetric tests (`test_axisymmetric_mesh_volume_and_radial_profile`, the
annulus example in the user guide) use *z*-uniform solutions, for which the axial
operator annihilates the solution exactly and the radial scaling cancels out.

A second, related inconsistency: the README and the class docstring promise
"coordinate-integrated radial conductances" for the axisymmetric mesh, but
`fvm/face_flux.py:83,179` only routes `CylindricalMesh`/`SphericalMesh` through the
exact logarithmic integration — `AxisymmetricMesh` silently falls through to the
two-point formula.  (On a radial log-profile test the two-point boundary
conductance alone leaves a 7.3e-02 K error where the fully consistent logarithmic
formulation is exact to 3.9e-12.)

**Fix** (validated in scratch copy):
`radial_areas = self._r_faces[:, None] * dz[None, :]`, and include
`AxisymmetricMesh` in the coordinate-integrated radial branch of both
`internal_face_conductance` and `boundary_face_conductance` (broadcast shape
`(-1,) + (1,)*(cv.ndim-1)` so it works for 2-D meshes).  With both changes the
existing radial-profile test becomes exact (3.9e-12 instead of 7.3e-02) and the
suite passes unchanged.

---

## 2. `advance()` theta scheme is only first order for time-dependent data (high)

`src/tat/models.py:626-629`:

```python
rhs = storage * old + source            # source(q) evaluated at t_{n+1}, weight 1
if theta < 1.0:
    rhs = rhs - (1.0 - theta) * (conduction @ old)   # K evaluated at t_{n+1} only
```

The proper theta scheme for `C dT/dt + K(t) T = q(t)` is

    (C/dt + θ·K^{n+1}) T^{n+1} = (C/dt − (1−θ)·K^n) T^n + θ·q^{n+1} + (1−θ)·q^n

but the code uses `K^{n+1}` in both the implicit and the explicit part and gives
`q^{n+1}` total weight 1.  The `advance` docstring acknowledges "boundary values are
evaluated at the end of its interval, which is the backward-Euler convention", yet
the same docstring, `theory.md` §3 and the user guide all promise that
`theta=0.5` is "Crank-Nicolson (second order)".  With time-dependent boundary data
it is not.

**Measured impact** — 1-D slab with ramped Dirichlet temperatures
(`300+10t` / `300+5t`), temporal refinement against a dt = 1e-4 reference of the
same semi-discrete system:

| steps | θ = 0.5 error | order | θ = 1 error | order |
|------:|--------------:|------:|------------:|------:|
| 40 | 1.01e-01 | — | 6.36e-02 | — |
| 80 | 5.06e-02 | **1.00** | 3.19e-02 | 1.00 |
| 160 | 2.52e-02 | **1.01** | 1.59e-02 | 1.01 |
| 320 | 1.25e-02 | **1.01** | 7.84e-03 | 1.02 |

Crank–Nicolson converges **exactly like backward Euler**.  (The NAFEMS T3 test in
`tests/verification/test_external_benchmarks.py` exercises this code path but uses
`dt = 0.01 s`, which hides the order reduction below the 0.2 % acceptance band.)

**Fix** (validated): evaluate boundary inputs and the source at both interval
ends and apply the θ weights.  Cost-neutral: the level-*n* assembly is carried
over from the previous step, so each step still performs exactly one new
assembly.  Verified with the same experiment: θ = 0.5 now converges at order
**2.00, 2.00, 2.00** with 500× smaller error at 320 steps, θ = 1 stays first
order, and the full suite still passes.

---

## 3. Two-point conductance on graded meshes ignores the `d_Pf / d_Nf` split (high)

`src/tat/fvm/face_flux.py:111-112`:

```python
d_pf = 0.5 * distance
d_fn = 0.5 * distance
```

`docs/theory.md` §2 promises `G_f = A_f / (d_Pf/k_P + d_Nf/k_N)` and the
`CartesianMesh` docstring promises "graded cells are handled exactly", but the
code splits the centre-to-centre distance equally — correct only on a uniformly
spaced mesh, and correct for constant `k` anywhere (the error cancels in
`d_Pf/k + d_Nf/k`).  As soon as `k_P ≠ k_N` — discontinuous materials, or *any*
`k(T)` problem on a graded mesh — the weighting is wrong.

**Measured impact** — 1-D graded mesh (2:1 stretch) with a material interface at
`x = 0.5`, `k = 1 | 10`, `T(0) = 400`, `T(1) = 300`; the discrete equations are
exact for this piecewise-linear solution:

| n | max error, current code | with exact `d_Pf`, `d_Nf` |
|--:|------------------------:|--------------------------:|
| 40 | 6.05e-01 K | 2.2e-12 K |

and the current code converges only at **first order** (1.18 → 0.06 K for
n = 20 → 320) instead of being exact.  The error grows with the conductivity
ratio and the grading ratio.  Contact resistance and periodic/boundary faces are
*not* affected (those already use per-side distances correctly).

**Fix** (validated): compute `d_Pf = x_face − x_P`, `d_Nf = x_N − x_face` from
`face_coordinates` and `cell_centers` in the non-radial branch (broadcast to the
face shape).  Uniform meshes are unchanged, the suite passes unchanged, and the
interface problem above becomes exact to machine precision.

---

## 4. Radiation fixed point does not solve the stated discrete balance (high)

`src/tat/boundary_conditions.py:206` evaluates
`h_rad = ε σ (T_inf² + T_s²)(T_inf + T_s)` at `T_s` = the adjacent **cell-centre**
temperature (the drivers pass `_boundary_face_temperatures(cv, field)`), then puts
`h_rad·A` in series with the conduction resistance.  The theory doc §6 states "The
linearised flux is exact at convergence" — it is not: at the fixed point the
radiative coefficient is evaluated at `T_cell`, while the series resistance
eliminates a *face* temperature `T_f ≠ T_cell` whenever the half-cell conduction
drop is non-negligible.  The converged answer therefore does not satisfy the
intended nonlinear boundary balance

    G_cond (T_cell − T_f) = ε σ (T_f⁴ − T_inf⁴),

and the discretisation error near a radiating surface is O(h) instead of O(h²).

**Measured impact** — steady 1-D slab, `k = 1`, `T(0) = 1000 K`, radiation
`ε = 0.9` to `T_inf = 300 K` on the other side.  The continuum solution is exactly
linear, so a consistent second-order scheme must reproduce it to machine
precision:

| n | max error, current code | with face-temperature linearisation |
|--:|------------------------:|-----------------------------------:|
| 20 | 3.67e+00 K | 5.6e-12 K |
| 40 | 1.87e+00 K | 1.0e-11 K |
| 160 | 4.75e-01 K | 3.5e-11 K |

**Fix** (validated): inside `Radiation.conductances`, take the supplied cell
temperature as `T_cell` and solve the local surface balance for `T_f` (vectorised
scalar Newton, 3–5 iterations), then evaluate `h_rad` at `T_f`.  The Picard outer
loop then converges to the exact discrete nonlinear balance.  The full suite
passes **except** `test_radiation_linearisation_at_a_surface`, which pins the old
formula explicitly (`h_rad` at the supplied `surface_temperature`); that test and
the "linearised about the surface temperature supplied" wording in the docs would
need updating together with the fix — after which the doc's "exact at
convergence" claim becomes true.

---

## 5. `advance()` operator-reuse cache is unsound (medium)

`src/tat/models.py:631-636` decides whether the LU factor can be reused from the
signature `(theta, storage[0], storage[-1], conduction.sum(), conduction.nnz)`.
A sum and an nnz count do not identify a matrix.

**Measured impact** — legal input: two `Convection` boundaries with
`h₁(t) = 10 + 5t` on one side and `h₂(t)` chosen (by inverting the series
conductance) so that `G₁ + G₂` is exactly constant.  `sum` and `nnz` never
change, the factor is never refreshed, and the result silently deviates from a
fresh-per-step reference by **1.1e-03 K** with no warning.

**Fix** (validated): compare the stored `conduction.data/indices/indptr` arrays
exactly (`np.array_equal`) and compare `storage` with `np.allclose(rtol=1e-12)`.
This also fixes finding #8.

---

## 6. Nonlinear drivers drop inputs (medium)

Verified failures on the current code:

* `advance()` with `k(T)` (or a `Radiation` boundary) and a callable
  `volumetric_heat_generation` raises `TypeError: float() argument … not
  'function'` — the Picard path passes the callable raw
  (`models.py:460`, and `:314`, `:393` in the steady/step paths) instead of
  evaluating `evaluate_source(..., time)` as the linear path does.  The natural
  combination "radiation + time-dependent source" is therefore unusable.
* `solve(..., t0=100.0)` silently ignores `t0` on the nonlinear path
  (`models.py:337`: `times = dt * np.arange(...)`, verified: times start at 0
  while the linear path honours `t0`).
* `advance()`'s Picard loop hard-codes `tolerance = 1e-8` and 100 iterations
  (`models.py:710,718`) — unlike `solve()` and `advance_adaptive()`, which accept
  `picard_tolerance` / `picard_max_iterations`.

## 7. No explicit-stability guard in `advance()` (medium)

`solve()` rejects `theta < 0.5` beyond the explicit limit with a clear
`ValueError` (`fvm/solver.py:255,309`).  `advance()` performs no such check:
`advance(np.linspace(0, 5e6, 6), 300.0, theta=0.0)` is **accepted** and returns
temperatures of order `2e34` (verified).  The one-pass diagonal check used by
`_check_theta_stability` could be applied per step (it is cheap).

---

## Efficiency findings (measured)

### 8. `advance()` re-factorises ~56 % of steps on `np.linspace` input

`storage = capacitance / dt` (`models.py:624`) enters the cache key, and
`np.linspace(0, 5, 501)` produces 11 bit-distinct `dt` values (last-ulp noise), so
the "reuse the factor while the operator is unchanged" behaviour advertised in the
docstring mostly fails: **281 LU factorisations for 500 steps of a constant
operator** (verified by instrumentation; `splu` = 0.97 s of 2.54 s in cProfile).
Additionally the residual computation (`models.py:671`) rebuilds
`θ·conduction + diags(storage)` every step even when the matrix already exists.

With the fix from #5 (exact data comparison + `np.allclose` on `storage`, plus
reusing the cached matrix for the residual): **1 LU factorisation instead of
281, 1.75 s → 0.58 s (3.0×)** on a 40×40 mesh, 500 steps — measured in the
scratch copy.

### 9. `_solve_iterative_steps` re-assembles the operator every step

`fvm/solver.py:584` calls the full `solve_transient_conduction` per step, which
re-validates all inputs and rebuilds every COO→CSR structure each time, although
the docstring claims "the matrix changes with the time step" — it does not, for
the documented constant-operator inputs.  cProfile on a 60×60 mesh, 50 CG steps:
**assembly = 0.115 s of 0.161 s total (71 %)**; on 200 steps the direct driver is
4.9× faster than CG (0.079 s vs 0.390 s) despite CG's weaker per-step cost.
Assembling the steady operator and the transient matrix once outside the loop
(and letting a user-supplied preconditioner be reused) removes most of that
overhead.  The same applies to the Picard drivers in `models.py`, which re-enter
`solve_transient_conduction_steps(n_steps=1)` — including full validation and
result allocation — for every sweep of every step.

### 10. Adaptive stepper factorises the BE system inside every Picard sweep

In `advance_adaptive`'s nonlinear branch (`models.py:917-961`) both the backward-
Euler and the Crank–Nicolson systems are assembled and `splu`-factorised on every
Picard iteration, although only `cn` drives convergence and `be` is needed once,
after convergence, for the error estimate.  Measured: **854 factorisations for 85
trial steps** (≈10 per step).  Hoisting the BE solve out of the Picard loop
halves the factorisations of the dominant cost.  In the linear branch, the two
`_step_assembly` calls per trial build identical operators whenever boundary data
are time-independent.  (Note: caching LU factors across steps by `dt` is *not* a
big win in general — measured 131 distinct accepted `dt` values in 131 steps —
but it would help `dt_max`-clamped runs.)

### 11. Iterative-solver callback doubles the SpMV count

`solvers/iterative.py:182-184` evaluates `‖rhs − A·iterate‖` inside the CG/MINRES/
BiCGSTAB callback to build `residual_history`.  For CG, SciPy's own cost is one
matvec per iteration; the callback adds a second full SpMV per iteration.
Measured on a 400×400 system: **47 matvecs through `solve_iterative` vs 23 for
raw SciPy CG** — exactly 2×.  Since the true final residual is already computed
separately, the per-iteration residual could be opt-in (or replaced by a cheap
counter callback), which would roughly halve the cost of every iterative solve.

### 12. Minor

* Every `assemble_*` function rebuilds
  `cell_ids = np.arange(np.prod(cv.shape)).reshape(cv.shape)`
  (`fvm/assembly.py`, four call sites); it depends only on `cv` and can be cached
  on `ControlVolume`.
* `_check_theta_stability` builds the entire sparse system just to read its
  diagonal; the diagonal is available directly from the conductance arrays
  (sum of face conductances + boundary terms) without any sparse assembly.
* The direct residual in `advance()` is computed unconditionally per step
  (`models.py:671`) while `solve()` made the same diagnostic opt-in
  (`check_residuals`) for the documented reason that an LU solve is exact —
  inconsistent cost policy between the two drivers.

---

## Documentation / wording inconsistencies found along the way

* `docs/USER_GUIDE.md:450` claims `ax.cell_volumes.sum() ≈ π (0.05²−0.01²)×0.2`
  while the code is per-radian (0.00024 vs the claimed 0.00151 — off by 2π).
* `docs/theory.md` §3 and the `advance()` docstring call θ = 0.5 "second order"
  without the "for constant data" caveat (see #2); `VERIFICATION.md`'s temporal
  study is correct as measured (lumped capacitance, constant boundary data) but
  does not cover the time-dependent-data path.
* `AdaptiveTimeSeriesResult` documents `|T_cn − T_be|` as "the local error
  estimate of the accepted Crank-Nicolson solution" — it is the (O(dt²))
  backward-Euler local error, which is conservative for CN (O(dt³)); the step
  controller itself is consistent, only the attribution is imprecise.

---

## What was checked and found solid

For balance, the following were reviewed in detail and are mathematically correct
as implemented (spot-verified numerically): the assembly sign conventions and
conservation property (constant temperature is in the null space of the conduction
operator), coordinate-integrated radial conductances for the cylindrical and
spherical meshes including graded radial meshes, periodic seam conductances and
fluxes (including the degenerate-axis guards), the `θ ≥ 0.5` unconditional
stability handling and the sufficiency argument behind the `θ < 0.5` diagonal
guard, the direct driver's single-factorisation design, the Krylov wrappers'
convergence accounting, the GCI/Richardson/Celik implementation, snapshot
selection and callback handling, and the validation discipline throughout
(finite/positivity/shape checks are consistently applied).
