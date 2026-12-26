# Verification

Numerical results are compared with closed-form solutions and with a
systematic refinement study. Everything below is produced by

```bash
PYTHONPATH=src python tests/verification/verification_report.py
```

## 1. Spatial refinement: 1D transient slab

Square-wave initial condition (T_i = 300 K), both faces held at T_b = 400 K,
k = 15 W/(m K), rho = 7800 kg/m^3, cp = 500 J/(kg K), theta = 0.5,
dt = 0.02 s, T = 20 s. Reference: Fourier series at the cell centres.

| nx | max error [K] | observed order |
|---|---|---|
| 10 | 4.870e+00 | - |
| 20 | 1.070e+00 | 2.19 |
| 40 | 2.644e-01 | 2.02 |
| 80 | 6.600e-02 | 2.00 |
| 160 | 1.648e-02 | 2.00 |
| 320 | 4.116e-03 | 2.00 |

Second-order spatial accuracy, as expected for a cell-centred finite-volume
discretisation with two-point face fluxes.

## 2. Temporal refinement: lumped capacitance

One cell, exact exponential solution, T = 1 s.

| dt [s] | theta = 1 (backward Euler) | order | theta = 0.5 (Crank-Nicolson) | order |
|---|---|---|---|---|
| 0.2 | 2.141e+00 | - | 5.082e-02 | - |
| 0.1 | 1.104e+00 | 0.95 | 1.268e-02 | 2.00 |
| 0.05 | 5.611e-01 | 0.98 | 3.170e-03 | 2.00 |
| 0.025 | 2.829e-01 | 0.99 | 7.923e-04 | 2.00 |
| 0.0125 | 1.420e-01 | 0.99 | 1.981e-04 | 2.00 |

First order for backward Euler, second order for Crank-Nicolson.

## 3. Other tests in the suite

- `tests/verification/test_analytical_transient.py`
  - 1D slab transient against the Fourier series (order > 1.9).
  - Steady radial conduction in a hollow cylinder against the logarithmic
    profile (relative error < 1 %).
  - Transient radial conduction in a sphere against the series solution
    (order > 1.9).
  - Energy conservation on a 2*pi-periodic cylindrical annulus.
- `tests/fvm/test_assembly.py`: steady 1D, cylindrical and spherical
  analytical checks, symmetry and conservation of the assembled operator.
- `tests/fvm/test_solver.py`: energy conservation for internal storage,
  boundary flux, volumetric generation and periodic connections.
- `examples/validation_plate_2d.py`: 2D transient plate against the double
  Fourier series. Running it gives a maximum absolute error of 2.4e-2 K at
  40x40 cells and t = 900 s.
- `examples/heisler_sphere_cooling.py`: transient cooling of a solid sphere
  against the Carslaw & Jaeger series (Bi = 0.1...infinity).  The sudden
  immersion is started with Rannacher smoothing
  (`advance(..., rannacher_steps=4)`): plain Crank-Nicolson on the same
  uniform grid rings tens of kelvin below the ambient temperature at
  Bi -> infinity, while the smoothed startup stays oscillation-free and
  keeps second-order convergence (max error 7.7e-2 K over Fo >= 0.01 at
  80 cells, observed order 1.96).  Regression tests for the option are in
  `tests/test_time_dependent.py`.

## 4. Time-dependent and steady verification (added in 0.2.0)

- `tests/test_time_dependent.py`:
  - `ConductionProblem.advance` with constant boundary data reproduces the
    fixed-step driver to machine precision.
  - A ramped boundary temperature converges monotonically with time-step
    refinement.
  - A time-dependent heat flux conserves the stored energy exactly
    (`dT = q A t / (rho cp V)`), and a time-dependent volumetric source
    matches the backward-Euler right-endpoint sum.
  - `solve_steady` matches the linear slab profile to 1e-10 K.
  - `AxisymmetricMesh` volume matches the analytic annulus; the radial
    face areas carry the axial cell width (`r_f dz` per radian).  The
    steady radial profile matches
    `T(r) = T_1 + (T_0 - T_1) ln(r/r_0)/ln(r_1/r_0)` to machine precision
    (the radial conductances are coordinate-integrated), and a coupled
    r-z problem with the harmonic solution `T = r^2 - 2 z^2` converges
    at second order (> 1.9).  (Before the radial-area fix of 0.3.1 the
    radial profile was reproduced only to 0.1 K and coupled r-z problems
    did not converge.)
- `tests/fvm/test_solver.py`:
  - Direct-driver diagnostic arrays are deterministic (regression for the
    uninitialised `iterations` / `converged` defect).
  - A `theta < 0.5` step above the explicit stability limit is rejected with
    a clear message; Crank-Nicolson is not rejected.

## 5. 0.3.0 verification (nonlinearity, radiation, adaptivity, GCI)

- `tests/test_nonlinear.py`:
  - Steady ``k(T) = 15 + 0.5 (T - 300)`` recovers the exact flux
    ``q'' = (1/L) * integral k dT = 40 000 W/m^2`` (rtol 1e-8).
  - A tabulated ``k(T)`` matches the same integral to 1e-6.
  - The transient ``k(T)`` path converges within each step and to the
    steady solution.
  - The linearised radiation conductance matches
    ``h_rad = eps sigma (T_inf^2 + T_face^2)(T_inf + T_face)`` evaluated at
    the true face temperature (obtained from the local surface balance
    between conduction and radiation), and the steady radiation/conduction
    balance closes to 1e-8.  A 1-D problem whose exact solution is linear
    is reproduced to machine precision on any mesh.  (Before the
    face-balance fix the linearisation used the cell-centre temperature
    and the balance closed only to 1e-3, with first-order convergence.)
- `tests/test_adaptive_stepping.py`:
  - Against the lumped-capacitance exact exponential the global error
    tracks ``rtol`` (2.8e-1 at 1e-2, 3.7e-2 at 1e-3, 3.8e-3 at 1e-4,
    3.9e-4 at 1e-5, in 9/19/54/169 steps respectively).
- `tests/test_gci.py`:
  - Observed order is exactly 2.0 for an ``h^2`` sequence, the Richardson
    extrapolation recovers the limit to 1e-12, and the GCI matches the
    Roache formula (safety 1.25).
- `tests/test_graded_mesh.py`:
  - A geometrically graded 1-D mesh converges to the Fourier-series slab
    solution at second order (> 1.9) and the steady operator has a constant
    null vector.
  - The two-point conductance splits the cell-centre-to-cell-centre
    distance at the actual face position: an interface problem with
    discontinuous `k` is reproduced to machine precision on a graded mesh,
    and `k(T)` recovers the exact steady flux (rtol 1e-8).  (Before this
    fix a graded mesh with `k_p != k_n` converged only at first order.)
- `tests/test_contact_resistance.py`:
  - A single mid-plane contact resistance gives the interface jump
    ``q'' (dx/k + R_c)`` (rtol 1e-6) with the far-field gradient
    ``-q''/k``.

## 6. External benchmarks (NAFEMS, added in 0.3.0)

The cases above compare the solver with solutions derived in this
repository. The two tests below are standard **NAFEMS** benchmarks with
reference values published by a third party (Cameron, Casey & Simpson,
*NAFEMS Benchmark Tests for Thermal Analysis*, 1986; P18 summary). They
are the cases commercial codes are verified against.

### 6.1 NAFEMS T3 — 1D transient conduction, sinusoidal boundary

Bar of length 0.1 m, k = 35 W/(m K), rho = 7200 kg/m^3,
cp = 440.5 J/(kg K); T(0, t) = 0, T(L, t) = 100 sin(pi t / 40) degC,
T(x, 0) = 0. Reference: **T = 36.6 degC at x = 0.08 m, t = 32 s**.

| nx | T at x = 0.08 m [degC] | error [K] | relative |
|---|---|---|---|
| 20 | 36.421 | -0.179 | 0.49 % |
| 40 | 36.556 | -0.044 | 0.12 % |
| 80 | 36.591 | -0.009 | 0.02 % |
| 160 | 36.600 | +0.000 | 0.00 % |

Crank-Nicolson, dt = 0.01 s. The published acceptance limit is 2 %; the
40-cell result is 0.12 %.  (These values were recomputed after the
theta-weighting fix in `advance()`; before it, the same run gave
36.423 / 36.558 / 36.593 / 36.602 with first-order-in-time treatment of
the boundary data — see section 8.)

### 6.2 NAFEMS T4 — 2D steady conduction with convection

Plate 0.6 m x 1.0 m, k = 52 W/(m K); bottom edge at 100 degC, left edge
insulated, top and right edges h = 750 W/(m^2 K) to 0 degC. Reference:
**T = 18.25 degC at (x, y) = (0.6, 0.2) m**.

| nx x ny | T at (0.6, 0.2) [degC] | error [K] | relative |
|---|---|---|---|
| 30 x 60 | 18.2780 | +0.0280 | 0.153 % |
| 60 x 120 | 18.2598 | +0.0098 | 0.054 % |
| 120 x 240 | 18.2553 | +0.0053 | 0.029 % |
| 240 x 480 | 18.2541 | +0.0041 | 0.023 % |

Both the direct-solver orderings (COLAMD and MMD_AT_PLUS_A) give the same
answer. See `tests/verification/test_external_benchmarks.py`.

### 6.3 Manufactured solutions

The analytical cases above are necessary but not sufficient: their exact
fields are linear or logarithmic, profiles for which a two-point flux is
exact by construction.  `tests/verification/test_manufactured_solutions.py`
closes that gap.  For each case an analytic field `T_m` is prescribed, the
source `q = rho cp dT_m/dt - div(k(T_m) grad T_m)` is derived analytically,
and boundary conditions satisfied by `T_m` are imposed — including a
convection coefficient and a radiation emissivity derived from the exact
surface balance, and a two-mode transient field that satisfies the nonlinear
radiation condition at every instant.  Errors are relative RMS values
normalised by the manufactured amplitude.

| Case | Refinement | Finest relative RMS error | Observed order |
|---|---|---|---|
| Cartesian 2D, steady `q(x, y)` | n = 8...128 | 2.51e-05 | 2.00 |
| Cartesian 2D, transient `q(x, y, t)`, spatial | n = 8...64, 800 CN steps | 1.07e-04 | 2.00 |
| Cartesian 2D, transient, temporal (CN) | 192², 12...96 steps | 5.16e-05 | 2.02 |
| Cartesian 2D, transient, temporal (BE) | 128², 30...240 steps | 1.17e-03 | 0.99 |
| Graded Cartesian 1D, steady | n = 10...160 | 5.32e-05 | 2.00 |
| Axisymmetric `k(T)`, steady | n = 8...64 | 1.13e-04 | 1.99 |
| Cylindrical radial `k(T)`, temporal (CN) | nr = 384, 30...240 steps | 1.15e-05 | 1.93 |
| Spherical convection, steady | nr = 10...160 | 2.33e-05 | 2.00 |
| Spherical convection, transient spatial | nr = 10...80, 600 CN steps | 1.03e-04 | 2.00 |
| Spherical convection, temporal (CN) | nr = 320, 20...160 steps | 4.99e-05 | 1.96 |
| Radiation, steady (eps = 0.0538 derived) | n = 10...160 | 3.13e-06 | 2.00 |
| Radiation, transient two-mode, temporal (CN) | n = 320, 30...240 steps | 9.95e-06 | 2.03 |

Together these exercise spatially varying sources, temperature-dependent
conductivity, convection and radiation on uniform, graded and curved meshes.
Run them with
`PYTHONPATH=src python -m pytest tests/verification/test_manufactured_solutions.py -q`.

### 6.4 Experimental validation: cooling mortar spheres

Exact-solution verification cannot expose a modelling error shared by
the solver and its reference solution.  `examples/mortar_sphere_validation.py`
therefore reproduces a published measurement: the cooling-phase core
temperatures of two spherical lime-mortar specimens (diameter 69 mm)
measured by Sammaritano et al. (*J. Phys.: Conf. Ser.* 3302, 012012
(2026), doi:10.1088/1742-6596/3302/1/012012).  The specimens were
equilibrated at 60 degC in a turbulent-flow oven and then cooled; the
centre temperature was recorded with a shielded Class 1 type-K
thermocouple (tolerance +/-1.5 degC).  The comparison uses the
core-temperature histories tabulated in Figure 3.1 of the paper
(specimens TS_OF, an organic-fibre mortar, and HS3, a bio-aggregate
mortar).

Geometry and material properties are taken from the paper unchanged:
radius 34.5 mm; densities 1650 kg/m3 (TS_OF) and 1480 kg/m3 (HS3) from
specimen mass (their Table 3.1); cp = 1000 J/(kg K), the EN ISO 10456
value the authors adopt; conductivities k = 0.5359 +/- 0.0008 W/(m K)
(TS_OF) and 0.7534 +/- 0.0015 W/(m K) (HS3) from the authors'
constant-k inverse fits (their Table 3.2).  The initial condition is
uniform at the first measured core temperature, the 60 degC plateau.

The paper does not tabulate the cooling-air history (its own fits
impose the measured surface temperature), so the cooling is modelled
with a convection condition (h, T_inf) and a start offset t_off
between the onset of cooling and the first published logger time.
These boundary quantities were identified by nonlinear least squares
against the published core temperatures, holding every material
property at its published value:

| Specimen | h [W/(m2 K)] | Bi | T_inf [degC] | t_off [s] |
|---|---|---|---|---|
| TS_OF | 40.4 | 2.60 | 27.5 | 140 |
| HS3 | 18.1 | 0.83 | 16.8 | 22 |

Results at production resolution (80 radial cells, Crank-Nicolson
with Rannacher startup; the refined rerun at 160 cells with dt/2
changes the sampled core temperatures by < 0.01 degC):

| Specimen | RMSE vs experiment [degC] | max error [degC] | RMSE vs authors' Fourier curve [degC] |
|---|---|---|---|
| TS_OF | 0.10 | 0.18 | 0.15 |
| HS3 | 0.47 | 0.78 | 0.47 |

Both specimens agree with the measurements to well within the
+/-1.5 degC sensor tolerance over a 33 K transient, with unstructured
residuals.  Scope: the conductivities originate from the authors'
inverse fit of the same experiment, so this case validates the
transient-conduction implementation against measurement (an
independent finite-volume discretisation against the authors'
finite-difference inverse analysis), not the property values
themselves; an independent-property validation would require
separately measured k, rho, cp (the authors plan guarded-hot-plate
cross-checks).  The published Figure 3.1 values are rounded to
0.1-0.5 degC, which accounts for much of the HS3 residual; the
identified h is an effective coefficient that also absorbs radiative
exchange (the library currently allows one boundary condition per
face).  Run it with
`PYTHONPATH=src MPLBACKEND=Agg python examples/mortar_sphere_validation.py`;
`tests/verification/test_experimental_validation.py` guards the
reproduction at coarse resolution.

### 6.5 Newton Jacobian, cp(T) enthalpy form, and the radiation area balance

The nonlinear drivers use Picard-primed Newton iteration with the analytic
Jacobian of the flux residual ``Phi(T) = K(T) T - q(T)`` (and of the mixed
form ``K(T) U - q(T)`` needed by the theta drivers whose explicit part
reuses the new-level operator).  Verified in
`tests/test_nonlinear_newton.py`:

- **Jacobian vs finite differences.**  ``J_Phi`` and ``J_mix`` applied to a
  random direction agree with central finite differences of the assembled
  residual to ~1e-8 relative (the finite-difference noise floor) on a 2-D
  periodic mesh with contact resistance, time-dependent Dirichlet and
  radiation data, and on a spherical mesh with radial integrated halves,
  convection and radiation.  With constant ``k`` the Jacobian reproduces
  the assembled operator ``K`` exactly.
- **Newton vs Picard.**  Steady and transient (backward Euler and
  Crank-Nicolson, through `solve`, `advance`, `advance_adaptive` and the
  Rannacher path) solutions with ``k(T)`` and radiation agree to ~1e-11 K
  at matched tolerance; the primed Newton iteration typically needs 2-4x
  fewer iterations (e.g. a ``k(T)`` varying 80x over the field: 16 vs 46
  iterations on the first backward-Euler step, where undamped Newton
  cycles and Picard priming carries it into the basin).
- **cp(T) enthalpy form.**  Tabulated enthalpy differences match
  high-accuracy quadrature of the interpolant to ~1e-8 relative (the
  tabulated integral is exact); callable ``cp(T)`` integrates by
  Gauss-Legendre quadrature to the same accuracy.  Newton and secant-Picard
  transient solutions agree to ~1e-12 K for tabulated and callable ``cp``,
  and a long backward-Euler run settles on the independently computed
  steady solution.

One defect this work exposed and fixed: the radiation surface balance
``G_c (T_cell - T_face) = eps sigma A (T_face^4 - T_inf^4)`` omitted the
face-area factor on the radiation term, mixing W/K with W/m^2.  The error
is invisible for unit-area faces (all 1-D tests) but corrupts the flux
otherwise — at ``A = 0.1 m^2`` the flux was 54.5 W against the correct
65.4 W.  A regression test now checks the flux at non-unit area against an
independent root-find of the balance; with the factor restored the flux
agrees to machine precision.

### 6.6 3-D scalability: AMG preconditioning and NAFEMS-type 3-D cases

Large 3-D systems are where the sparse direct solver stops being the
right default: its factorisation fill-in grows superlinearly, while
unpreconditioned CG iteration counts grow with refinement.  The toolkit
now offers an algebraic-multigrid preconditioner (PyAMG smoothed
aggregation, optional `tat[amg]` extra) through three equivalent
spellings - `make_amg_preconditioner(matrix)` passed as `M=`,
`make_preconditioner("amg", matrix)`, or the driver-level
`solver_options={"preconditioner": "amg"}` accepted by `solve`,
`advance`, `advance_adaptive` and `solve_steady`.  With a constant
operator (the usual transient case) the named preconditioner is built
once and reused by every step.

`examples/benchmark_iterative_scalability_3d.py` (results in
`results/benchmark_iterative_scalability_3d/`) runs a transient cube
(all faces at 400 K from a uniform 300 K, backward Euler, dt = 10 s,
30 steps) on 12^3 to 40^3 meshes against the separable triple-series
exact solution:

| mesh | direct | CG (iters/step) | GMRES+ILU (setup) | CG+AMG (iters/step) |
|---|---|---|---|---|
| 12^3 | 0.05 s | 20 | 10 (0.02 s) | 4 |
| 24^3 | 2.0 s | 39 | 20 (0.31 s) | 5 |
| 32^3 | 9.9 s | 52 | 25 (1.1 s) | 6 |
| 40^3 | 14.0 s | 65 | 35 (3.4 s) | 6 |

Direct-solver time is already overtaken at 24^3.  AMG-preconditioned CG
keeps a near-constant iteration count (4 to 6 per step over a 37x range
of unknowns) with a setup cost that stays at ~0.1 s, where ILU setup
grows 200-fold over the same range and unpreconditioned CG iterations
grow roughly linearly in the mesh parameter.  At these sizes plain CG
is still the fastest in wall-clock - the storage diagonal makes the
transient systems easy and a PyAMG V-cycle costs more than ~65 sparse
matvecs - but that advantage erodes with size and vanishes for the
harder steady systems (on a steady 3-D Poisson system CG's iteration
count grows from 15 to 31 as the mesh goes from 12^3 to 20^3 cells,
against AMG's flat 8 to 9).  Every solver's final field matches the
direct solution to below 1e-4 K and the analytical reference to the
same ~0.48 K (the backward-Euler temporal error, identical across
solvers).

Two constructed NAFEMS-type 3-D cases (`tests/verification/
test_external_benchmarks.py`) cover the 3-D assembly the same way T3/T4
cover 1-D/2-D: a steady cube with T4-style convection boundaries whose
exact solution is the 1-D linear profile (reproduced to ~1e-12 K), and
the transient heated cube above, whose centre temperature the
Crank-Nicolson + Rannacher solution matches to 0.05 K at 24^3 with the
exact cube symmetry preserved to round-off.

### 6.7 Three-grid GCI study on NAFEMS T4 (the toolkit's own GCI module)

`examples/gci_study_nafems_t4.py` runs the NAFEMS T4 case of section 6.2
on four systematically refined grids (r = 2) and analyses the surface
temperature at (0.6 m, 0.2 m) with `tat.gci.grid_convergence_index`
(safety factor 1.25).  Results are committed in
`results/gci_study_nafems_t4/` and pinned by
`tests/verification/test_gci_nafems_t4.py`.

| grid (cells) | dx [m] | QoI [degC] | error vs 18.25 [K] |
|---|---|---|---|
| 30 x 60 | 0.02 | 18.277951 | +0.027951 |
| 60 x 120 | 0.01 | 18.259849 | +0.009849 |
| 120 x 240 | 0.005 | 18.255282 | +0.005282 |
| 240 x 480 | 0.0025 | 18.254138 | +0.004138 |

| triple (fine-medium-coarse nx) | p | extrapolated [degC] | GCI_fine | GCI_medium | asymptotic ratio |
|---|---|---|---|---|---|
| 120-60-30 | 1.987 | 18.25374 | 0.0106 % | 0.0418 % | 0.9997 |
| 240-120-60 | 1.997 | 18.25376 | 0.0026 % | 0.0105 % | 0.9999 |

Both triples sit in the asymptotic range: the observed order matches
the formal second order of the scheme, and the asymptotic ratio is 1
to within 3e-4.  The two independent Richardson extrapolations agree
to 1.4e-5 K at a continuum estimate of 18.2538 degC, which differs from
the published NAFEMS value 18.25 degC by 0.004 K (0.02 %) - consistent
with the published value being quoted to three significant figures,
and two orders of magnitude tighter than the 1-2 % acceptance bands
used in section 6.2.  The fine-grid discretisation uncertainty at
240 x 480 is GCI_fine = 0.0026 %.

### 6.8 Application case: liquid-cooled electronics cold plate

`examples/electronics_cold_plate.py` models a 120 x 80 x 10 mm
aluminium 6061-T6 cold plate (k = 167 W/(m K), rho = 2700 kg/m^3,
cp = 896 J/(kg K) - Aluminum Association data via MatWeb) dissipating
two 30 mm x 30 mm power modules at 30 W/cm^2 each (270 W per module,
540 W total) into a water channel under the plate (uniform
h = 5000 W/(m^2 K) to 25 degC coolant at the bottom face, natural
convection h = 10 W/(m^2 K) on the sides, imposed flux on the top
face).  The modelling follows the standard pre-design treatment of
Dietl & Vasel (Modelica Conference 2008), who replace the devices by
heat dummies of known baseplate area over a conduction plate with
channel convection, and quote ~100 W/cm^2 as the achievable
baseplate-design cold-plate flux; water-channel coefficients are
typically several thousand W/(m^2 K), so all three data choices sit
inside published bands rather than at their extremes.  The quantity
of interest is the peak reconstructed interface temperature under
the modules.

Mesh convergence (refinement ratio 2; the finest grid uses the
PyAMG-preconditioned CG path of section 6.6):

| grid (cells) | unknowns | T_peak [degC] |
|---|---|---|
| 24 x 16 x 2 | 768 | 60.793 |
| 48 x 32 x 4 | 6,144 | 60.518 |
| 96 x 64 x 8 | 49,152 | 60.436 |
| 192 x 128 x 16 | 393,216 | 60.423 |

| triple | p | extrapolated [degC] | GCI_fine | GCI_medium | asymptotic ratio |
|---|---|---|---|---|---|
| 24-48-96 | 1.74 | 60.401 | 0.072 % | 0.241 % | 0.9986 |
| 48-96-192 | 2.62 | 60.420 | 0.005 % | 0.033 % | 0.9998 |

The coarse grid carries only two cells through the plate thickness
and is pre-asymptotic, which the first triple's order (1.74, below
the formal 2 near the footprint-edge flux discontinuity) reflects;
the finest triple overshoots in the other direction (2.62) as the
successive differences collapse.  The robust statement is the
agreement of the two independent extrapolations (60.401 vs
60.420 degC, 0.02 K apart) and a fine-grid uncertainty below 0.1 %.
Peak rise above coolant is 35.4 K at 540 W (0.066 K/W plate-level;
footprint-mean rise 30.1 K, i.e. 0.11 K/W per module).

Energy-balance closure: the independently reconstructed convective
outflow (bottom face 539.72 W, sides 0.28 W) matches the imposed
540.000 W to a relative error below 2e-13 on every grid and every
sensitivity run - the discrete global balance is satisfied to solver
precision, and 99.95 % of the heat leaves through the coolant face,
vs 0.05 % through the sides.

Sensitivity of T_peak on the 96 x 64 x 8 grid (rise above coolant in
parentheses):

| case | T_peak [degC] | change |
|---|---|---|
| base | 60.44 (35.44 K) | - |
| k -10 % | 62.72 | +2.29 K (+6.5 % of rise) |
| k +10 % | 58.53 | -1.91 K (-5.4 %) |
| h -20 % | 64.00 | +3.57 K (+10.1 %) |
| h +20 % | 57.93 | -2.50 K (-7.1 %) |
| power +10 % | 63.98 | +3.54 K (+10.0 %, exact) |

Channel-convection uncertainty dominates junction-temperature
uncertainty, as it should: the design margin belongs on the coolant
side, not on plate conductivity.  The +10 % power case grows the rise
by exactly 10.0 %, as it must in a linear problem - a useful
end-to-end linearity check on the assembly.  Deliberate
simplifications, stated for the record: uniform imposed footprint
flux (no device-internal spreading or TIM resistance), uniform h
(no streamwise coolant heating or channel layout), exposed top face
insulated, steady state.  Tests:
`tests/verification/test_electronics_cold_plate.py`.

### 6.9 Adaptive-stepping estimator analysis (BE-CN indicator)

`advance_adaptive` controls the step with ``D = |T_cn - T_be|``.
`examples/adaptive_estimator_study.py` (tests:
`tests/verification/test_adaptive_estimator.py`) benchmarks that
indicator against step doubling and an embedded Dormand-Prince RK45
pair on a smooth two-mode slab problem, using one-step errors from
semi-discrete exact states (matrix exponential), so spatial error
cannot contaminate the temporal comparison:

| dt [s] | true BE err [K] | D / true BE | D / true CN | step-doubling effectivity | RK45 effectivity (vs RK4) |
|---|---|---|---|---|---|
| 1 | 8.0e-3 | 1.006 | 176 | 1.000 | 0.94 |
| 2 | 3.0e-2 | 1.012 | 87 | 1.001 | 0.89 |
| 5 | 1.6e-1 | 1.031 | 34 | 1.004 | 0.81 |
| 10 | 5.1e-1 | 1.067 | 16 | 1.016 | 0.78 |
| 20 | 1.3 | 1.15 | 7.5 | 1.06 | 0.84 |
| 40 | 2.6 | 1.37 | 3.7 | 1.24 | 0.91 |
| 80 | 3.6 | 1.87 | 2.1 | 2.11 | 0.95 |

Consistent with the expansions in `docs/theory.md` section 7, ``D``
measures the backward-Euler local error (effectivity 1.01-1.07 at
resolved steps) and bounds the accepted Crank-Nicolson error from
above by a margin growing like ``1/(lambda dt)`` as dt decreases.
Step doubling and the embedded RK45 estimate are sharper (effectivity
~1 for their target solutions), degrading only once dt no longer
resolves the faster mode (dt = 80 s: step-doubling effectivity 2.1).
The indicator is therefore documented, honestly, as a heuristic
controller: conservative for Crank-Nicolson on resolved spectra, not
a proven bound in general, in exchange for costing one extra
backward-Euler solve per trial step reusing the assembled operator.

Tolerance tracking (global max error at t = 300 s vs the semi-discrete
exact solution; ``atol = 1e-10``):

| rtol | steps | global error [K] | ratio per decade |
|---|---|---|---|
| 1e-2 | 8 | 1.19e-1 | - |
| 1e-3 | 17 | 2.03e-2 | 0.17 |
| 1e-4 | 50 | 2.25e-3 | 0.111 |
| 1e-5 | 157 | 2.33e-4 | 0.104 |
| 1e-6 | 494 | 2.33e-5 | 0.100 |

After the first (under-resolved) decade the global error decreases in
direct proportion to the requested tolerance (ratio 0.10 per decade),
i.e. ``rtol`` is a dependable *relative* accuracy dial even though
``D`` is not a bound: tightening rtol by 10x tightens the delivered
global error by ~10x.  Against the PDE exact solution the error
floors at the 80-cell spatial error (~2e-3 K), as it must.

### 6.10 Manufactured solutions on a 3-D Cartesian cube

The MMS suite (`tests/verification/test_manufactured_solutions.py`)
includes the unit cube with `T_m = 300 + 25 sin(pi x) sin(pi y) sin(pi z)`
(steady) and the same field modulated by `1 + 0.3 sin(omega t)`
(transient), sources derived from `-k laplacian(T_m) = q` (3-D
eigenvalue `3 pi^2`).  Relative RMS errors (normalised by the 25 K
amplitude):

Steady spatial order (`k = 10`, Dirichlet faces):

| n | 6 | 12 | 24 |
|---|---|---|---|
| rel. RMS | 8.19e-3 | 2.03e-3 | 5.05e-4 |

Observed order 2.01.  Transient spatial order (Crank-Nicolson, 200
steps, omega = 1.5): 8.66e-3, 2.14e-3, 5.34e-4 - order 2.01.

Temporal order on a fixed 28^3 mesh (spatial floor ~4e-4 relative;
omega = 16 keeps the temporal errors above it).  Crank-Nicolson,
trajectory error, steps 8/16/32/64: 4.39e-2, 7.88e-3, 1.76e-3,
5.74e-4 - observed order 2.09.  Backward Euler, final-time error,
steps 20/40/80/160: 2.38e-2, 1.36e-2, 7.35e-3, 3.93e-3 - observed
order 0.87 (interval orders 0.81/0.88/0.90): at 3-D-affordable
resolutions the coarsest backward-Euler steps are still
pre-asymptotic, which the test asserts as a wider first-order band
(0.8-1.15) rather than the tighter 2-D criterion.

### 6.11 Experimental validation: wind-tunnel rod heating

`examples/validation_rod_wind_tunnel.py` predicts the axial
excess-temperature histories of an aluminium rod (diameter 3.175 mm,
length 150 mm) heated at one end in a 5 m/s wind-tunnel crossflow,
from the public dataset of Tomanek & Stutts (Mendeley Data,
doi:10.17632/sbcf36976g.1, CC-BY 4.0; related paper
doi:10.1016/j.applthermaleng.2020.116362).  Six thermocouples sit at
0-50 mm from the heated face (10 mm spacing); the two runs used here
(`50al1`, `100al1`, ~35 K and ~82 K rises, 0.2 s sampling) reach
steady state within the ~300 s records.  Unlike section 6.4, **no
parameter is fitted to the compared histories**:

- density (2767.99 kg/m3) and specific heat (896 J/kg K) are the
  published measured values;
- conductivity is the handbook 6061-T6 value (167 W/(m K); its cp
  matches the published 896) with an uncertainty band
  [130, 237] W/(m K) spanning commercial aluminium alloys, because
  the rod stock grade is not reported;
- the lateral crossflow loss enters as the fin sink -(4h/D)*theta
  with h = 133.3 W/(m2 K) from the Churchill-Bernstein correlation
  (air at 300 K), banded x[0.85, 1.20]; in the toolkit the sink is a
  volumetric source lagged one time level (refined rerun changes
  TC2-TC6 by at most 0.07 degC);
- the hot-end temperature is the measured TC1 history itself
  (1 s moving average) imposed as a Dirichlet condition, the tip is
  adiabatic, and the initial excess temperature is zero.

TC2-TC6 are therefore predictions.  Nominal RMSE by station:

| run | TC2 | TC3 | TC4 | TC5 | TC6 | envelope coverage (min) |
|---|---|---|---|---|---|---|
| 50al1 | 0.15 | 0.82 | 0.88 | 0.82 | 1.42 | 95.9 % |
| 100al1 | 0.20 | 1.51 | 1.65 | 1.44 | 2.90 | 96.5 % |

The a-priori band (k x h corners) contains at least 96% of the
measured points at every station.  Scope: TC1 is an imposed measured
input (the same device as the measured-surface conditions of
section 6.4), so TC1 agreement is by construction; repeat runs at the
100-class condition in the dataset agree within ~0.5 degC.  The
dataset authors' inverse-fit estimates for these runs
(k = 146.5/148.7 W/(m K), h = 141.5/139.0 W/(m2 K)) lie inside the
band and fit slightly better, as expected for parameters fitted to
the same histories; the dominant predictive uncertainty is the
unreported alloy grade entering through k.  Run it with
`PYTHONPATH=src MPLBACKEND=Agg python examples/validation_rod_wind_tunnel.py`;
`tests/verification/test_experimental_validation_rod.py` guards the
reproduction at coarse resolution.

### 6.12 Head-to-head benchmark against FiPy

`examples/benchmark_fipy_comparison.py` solves three problems with
independent exact solutions using this toolkit and FiPy 4.0.3 on
identical grids (N = 10-160 cells), reporting L2 error at cell
centres and wall time: (P1) transient linear conduction (Fourier
series), (P2) steady k(T) = k0 (1 + beta (T - T0)) (Kirchhoff
transform), (P3) steady conduction with a radiating face (analytic
flux balance).  Configuration notes, because they matter more than
the raw numbers: FiPy's standard transient mode is backward Euler,
so the toolkit is reported both as BE and as CN (theta = 0.5 with
Rannacher startup); all FiPy solves use its direct LU solver,
matching the toolkit's direct sparse solves — with FiPy's default
iterative solver at default tolerance the P2/P3 errors stagnate far
above discretisation error (verified by switching solvers), which
would have measured solver tolerance rather than the discretisation.

Findings (full tables and timings in
`results/benchmark_fipy_comparison/report.txt`):

- P1: with BE on both sides the errors agree to all printed digits
  at every grid (identical finite-volume discretisation — a mutual
  cross-code check).  The toolkit's CN configuration keeps observed
  order 2.00 down to 8.4e-6 at N = 160, while BE (either code) bends
  to an apparent order 0.56 at the finest grid as the temporal-error
  floor (5.3e-5) dominates.  For the fixed 2000-step runs the
  toolkit took ~0.55 s against FiPy's ~12 s (per-step equation
  assembly overhead in this FiPy version/configuration; indicative
  only, single machine).
- P2: both codes are second order (observed 2.00 toolkit, 1.99
  FiPy); finest-grid errors 7.7e-4 K (toolkit, native
  CallableProperty + Newton) vs 8.8e-4 K (FiPy coefficient-update
  sweeps).
- P3: the exact profile is linear and both codes reproduce it to
  ~1e-11 K; the toolkit applies radiation implicitly at the face,
  FiPy via an iterated face-gradient constraint.

Scope: one-dimensional problems only; timings are environment-bound
(the report embeds the environment).  The comparison establishes
discretisation equivalence where schemes match, and quantifies the
toolkit's measured advantages where they do not (time accuracy,
built-in nonlinear/radiation handling, transient throughput).
`tests/benchmarks/test_fipy_comparison.py` guards a coarse subset
when FiPy is installed (skipped in CI).

### 6.13 Application study: cold-plate flow sweep and duty cycling

`examples/cold_plate_parametric_study.py` extends section 6.8 from a
single design point into the questions a designer asks.  The flat
h = 5000 W/(m2 K) is replaced by a channel correlation for an assumed
wide-shallow water channel under the plate (80 mm wide x 4 mm high,
Dh = 7.62 mm, 25 degC properties): laminar constant-flux Nu = 5.38
below Re = 2300, Gnielinski above Re = 3000 (linear blend between),
with the streamwise bulk-temperature rise P/(mdot cp) applied to the
convection-boundary temperature.  Production resolution is the
48 x 32 x 4 grid validated in section 6.8; transients use backward
Euler at dt = 0.25 s so duty switches land on step boundaries.

Steady sweep at 540 W:

| flow [L/min] | Re | Nu | h [W/(m2 K)] | bulk rise [K] | T_peak [degC] |
|---|---|---|---|---|---|
| 1 | 445 | 5.4 | 429 | 7.77 | 189.09 |
| 2 | 889 | 5.4 | 429 | 3.89 | 187.03 |
| 4 | 1778 | 5.4 | 429 | 1.94 | 185.99 |
| 8 | 3556 | 26.4 | 2107 | 0.97 | 79.23 |
| 16 | 7113 | 54.8 | 4368 | 0.49 | 62.91 |

The correlation reaches the section 6.8 value h = 5000 at about
18 L/min in this channel.  Uncertainty at 8 L/min: k +/-10% moves
the peak by +2.68/-2.23 K, h -/+25% by +9.57/-5.94 K (film-dominated,
asymmetric), worst corner +12.38 K (91.60 degC).  Duty-cycle
transients at 8 L/min (600 s): the continuous step settles exactly
on the steady value (79.23 degC, an internal check); 50% cycling at
20 s period swings 35.09 K with peak 69.72 degC and mean 52.32 degC
(the half-power steady value, as linearity requires), at 120 s
period it swings 53.20 K peaking at 78.74 degC, and the worst
uncertainty corner under the fast cycle peaks at 77.36 degC.
Design reading: in this channel sizing the laminar regime cannot
remove 540 W at any acceptable temperature (peak > 185 degC); the
first turbulent point brings the peak to ~79 degC, beyond which
returns diminish (h ~ flow^0.8, bulk rise ~ 1/flow); fast duty
cycling is filtered by the plate capacitance (peak below the
continuous peak), slow cycling is not, so interface sizing must
use the cycle peak, not the mean.  Scope: uniform-h film model in
the Dietl & Vasel pre-design treatment, assumed channel geometry,
bulk rise evaluated at cycle-mean power for duty cases; no
maldistribution, two-phase or flow coupling.  Run it with
`PYTHONPATH=src MPLBACKEND=Agg python examples/cold_plate_parametric_study.py`;
`tests/verification/test_cold_plate_parametric.py` guards the
orderings at coarse resolution.


Uncertainty budget at the 8 L/min design point (nominal steady peak
79.23 degC; effects on the peak interface temperature):

| Source | Assessment | Effect |
|---|---|---|
| Spatial discretisation | Three-grid GCI on this plate geometry (section 6.8): GCI_fine 0.072% on the 24-48-96 triple, 0.005% on the finest triple | ~0.03 K |
| Temporal discretisation | Duty-cycle (20 s) peak at dt = 0.5/0.25/0.125 s: 69.62/69.72/69.77 degC, i.e. first-order (backward Euler) with ~0.05 K error at the production dt = 0.25 s | ~0.05 K |
| Linear solver | Direct LU at production settings (factorisation-exact; residual diagnostic available via `check_residuals`) | negligible |
| Conductivity | k -/+10% (alloy/handbook spread) | +2.68 / -2.23 K |
| Film coefficient | h -/+25% (correlation and channel-assumption uncertainty) | +9.57 / -5.94 K |
| Contact resistance | Not modelled: a perfect module-to-plate bond is assumed. At the 3e5 W/m2 module flux each 1e-5 m2 K/W of interface resistance adds 3 K directly, so this excluded term can dominate the budget and needs thermal-interface-material data to bound | excluded |
| Measurement | Not applicable (simulation study); sensor uncertainties belong to the section 6.4/6.11 validations | n/a |

Combination: numerical terms (~0.06 K combined) are negligible next
to the input terms.  The adverse corner (k -10% with h -25%) was
recomputed directly at +12.38 K; treating the two inputs as
independent (handbook conductivity versus correlation film
coefficient) their adverse one-sided terms combine root-sum-square
to 9.9 K.  The corner value is retained as the conservative design
bound.  The budget is film-coefficient-dominated, which is the
quantitative version of the design reading above: at this operating
point, money spent characterising the channel flow buys more
certainty than mesh refinement.

### 6.14 Interface benchmark: discontinuous k, contact resistance, graded mesh

`examples/interface_contact_benchmark.py` exercises three features
at once against an exact resistance-network reference: a composite
slab (k = 180 W/(m K) for x < 0.04 m, 50 W/(m K) beyond; ends held
at 450/300 K), an area-specific contact resistance
R = 2e-4 m2 K/W applied at the interface face only, and a mesh
graded towards the interface (8 geometric cells on the left,
12 on the right, changing every cell width while keeping a face
exactly at x = 0.04 m).  The exact steady profile is piecewise
linear with flux q = 92.5 kW/m2 and an 18.49 K jump across the
contact.  Maximum cell-centre errors:

| mesh | R_contact [m2 K/W] | max error [K] |
|---|---|---|
| uniform (20 cells) | 0 | 6.8e-13 |
| uniform | 2e-4 | 6.8e-13 |
| graded (8+12) | 0 | 2.2e-12 |
| graded | 2e-4 | 1.1e-12 |

The finite-volume operator is the exact resistance network for
this steady one-dimensional problem once interfaces are
mesh-aligned, so solver-precision errors are expected; the case
guards the *composition* (discontinuous cell conductivity,
localised contact array, graded face positions) rather than the
individual features, which have their own unit checks.  It is an
exact-solution benchmark, not published experimental data (see
section 7).  Run it with
`PYTHONPATH=src python examples/interface_contact_benchmark.py`;
`tests/verification/test_interface_contact_benchmark.py` guards
all four combinations.

## 7. What is not covered

- No Jacobian-free Newton-Krylov path: duck-typed boundary conditions with
  a ``conductances`` method (whose temperature dependence is unknown) use
  the Picard iteration; the analytic Jacobian covers the built-in
  conditions and ``flux_field``-only customs.
- No view-factor/enclosure radiation.
- No benchmark with a contact resistance or graded mesh against
  published experimental data.  The combination is checked against
  an exact resistance-network solution (section 6.14); published
  interface-resistance measurements are the remaining gap.
- No temperature-dependent-density case: the transient drivers reject a
  property-object `density` by design (the enthalpy form needs a constant
  density; `docs/theory.md` §8), so there is nothing to verify there.
- No unstructured-mesh case: the discretisation is structured
  tensor-product by construction (USER_GUIDE §20).
- No rigorous local-error bound for the adaptive BE-CN indicator: it is
  a heuristic controller, conservative for Crank-Nicolson on resolved
  spectra and empirically proportional in ``rtol``, but unproven as a
  bound in general (section 6.9).

## 8. 0.3.1 corrections to the discretisation

Four defects found in a source review (see `REVIEW.md`) changed computed
results and are covered by regression tests added with the fixes:

- **Axisymmetric radial geometry.** The radial face areas of
  `AxisymmetricMesh` were missing the axial cell width (`r_f` instead of
  `r_f dz` per radian), so radial conductances, boundary fluxes and heat
  balances were wrong by `1/dz`; coupled r-z problems did not converge.
  The radial direction now also uses the coordinate-integrated
  (logarithmic) resistance, internally and at boundaries: the steady
  radial profile is now exact to machine precision, and the coupled
  harmonic problem `T = r^2 - 2 z^2` converges at second order (> 1.9).
- **Graded-mesh two-point conductance.** The face resistance split the
  centre-to-centre distance halfway instead of at the face position, so
  graded meshes with `k_p != k_n` (including every `k(T)` problem on a
  graded mesh) converged only at first order instead of being exact.  The
  split now uses the actual face-to-centre distances; uniform meshes are
  unaffected.
- **Theta scheme in `advance()`.** Boundary data and the source entered at
  the end of each interval with total weight 1, so `theta = 0.5` was only
  first order for time-dependent data.  The scheme now weights the
  operator and source between both ends of the interval; measured
  temporal order with ramped Dirichlet data is 2.00 (linear and Picard
  paths).  Constant-data results are unchanged.
- **Radiation surface balance.** `h_rad` was evaluated at the adjacent
  cell-centre temperature rather than the face temperature, so the fixed
  point did not satisfy the stated balance and converged at first order
  near a radiating surface.  The local conduction-radiation balance is
  now solved for the face temperature first; the linear-profile test case
  is exact to machine precision.

Alongside these, `advance()` gained the explicit-stability guard for
`theta < 0.5`, exact operator comparison before reusing an LU factor (the
old sum/nnz signature could silently reuse a stale factor), and a factor
cache that survives the floating-point noise in `np.linspace` step sizes
(281 -> 1 factorisations for 500 steps of a constant operator, 1.76 s ->
0.56 s on a 40x40 mesh).


## 9. 0.3.2 efficiency and consistency improvements

The remaining efficiency findings of the source-code review were
implemented. None of them changes a computed solution; where a diagnostic
default changed it is listed explicitly. Measured on the development
machine (Python 3.11, NumPy 2.4, SciPy 1.17):

| Finding | Before | After | Notes |
|---|---|---|---|
| #9 iterative multi-step driver re-assembled the operator every step | 50 full assemblies for a 50-step CG run (60x60); 0.100 s | 1 assembly; 0.023 s | bit-identical temperatures; 4.3x |
| #9 Picard path of solve() re-entered `solve_transient_conduction_steps(n_steps=1)` per sweep | 463 driver entries for a 100-step k(T) run | 0 | bit-identical temperatures; guard and error messages preserved |
| #10 adaptive stepper factorised backward Euler inside every Picard sweep | 10818 splu calls, 21.7 s (nonlinear run, 1381 steps) | 6794 calls, 14.1 s | final temperature moves within the Picard tolerance (~4e-12 K here); same accepted steps in the measured run |
| #10 adaptive linear branch assembled twice per trial with constant data | ~1470 assemblies, 1.31 s (734 steps) | 1 assembly, 0.47 s | bit-identical results; 2.8x |
| #11 iterative-solver callback doubled the SpMV count | CG on 400x400: 2317 matvecs, 2.67 s | 1159 matvecs, 1.67 s | same solution and iteration count; raw SciPy CG uses 1158 |
| #12b explicit-stability guard assembled the sparse system for its diagonal | 2 assemblies per theta < 0.5 run | 1 | identical guard message and limit |
| #12c `advance()` computed the direct residual unconditionally | finite residual arrays, one extra SpMV per step | NaN by default, `check_residuals=True` restores it | temperatures bit-identical either way; the iterative path reports the true residual as before |
| #12a cell index array rebuilt in every assembly call | rebuilt per call | cached on `ControlVolume` | no measurable timing change at 30^3 (cleanliness) |

Default-behaviour change: `advance()` with the direct solver now returns
NaN `residual_norms` / `relative_residuals` unless `check_residuals=True`,
matching the documented policy of `solve()`
(`solve_transient_conduction_steps`).  Callers that read the residual
arrays after `advance()` must pass `check_residuals=True`.
