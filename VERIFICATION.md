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
- `examples/benchmark_plate_2d.py`: 2D transient plate against the double
  Fourier series. Running it gives a maximum absolute error of 2.4e-2 K at
  40x40 cells and t = 900 s.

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
  - `AxisymmetricMesh` volume matches the analytic annulus and the steady
    radial profile matches `T(r) = T_1 + (T_0 - T_1) ln(r/r_0)/ln(r_1/r_0)`
    to 0.1 K at 40 radial cells (second-order convergence measured:
    errors 1.00, 0.279, 0.0736, 0.0189, 0.00479 for nr = 10..160).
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
    ``h_rad = eps sigma (T_inf^2 + T_s^2)(T_inf + T_s)``, and the steady
    radiation/conduction balance closes to 1e-3.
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
| 20 | 36.423 | -0.177 | 0.48 % |
| 40 | 36.558 | -0.042 | 0.11 % |
| 80 | 36.593 | -0.007 | 0.02 % |
| 160 | 36.602 | +0.002 | 0.01 % |

Crank-Nicolson, dt = 0.01 s. The published acceptance limit is 2 %; the
40-cell result is 0.11 %.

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

## 7. What is not covered

- No manufactured-solution test for spatially varying sources.
- No enthalpy-form (``cp(T)``) nonlinear solve and no Newton Jacobian.
- No view-factor/enclosure radiation.
- No benchmark with a contact resistance or graded mesh against a
  published reference (those are checked against internal exact solutions).
