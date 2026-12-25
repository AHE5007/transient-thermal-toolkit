# Numerical method

## 1. Domain and mesh

The domain is a structured orthogonal grid in Cartesian, cylindrical
(r, theta, z) or spherical (r, theta, phi) coordinates. Every cell is a
rectangular box in its coordinate system; the mesh stores cell volumes,
face areas, face centre distances and the coordinate of every face. Cell
centres are coordinate midpoints.

## 2. Finite-volume discretisation

Integrating rho cp dT/dt = div(k grad T) + q over cell P and applying the
divergence theorem gives

    rho_P cp_P V_P dT_P/dt = sum_f G_f (T_N - T_P) + q_P V_P + boundary terms

with G_f the conductance of face f, the reciprocal of the thermal
resistance between the two cell centres. For an internal face

    G_f = A_f / (d_Pf / k_P + d_Nf / k_N)

which in a uniform mesh reduces to k A_f / dx. The distances d_Pf and d_Nf
are the actual distances from the face to each of the two cell centres, so on
a graded mesh the resistance splits at the face position rather than halfway
between the centres.

In the radial direction of a cylinder, an axisymmetric (r, z) mesh or a sphere the
resistance is integrated analytically between the cell centres, because the
area varies with r:

- cylinder / axisymmetric: R = r_f ln(r_f / r_P) / (k A_f)
- sphere:   R = r_f^2 (1 / r_P - 1 / r_f) / (k A_f)

The axisymmetric mesh stores its geometry per radian; the full 2*pi factor
cancels in every conductance and in the cell balance.

At a boundary face the neighbouring state is either a prescribed
temperature, in which case the same conductance multiplies (T_b - T_P), or a
prescribed heat flux, which enters the right-hand side as q A_f.

A face group (an entire set of faces of one axis, one side) is used
everywhere with the layout of the mesh with the group's own axis kept as a
length-1 slice — internal groups carry `n - 1` on that axis.  Geometry
(`face_areas`, `face_distances`), conductances, heat rates and
boundary-condition fields all use that one layout, so a value can never be
attached to the wrong cell of a mesh whose other axes have one cell.
Every condition is rejected on a zero-area face (the axis of a solid body,
a pole): such a face carries no heat flow, and a silent no-op there would be
a wrong answer in every direction.

## 3. Time integration

The semi-discrete system is written C dT/dt + K T = b, where K is the
steady conduction operator and b holds the sources and boundary data.
A theta scheme weights both between the old and the new time level:

    (C/dt + theta K_new) T_new
        = C/dt T_old - (1 - theta) K_old T_old + theta b_new + (1 - theta) b_old

- theta = 1 is backward Euler: first order, unconditionally stable; the
  data enter at the end of the interval.
- theta = 0.5 is Crank-Nicolson: second order — including when the
  boundary data or the source vary in time — unconditionally stable, but
  it can oscillate when a boundary temperature jumps abruptly.
- theta = 0 is forward Euler: explicit and conditionally stable; a step
  beyond the explicit stability limit is rejected with an error.

For constant data the matrix does not depend on the time level, so the
multi-step driver factorises it once and reuses the LU factors. For a
run with time-varying input, call `solve_transient_conduction` per step,
or use `ConductionProblem.advance(times, ...)`, which re-evaluates the
boundary data and the source at every time level, accepts a variable
step size, and still reuses the LU factor whenever the operator is
unchanged (for example a time-varying ambient temperature or heat
flux).

## 4. Linear solvers

The default is a sparse direct factorisation. The iterative solvers wrap
SciPy's CG, MINRES, GMRES and BiCGSTAB. The assembled conduction matrix is
symmetric positive definite once every connected component has a
Dirichlet or Robin boundary condition, so CG is the natural iterative
choice; MINRES is the alternative for symmetric systems that are not
definite. Every iterative result carries `converged`, `iterations` and the
true residual norm.

For large 3-D systems an algebraic-multigrid preconditioner is
available through the optional PyAMG dependency (`tat[amg]`):
smoothed-aggregation AMG applied as one V-cycle.  It is selected by
name in the driver options, e.g.
`solver_options={"preconditioner": "amg"}` (equivalently
`"jacobi"` or `"ilu"`), or built directly with
`tat.solvers.make_amg_preconditioner`.  AMG is designed for the
elliptic M-matrices of conduction systems: its Krylov iteration
count stays essentially constant under mesh refinement (4-6 per step
from 12^3 to 40^3 cells in the 3-D benchmark, against 20-65 for
unpreconditioned CG), and its setup cost is small and nearly
mesh-independent where ILU setup grows rapidly.  With a constant
operator the hierarchy is built once and reused by every time step.

## 5. Boundary conditions

`tat.boundary_conditions` builds the conductance and temperature
dictionaries the assembly expects:

- `PrescribedTemperature` uses the conduction conductance to the face.
- `Convection` combines the conduction resistance and the film resistance
  h A in series.
- `HeatFlux` enters the right-hand side directly.
- `Insulated` contributes nothing.

Any boundary value (temperature, ambient temperature, `h`, heat flux) may
be a scalar, a face-shaped array, or a callable `f(t)`. Dispatch is
duck-typed: an object exposing `axis`, `side` and the relevant methods is
accepted without changing the library.

## 6. Nonlinear conductivity and radiation

A temperature-dependent conductivity ``k(T)`` makes the steady balance
nonlinear.  The drivers solve it with Picard (fixed-point) iteration —
with the temperature iterate ``T^(m)``, the conductances are evaluated at
``T^(m)``, the linear system is solved for ``T^(m+1)`` — accelerated by
default with Newton iteration on the flux residual
``Phi(T) = K(T) T - q(T)``: a few Picard sweeps prime the guess into
Newton's basin (undamped Newton can cycle on strongly nonlinear steps),
then damped Newton steps with the analytic Jacobian finish quadratically.
The Jacobian follows from the two-half resistance form
``G = 1 / (a_p/k_p + a_n/k_n + R_c)`` of every face, giving
``dG/dT_p = G^2 a_p (dk_p/dT_p) / k_p^2`` with geometry-only coefficients
``a_p, a_n`` (coordinate-integrated in radial directions); boundary faces
contribute diagonal terms, radiation differentiated through its local
surface balance.  The loop stops when
``max |T^(m+1) - T^(m)| <= picard_tolerance``;
``nonlinear_solver="picard"`` forces the fixed-point iteration, and a
failed Newton phase falls back to Picard under ``"auto"``.  The same
iteration is applied per time step for the transient problem, including in
the adaptive stepper (``advance_adaptive``); the conductivity and the
linearised surface temperature are refreshed on every trial step.  The
nonlinearity enters only through the face conductances (and the storage
term below), so the linear operator is reassembled each iteration but
nothing else in the finite-volume discretisation changes.

A temperature-dependent specific heat enters the storage term in enthalpy
form, ``rho (H(T_new) - H(T_old)) / dt`` with ``dH/dT = cp(T)`` — exact
for constant and tabulated ``cp``, Gauss-Legendre quadrature for
callables.  The Newton Jacobian diagonal is ``rho cp(T_new) / dt`` and the
Picard fallback uses the secant heat capacity
``(H(guess) - H(old)) / (guess - old)``.  The density must stay constant:
with ``rho(T)`` the product ``rho(T) H(T)`` would depend on the arbitrary
enthalpy reference.

A radiation boundary ``q = eps sigma (T_inf^4 - T_face^4)`` is linearised
about the true face temperature,

    h_rad = eps sigma (T_inf^2 + T_face^2) (T_inf + T_face),

and the face conductance places ``h_rad A`` in series with the conduction
resistance to the face, exactly like :class:`Convection`.  The supplied
value is the temperature of the cell adjacent to the face (what the outer
iteration provides); the face temperature itself follows from the local
surface balance

    G_c (T_cell - T_face) = eps sigma A (T_face^4 - T_inf^4),

which is solved by a few vectorised Newton iterations before every
assembly.  The linearised flux is therefore exact at convergence.  Because
the atmosphere is a ``T_inf`` temperature field, the same condition also
accepts time-dependent data.

## 7. Grid convergence and adaptive stepping

* Grid convergence: the observed order of accuracy
  ``p = ln((f_3 - f_2)/(f_2 - f_1)) / ln r`` and the Richardson-extrapolated
  value and the Grid Convergence Index (Roache 1998, Celik et al. 2008) are
  provided in :mod:`tat.gci`.
* Adaptive stepping: a backward-Euler and a Crank-Nicolson solution of the
  same trial step give the indicator ``D = |T_cn - T_be|``.  The step is
  accepted when ``D`` is below ``atol + rtol max(|T_cn|, |T_be|)`` in every
  cell; the next step size is scaled by ``safety * err^-0.5``.  The
  returned solution is Crank-Nicolson.

  What ``D`` measures follows from the one-step error expansions for a
  smooth solution ``y(t)`` started from the same state: backward Euler
  has local error ``(dt^2/2) y'' + O(dt^3)`` and Crank-Nicolson
  ``-(dt^3/12) y''' + O(dt^5)``, so ``T_cn - T_be = -(dt^2/2) y'' +
  O(dt^3)`` estimates the *backward-Euler* local error to leading order.
  The accepted Crank-Nicolson error is smaller by a factor
  ``(dt/6) (y'''/y'')`` - for an eigenmode of decay rate ``lambda``,
  ``|lambda| dt / 6`` - so ``D`` is conservative for Crank-Nicolson
  whenever the active spectrum is resolved (``|lambda| dt < 6``), but
  it is not a rigorous bound in general: at non-asymptotic step sizes,
  for mixed spectra, or with nonsmooth data the expansion does not
  control the ratio.  ``D`` is therefore a heuristic controller, not an
  error bound.  Sharper estimators exist - step doubling (one full vs
  two half Crank-Nicolson steps) and embedded Runge-Kutta pairs both
  have effectivity near 1 for their target solutions at resolved step
  sizes, at the price of extra solves per step - and are benchmarked
  against ``D`` in `examples/adaptive_estimator_study.py`
  (VERIFICATION.md section 6.9), where ``D`` tracks the backward-Euler
  error to within a few percent and bounds the Crank-Nicolson error by
  a factor of 16-176 at resolved steps, and the adaptive global error
  decreases in proportion to the requested ``rtol``.

## 8. Limitations

- One heat-conduction equation; no phase change, no moving boundaries, no
  advection.
- Constant density.  Temperature-dependent ``k(T)`` and ``cp(T)`` (the
  enthalpy form) are supported with an analytic Jacobian (Picard-primed
  Newton, Picard fallback); a temperature-dependent density is not,
  because ``rho(T) H(T)`` would depend on the arbitrary enthalpy
  reference.
- A linearised radiation boundary only; no view factors or enclosure
  radiation.
- Structured tensor-product meshes only (section 1); there is no
  unstructured-mesh path.
- The analytic Jacobian (section 6) covers the built-in boundary
  conditions and temperature-independent custom (`flux_field`) ones; a
  custom condition exposing `conductances` is iterated with Picard.
- Volumetric generation is a function of `(cv, t)` only: a
  temperature-dependent source would need a coupled (e.g. electrothermal)
  solve, which is out of scope.
- 3-D is limited by the direct-solver fill-in, not by Python: 40^3 cells
  needs about 1.2 GB and 75 s to factorise with SuperLU.  The 3-D default
  ordering is ``MMD_AT_PLUS_A`` (about half the fill of COLAMD).  The
  optional PyAMG-preconditioned Krylov path (section 4) avoids the
  fill-in: its iteration count is mesh-independent and its setup cost
  nearly constant, at the price of the optional dependency.
