
import warnings
from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import (
    LinearOperator,
    onenormest,
    splu,
)
from scipy.sparse.linalg import norm as sparse_norm

from tat.fvm.assembly import (
    assemble_steady_conduction_system,
    assemble_transient_conduction_system,
    cell_transient_coefficient,
)
from tat.solvers import (
    resolve_preconditioner,
    solve_iterative,
    solve_sparse_direct,
)
from tat.solvers.linear import default_permc_spec, validate_permc_spec

_ITERATIVE_METHODS = frozenset({"cg", "gmres", "bicgstab", "minres"})


def _warn_unconverged_steps(converged, context: str) -> None:
    """Warn (once per run) when a multi-step driver recorded failures.

    The per-step ``converged`` array remains the machine-readable record;
    this warning makes an unconverged run visible to a caller who only
    inspects temperatures, instead of silently propagating the
    unconverged iterate into every later step.
    """
    if converged is None:
        return
    converged = np.asarray(converged, dtype=bool)
    failed = np.flatnonzero(~converged)
    if failed.size == 0:
        return
    shown = ", ".join(str(int(step) + 1) for step in failed[:10])
    if failed.size > 10:
        shown += ", …"
    warnings.warn(
        f"{context}: {failed.size} of {converged.size} step(s) did not "
        f"converge (1-based steps: {shown}). The returned temperatures "
        "include unconverged steps; see result.converged. Increase the "
        "iteration limit or relax the tolerance and re-run.",
        UserWarning,
        stacklevel=3,
    )


@dataclass
class TransientTimeSeriesResult:
    """Times, stored temperature snapshots and per-step diagnostics.

    ``times`` and the diagnostic arrays always cover every time step.  The
    ``temperatures`` array normally stores every step; when ``store_steps``
    was used, ``snapshot_steps`` lists the step indices of the stored
    snapshots (the final step is always stored).
    """

    times: np.ndarray
    temperatures: np.ndarray
    residual_norms: np.ndarray
    relative_residuals: np.ndarray
    iterations: np.ndarray | None = None
    converged: np.ndarray | None = None
    condition_estimate: float | None = None
    snapshot_steps: np.ndarray | None = None

    @property
    def n_steps(self):
        return self.times.size - 1

    @property
    def final_temperature(self):
        return self.temperatures[-1]

    def temperature_at_step(self, step):
        """Return the stored temperature field at a time step."""

        if isinstance(step, (bool, np.bool_)) or not isinstance(
            step, (int, np.integer)
        ):
            raise TypeError("step must be an integer.")

        if step < 0 or step > self.n_steps:
            raise IndexError("step is outside the available time range.")

        if self.snapshot_steps is None:
            return self.temperatures[step]

        matches = np.flatnonzero(self.snapshot_steps == step)
        if matches.size == 0:
            raise ValueError(
                f"Step {step} was not stored; stored steps are "
                f"{self.snapshot_steps.tolist()}."
            )

        return self.temperatures[int(matches[0])]

    @property
    def n_snapshots(self):
        return self.temperatures.shape[0]

@dataclass
class TransientSolveResult:
    temperature: np.ndarray
    residual_norm: float
    relative_residual: float
    matrix: object
    rhs: np.ndarray
    condition_estimate: float | None = None
    linear_solver: str = "direct"
    converged: bool = True
    iterations: int = 0
    residual_history: np.ndarray | None = None


def solve_transient_conduction(
    cv,
    density,
    specific_heat,
    dt,
    old_temperature,
    internal_conductances=None,
    boundary_conductances=None,
    boundary_temperatures=None,
    inward_heat_fluxes=None,
    periodic_conductances=None,
    volumetric_heat_generation=None,
    *,
    theta=1.0,
    estimate_condition=False,
    linear_solver="direct",
    solver_options=None,
    permc_spec=None,
):
    """Assemble and solve one theta-scheme conduction time step.

    ``permc_spec`` selects the SuperLU ordering of the direct solver;
    ``None`` uses the mesh-dependent default (``MMD_AT_PLUS_A`` for a 3-D
    mesh, SciPy's default otherwise).

    Like the multi-step driver, a ``theta < 0.5`` step beyond the
    explicit stability limit raises ``ValueError`` (assembly above has
    already validated ``theta``, so the comparison is safe here).
    """

    matrix, rhs = assemble_transient_conduction_system(
        cv,
        density,
        specific_heat,
        dt,
        old_temperature,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
        theta=theta,
    )

    if theta < 0.5:
        _check_theta_stability(
            cv, density, specific_heat, dt, theta,
            internal_conductances, boundary_conductances,
            boundary_temperatures, periodic_conductances,
        )

    if solver_options is None:
        solver_options = {}
    elif not isinstance(solver_options, dict):
        raise TypeError("solver_options must be a dictionary or None.")

    solver_name = str(linear_solver).lower()
    if solver_name == "direct":
        if solver_options:
            raise ValueError("solver_options are only used by iterative solvers.")
        if permc_spec is None:
            permc_spec = default_permc_spec(cv.shape)
        linear_result = solve_sparse_direct(
            matrix, rhs, estimate_condition=estimate_condition,
            permc_spec=permc_spec,
        )
        converged = True
        iterations = 0
        residual_history = None
        condition_estimate = linear_result.condition_estimate
    elif solver_name in _ITERATIVE_METHODS:
        if estimate_condition:
            raise ValueError(
                "Condition estimation is currently available only for the direct solver."
            )
        options, preconditioner = resolve_preconditioner(solver_options, matrix)
        linear_result = solve_iterative(
            matrix, rhs, method=solver_name, M=preconditioner, **options,
        )
        converged = linear_result.converged
        iterations = linear_result.iterations
        residual_history = linear_result.residual_history
        condition_estimate = None
    else:
        raise ValueError(
            "linear_solver must be 'direct', 'cg', 'gmres', 'bicgstab', or 'minres'."
        )

    return TransientSolveResult(
        temperature=linear_result.solution.reshape(cv.shape),
        residual_norm=linear_result.residual_norm,
        relative_residual=linear_result.relative_residual,
        matrix=matrix,
        rhs=rhs,
        condition_estimate=condition_estimate,
        linear_solver=solver_name,
        converged=converged,
        iterations=iterations,
        residual_history=residual_history,
    )



def solve_transient_conduction_steps(
    cv,
    density,
    specific_heat,
    dt,
    initial_temperature,
    n_steps,
    internal_conductances=None,
    boundary_conductances=None,
    boundary_temperatures=None,
    inward_heat_fluxes=None,
    periodic_conductances=None,
    volumetric_heat_generation=None,
    *,
    t0=0.0,
    theta=1.0,
    estimate_condition=False,
    linear_solver="direct",
    solver_options=None,
    permc_spec=None,
    store_steps="all",
    check_residuals=False,
    callback=None,
):
    """Solve a sequence of theta-scheme conduction time steps.

    The inputs describe a problem with a constant operator. With the direct
    solver the system matrix is assembled and factorised once and the
    factors are reused for every step.  ``permc_spec`` selects the SuperLU
    ordering; ``None`` uses the mesh-dependent default (``MMD_AT_PLUS_A``
    for a 3-D mesh, whose fill-in is roughly half that of ``COLAMD``).

    ``store_steps`` controls how many temperature snapshots are kept:
    ``"all"`` (the default) stores every step; an integer ``k >= 2`` stores
    ``k`` evenly spaced snapshots including the initial and final states;
    a sequence of step indices stores exactly those, and must include 0 and
    ``n_steps``.  Per-step diagnostics are always recorded in full.

    ``check_residuals`` controls the true-residual diagnostic of the
    direct driver.  An LU factor gives a machine-precision solve by
    construction; the residual norm costs one extra sparse mat-vec per
    step, so it is off by default and ``residual_norms`` /
    ``relative_residuals`` are NaN unless requested.  The iterative
    driver always reports the true residual of each Krylov solve.

    ``callback``, if given, is called after every accepted step as
    ``callback(step, time, temperature)`` with the 1-based step number,
    the time at the new level and a copy of the new temperature field.

    With an iterative solver, if any step fails to converge the run
    still completes (the unconverged iterate is propagated, exactly as
    recorded in ``converged``) but a ``UserWarning`` summarising the
    failed steps is issued at the end.
    """
    if isinstance(n_steps, (bool, np.bool_)) or not isinstance(
        n_steps, (int, np.integer)
    ) or n_steps <= 0:
        raise ValueError("n_steps must be a positive integer.")

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")

    if not np.isfinite(t0):
        raise ValueError("t0 must be finite.")

    initial_temperature = np.asarray(initial_temperature, dtype=float)

    if initial_temperature.shape != cv.shape:
        raise ValueError("initial_temperature must match the control-volume shape.")

    if not np.all(np.isfinite(initial_temperature)):
        raise ValueError("initial_temperature must contain only finite values.")

    solver_name = str(linear_solver).lower()

    if theta < 0.5:
        _check_theta_stability(
            cv, density, specific_heat, dt, theta,
            internal_conductances, boundary_conductances,
            boundary_temperatures, periodic_conductances,
        )

    validate_permc_spec(permc_spec)

    if solver_name == "direct" and permc_spec is None:
        permc_spec = default_permc_spec(cv.shape)

    snapshot_steps = _resolve_snapshot_steps(n_steps, store_steps)

    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable or None.")

    step_inputs = dict(
        cv=cv,
        density=density,
        specific_heat=specific_heat,
        dt=dt,
        n_steps=n_steps,
        t0=t0,
        theta=theta,
        estimate_condition=estimate_condition,
        permc_spec=permc_spec,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
        snapshot_steps=snapshot_steps,
        check_residuals=bool(check_residuals),
        callback=callback,
    )

    if solver_name == "direct":
        if solver_options:
            raise ValueError("solver_options are only used by iterative solvers.")
        return _solve_direct_steps(initial_temperature, **step_inputs)

    if solver_name in _ITERATIVE_METHODS:
        if estimate_condition:
            raise ValueError(
                "Condition estimation is only available for the direct solver."
            )
        return _solve_iterative_steps(
            initial_temperature, solver_name, solver_options or {}, **step_inputs
        )

    raise ValueError(
        "linear_solver must be 'direct', 'cg', 'gmres', 'bicgstab', or 'minres'."
    )


def _check_theta_stability(cv, density, specific_heat, dt, theta,
                           internal_conductances, boundary_conductances,
                           boundary_temperatures, periodic_conductances):
    """Reject a theta < 0.5 step that exceeds the explicit stability limit.

    The theta-scheme update is

        (C/dt + theta K) T_new = (C/dt - (1 - theta) K) T_old + q

    and is unconditionally stable for theta >= 0.5.  For theta < 0.5 the
    diagonal of the right-hand operator must stay positive, i.e.
    ``C/dt > (1 - theta) diag(K)`` in every cell; when it does not the
    recurrence diverges geometrically.  The check is one diagonal pass and
    turns a silent blow-up into a ValueError carrying the largest stable
    step.  The diagonal is computed directly from the conductance arrays;
    no sparse system is assembled for the check.
    """
    from tat.fvm.assembly import steady_conduction_diagonal

    diagonal = steady_conduction_diagonal(
        cv,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        periodic_conductances=periodic_conductances,
    )
    capacitance = cell_transient_coefficient(cv, density, specific_heat, 1.0)
    explicit = (1.0 - theta) * diagonal

    unstable = explicit > capacitance.ravel() / dt

    if np.any(unstable):
        positive = explicit > 0.0
        limit = float(
            np.min(capacitance.ravel()[positive] / explicit[positive])
        )
        raise ValueError(
            f"theta={theta} with dt={dt} exceeds the explicit stability "
            f"limit; use dt <= {limit:g} s or theta >= 0.5."
        )


def _resolve_snapshot_steps(n_steps, store_steps):
    """Return the sorted step indices to store, or None for every step.

    ``"all"`` (or ``None``) means store every step.  An integer ``k >= 2``
    selects ``k`` evenly spaced steps including 0 and n_steps.  A sequence
    is used directly and must contain 0 and n_steps.
    """
    if store_steps is None or (
        isinstance(store_steps, str) and store_steps.lower() == "all"
    ):
        return None

    if isinstance(store_steps, str):
        raise ValueError(
            "store_steps must be 'all', an integer >= 2, or a sequence of "
            "step indices."
        )

    if isinstance(store_steps, (bool, np.bool_)):
        raise TypeError("store_steps cannot be a boolean.")

    if isinstance(store_steps, (int, np.integer)):
        count = int(store_steps)
        if count < 2:
            raise ValueError("store_steps must be at least 2 to include both ends.")
        if count > n_steps + 1:
            raise ValueError(
                f"store_steps={count} exceeds the n_steps + 1 = {n_steps + 1} "
                "available steps."
            )
        return np.unique(
            np.round(np.linspace(0, n_steps, count)).astype(int)
        )

    steps = np.asarray(store_steps)

    if steps.ndim != 1 or steps.size == 0:
        raise ValueError("store_steps must be a non-empty 1-D sequence.")
    if not np.issubdtype(steps.dtype, np.integer):
        if not np.all(np.isfinite(steps)) or not np.all(steps == np.round(steps)):
            raise ValueError("store_steps indices must be integers.")
    steps = steps.astype(int)

    if np.any(np.diff(steps) <= 0):
        raise ValueError("store_steps indices must be strictly increasing.")
    if steps[0] != 0 or steps[-1] != n_steps:
        raise ValueError(
            "store_steps indices must include 0 and the final step n_steps."
        )
    if np.any(steps < 0) or np.any(steps > n_steps):
        raise ValueError("store_steps indices are outside the time range.")

    return steps


def _snapshot_layout(n_steps, snapshot_steps):
    """Map: full-size buffer when all steps are stored, else snapshot array."""
    if snapshot_steps is None:
        return np.arange(n_steps + 1), None
    return snapshot_steps, {int(step): i for i, step in enumerate(snapshot_steps)}


def _empty_step_histories(n_steps, shape):
    """Allocate the per-step diagnostic arrays.

    Every array is initialised explicitly: the direct driver does not write
    ``iterations`` or ``converged`` (a sparse LU solve is exact), so leaving
    them uninitialised would expose arbitrary heap contents to the caller.
    """
    return (
        np.empty((n_steps + 1, *shape), dtype=float),
        np.zeros(n_steps, dtype=float),
        np.zeros(n_steps, dtype=float),
        np.zeros(n_steps, dtype=int),
        np.ones(n_steps, dtype=bool),
    )


def _solve_direct_steps(
    initial_temperature,
    *,
    cv,
    density,
    specific_heat,
    dt,
    n_steps,
    t0,
    theta,
    estimate_condition,
    permc_spec,
    internal_conductances,
    boundary_conductances,
    boundary_temperatures,
    inward_heat_fluxes,
    periodic_conductances,
    volumetric_heat_generation,
    snapshot_steps=None,
    check_residuals=False,
    callback=None,
):
    """Factorise once and advance the theta scheme with the LU factors."""
    conduction, source = assemble_steady_conduction_system(
        cv,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
    )

    storage = cell_transient_coefficient(cv, density, specific_heat, dt)
    storage_flat = storage.ravel()

    matrix = (
        theta * conduction + diags(storage_flat, format="csr")
    ).tocsr().tocsc()

    factor = splu(matrix, permc_spec=permc_spec) if permc_spec else splu(matrix)

    if estimate_condition:
        inverse = LinearOperator(
            matrix.shape,
            matvec=factor.solve,
            rmatvec=lambda vector: factor.solve(vector, trans="T"),
            dtype=matrix.dtype,
        )
        condition_estimate = float(
            sparse_norm(matrix, ord=1) * onenormest(inverse)
        )
    else:
        condition_estimate = None

    buffer_steps, snapshot_index = _snapshot_layout(n_steps, snapshot_steps)

    temperatures, residual_norms, relative_residuals, iterations, converged = (
        _empty_step_histories(n_steps, cv.shape)
    )
    if not check_residuals:
        residual_norms[:] = np.nan
        relative_residuals[:] = np.nan

    if snapshot_index is not None:
        temperatures = np.empty((buffer_steps.size, *cv.shape), dtype=float)

    current = initial_temperature.reshape(cv.shape).copy()
    if snapshot_index is None:
        temperatures[0] = current
    else:
        temperatures[snapshot_index[0]] = current

    for step in range(n_steps):
        old = current.ravel()

        rhs = storage_flat * old + source

        if theta < 1.0:
            # Explicit part of the conduction operator moves to the right.
            rhs = rhs - (1.0 - theta) * (conduction @ old)

        solution = factor.solve(rhs)

        if not np.all(np.isfinite(solution)):
            raise RuntimeError("The solver produced a non-finite solution.")

        if check_residuals:
            residual_norms[step] = np.linalg.norm(matrix @ solution - rhs)
            relative_residuals[step] = _relative_residual(
                residual_norms[step], rhs
            )

        current = solution.reshape(cv.shape)
        if snapshot_index is None:
            temperatures[step + 1] = current
        elif step + 1 in snapshot_index:
            temperatures[snapshot_index[step + 1]] = current

        if callback is not None:
            callback(step + 1, t0 + dt * (step + 1), current.copy())

    return TransientTimeSeriesResult(
        times=t0 + dt * np.arange(n_steps + 1),
        temperatures=temperatures,
        residual_norms=residual_norms,
        relative_residuals=relative_residuals,
        iterations=iterations,
        converged=converged,
        condition_estimate=condition_estimate,
        snapshot_steps=(
            None if snapshot_index is None else buffer_steps
        ),
    )


def _solve_iterative_steps(
    initial_temperature,
    solver_name,
    solver_options,
    *,
    cv,
    density,
    specific_heat,
    dt,
    n_steps,
    t0,
    theta,
    estimate_condition,
    permc_spec,
    internal_conductances,
    boundary_conductances,
    boundary_temperatures,
    inward_heat_fluxes,
    periodic_conductances,
    volumetric_heat_generation,
    snapshot_steps=None,
    check_residuals=True,
    callback=None,
):
    """One Krylov solve per step; the constant operator is assembled once.

    The inputs describe a constant operator, exactly as in the direct
    driver, so the conduction matrix, the storage diagonal and the
    theta-scheme system matrix are assembled once before the loop and only
    the right-hand side is rebuilt each step.  A preconditioner supplied
    through ``solver_options`` (an explicit ``M`` operator or a
    ``"preconditioner"`` name such as ``"amg"``, ``"ilu"`` or ``"jacobi"``)
    is therefore also built once and reused by every Krylov solve.
    """
    if isinstance(theta, bool) or not isinstance(theta, Real):
        raise TypeError("theta must be a real number.")
    if not np.isfinite(theta) or not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1].")
    theta = float(theta)

    if solver_options is None:
        solver_options = {}
    elif not isinstance(solver_options, dict):
        raise TypeError("solver_options must be a dictionary or None.")

    conduction, source = assemble_steady_conduction_system(
        cv,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
    )

    storage_flat = cell_transient_coefficient(
        cv, density, specific_heat, dt
    ).ravel()

    matrix = (
        theta * conduction + diags(storage_flat, format="csr")
    ).tocsr()

    # A preconditioner named in solver_options ('amg', 'ilu', 'jacobi') is
    # built once here from the constant matrix and reused by every solve;
    # an explicit 'M' operator passes through unchanged.
    solver_options, preconditioner = resolve_preconditioner(solver_options, matrix)

    buffer_steps, snapshot_index = _snapshot_layout(n_steps, snapshot_steps)

    temperatures, residual_norms, relative_residuals, iterations, converged = (
        _empty_step_histories(n_steps, cv.shape)
    )
    if snapshot_index is not None:
        temperatures = np.empty((buffer_steps.size, *cv.shape), dtype=float)

    current = initial_temperature.reshape(cv.shape).copy()
    if snapshot_index is None:
        temperatures[0] = current
    else:
        temperatures[snapshot_index[0]] = current

    for step in range(n_steps):
        old = current.ravel()

        rhs = storage_flat * old

        if theta < 1.0:
            # Explicit part of the conduction operator moves to the right.
            rhs = rhs - (1.0 - theta) * (conduction @ old)

        rhs = rhs + source

        linear = solve_iterative(
            matrix, rhs, method=solver_name, M=preconditioner, **solver_options,
        )

        current = linear.solution.reshape(cv.shape)
        residual_norms[step] = linear.residual_norm
        relative_residuals[step] = linear.relative_residual
        iterations[step] = linear.iterations
        converged[step] = linear.converged

        if snapshot_index is None:
            temperatures[step + 1] = current
        elif step + 1 in snapshot_index:
            temperatures[snapshot_index[step + 1]] = current

        if callback is not None:
            callback(step + 1, t0 + dt * (step + 1), np.array(current, copy=True))

    _warn_unconverged_steps(
        converged, f"Iterative transient solve ({solver_name})"
    )

    return TransientTimeSeriesResult(
        times=t0 + dt * np.arange(n_steps + 1),
        temperatures=temperatures,
        residual_norms=residual_norms,
        relative_residuals=relative_residuals,
        iterations=iterations,
        converged=converged,
        snapshot_steps=(
            None if snapshot_index is None else buffer_steps
        ),
    )


def _relative_residual(residual_norm, rhs):
    rhs_norm = float(np.linalg.norm(rhs))
    return residual_norm / rhs_norm if rhs_norm > 0.0 else residual_norm
