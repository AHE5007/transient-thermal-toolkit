"""Convenience layer that assembles everything a conduction solve needs.

The solver functions take flat dictionaries of conductances and boundary
fields.  That keeps the numerical layer explicit, but a study script would
repeat the same assembly code for every run.  The builder functions here
cover that step, and ``ConductionProblem`` bundles mesh, material, boundary
conditions and source term so that a run is a single call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from tat.boundary_conditions import (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
    assemble_boundary_inputs,
)
from tat.fvm.assembly import (
    assemble_steady_conduction_system,
    cell_thermal_capacitance,
    cell_transient_coefficient,
)
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    internal_face_conductance,
    periodic_face_conductance,
)
from tat.fvm.solver import (
    TransientTimeSeriesResult,
    _resolve_snapshot_steps,
    solve_transient_conduction_steps,
)
from tat.properties import evaluate_property
from tat.solvers import solve_iterative, solve_sparse_direct
from tat.solvers.linear import default_permc_spec

#: Built-in boundary classes whose data can depend on time only through
#: callable values, so checking those values for callables settles time
#: independence.  Duck-typed custom conditions are excluded on purpose:
#: they may use the time argument inside their own methods.
_BUILTIN_BOUNDARY_TYPES = (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
)


def evaluate_source(source, cv, time):
    """Evaluate volumetric generation, which may be a callable q(cv, t)."""
    if callable(source):
        value = source(cv, time)
    else:
        value = source

    value = np.asarray(value, dtype=float)

    if value.ndim != 0 and value.shape != cv.shape:
        raise ValueError(
            f"Volumetric heat generation must be scalar or have shape "
            f"{cv.shape}; got {value.shape}."
        )

    if not np.all(np.isfinite(value)):
        raise ValueError("Volumetric heat generation must be finite.")

    return value


def internal_conductances(cv, conductivity, contact_resistance=None):
    """Conductances on the internal faces of every axis.

    ``contact_resistance`` optionally maps an axis to an area-specific
    contact resistance [m^2 K/W] (scalar, or an array shaped like the
    internal faces of that axis) applied on every internal face.
    """
    conductivity = _scalar_or_field(cv, conductivity, "Conductivity")
    contact = _validate_contact_resistance(cv, contact_resistance)

    return {
        axis: internal_face_conductance(
            cv, conductivity, axis, contact_resistance=contact.get(axis)
        )
        for axis in range(cv.ndim)
    }


def _validate_contact_resistance(cv, contact_resistance):
    """Validate the optional per-axis contact resistance mapping."""
    if contact_resistance is None:
        return {}

    if not isinstance(contact_resistance, dict):
        raise TypeError(
            "contact_resistance must be a dict {axis: R_contact} or None."
        )

    validated = {}

    for axis, value in contact_resistance.items():
        if isinstance(axis, (bool, np.bool_)) or not isinstance(
            axis, (int, np.integer)
        ):
            raise TypeError("contact_resistance keys must be axis integers.")
        if not 0 <= int(axis) < cv.ndim:
            raise ValueError("contact_resistance axis is outside the mesh.")

        _, _, face = cv.internal_face_slices(int(axis))
        values = np.asarray(value, dtype=float)

        if values.ndim != 0:
            expected = cv.face_areas[int(axis)][face].shape
            if values.shape != expected:
                raise ValueError(
                    f"contact_resistance for axis {axis} must be scalar or "
                    f"have shape {expected}."
                )
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(
                "contact_resistance must be finite and non-negative."
            )

        validated[int(axis)] = values

    return validated


def periodic_conductances(cv, conductivity):
    """Conductances across the periodic seams, keyed by periodic axis."""
    conductivity = _scalar_or_field(cv, conductivity, "Conductivity")

    seams = {}

    for axis in range(cv.ndim):
        if cv.periodic_axes[axis]:
            seams[axis] = periodic_face_conductance(cv, conductivity, axis)

    return seams


def _scalar_or_field(cv, value, name):
    value = np.asarray(value, dtype=float)

    if value.ndim == 0:
        return float(value)

    if value.shape != cv.shape:
        raise ValueError(f"{name} must be scalar or have shape {cv.shape}.")

    return value


@dataclass
class AdaptiveTimeSeriesResult:
    """Result of :meth:`ConductionProblem.advance_adaptive`.

    The step controller compares backward Euler and Crank-Nicolson over the
    same step.  Their difference estimates the O(dt^2) local error of the
    backward-Euler solution and is used as a conservative error estimate
    for the accepted Crank-Nicolson value, whose own local error is
    O(dt^3).
    """

    times: np.ndarray
    temperatures: np.ndarray
    step_sizes: np.ndarray
    error_estimates: np.ndarray
    rejected_steps: int = 0

    @property
    def n_steps(self):
        return self.times.size - 1

    @property
    def final_temperature(self):
        return self.temperatures[-1]


def _boundary_face_temperatures(cv, field):
    """Surface temperature fields keyed by ``(axis, side)`` from a cell field."""
    return {
        (axis, side): field[cv.boundary_face_slices(axis, side)[0]]
        for axis in range(cv.ndim)
        for side in ("lower", "upper")
    }


def _validate_picard_options(picard_tolerance, picard_max_iterations):
    if not np.isfinite(picard_tolerance) or picard_tolerance <= 0.0:
        raise ValueError("picard_tolerance must be finite and positive.")
    if isinstance(picard_max_iterations, (bool, np.bool_)) or not isinstance(
        picard_max_iterations, (int, np.integer)
    ) or picard_max_iterations < 1:
        raise ValueError("picard_max_iterations must be a positive integer.")


def _validate_rannacher_steps(rannacher_steps):
    if isinstance(rannacher_steps, (bool, np.bool_)) or not isinstance(
        rannacher_steps, (int, np.integer)
    ):
        raise TypeError("rannacher_steps must be an integer.")
    if rannacher_steps < 0:
        raise ValueError("rannacher_steps must be non-negative.")


def _check_theta_step_stability(capacitance, conduction, theta, dt):
    """Reject a theta < 0.5 step beyond the explicit stability limit.

    The explicit part of the theta scheme moves ``(1 - theta) K`` to the
    right-hand side; its diagonal must stay positive, i.e.
    ``C/dt > (1 - theta) diag(K)`` in every cell.  This is the same
    sufficient condition that :func:`tat.fvm.solver.solve_transient_conduction_steps`
    enforces for the fixed-step driver; without it an explicit step that is
    too large blows up silently.
    """
    if theta >= 0.5:
        return

    diagonal = np.asarray(conduction.diagonal(), dtype=float).ravel()
    explicit = (1.0 - theta) * diagonal
    unstable = explicit > capacitance / dt

    if np.any(unstable):
        positive = explicit > 0.0
        limit = float(np.min(capacitance[positive] / explicit[positive]))
        raise ValueError(
            f"theta={theta} with dt={dt} exceeds the explicit stability "
            f"limit; use dt <= {limit:g} s or theta >= 0.5."
        )


@dataclass
class PicardResult:
    """Result of the nonlinear (Picard) steady solve."""

    temperature: np.ndarray
    iterations: int
    delta_temperature: float
    converged: bool


@dataclass
class ConductionProblem:
    """A transient conduction problem ready to be advanced in time.

    Parameters
    ----------
    cv : ControlVolume
        Discretised domain.
    conductivity, density, specific_heat : float, ndarray or property
        Material data.  A property object from :mod:`tat.properties` is
        evaluated at the initial temperature before the run; constant data
        is used as given.
    boundary_conditions : sequence
        Objects from :mod:`tat.boundary_conditions`.  A boundary value may
        be a callable ``f(t)``; it is evaluated by :meth:`advance`.
    volumetric_heat_generation : float, ndarray, or callable, optional
        Volumetric heat source [W/m^3]; a callable is called as ``q(cv, t)``
        by :meth:`advance` and :meth:`advance_adaptive` (the fixed-step
        :meth:`solve` needs constant data and rejects a callable).
    contact_resistance : dict, optional
        Area-specific thermal contact resistance [m^2 K/W] on internal faces,
        ``{axis: R_contact}``.  Each value is a scalar or an array shaped
        like the internal faces of that axis.
    """

    cv: ControlVolume
    conductivity: object
    density: object
    specific_heat: object
    boundary_conditions: list = field(default_factory=list)
    volumetric_heat_generation: object = 0.0
    contact_resistance: object = None

    @classmethod
    def from_material(
        cls,
        cv,
        material,
        boundary_conditions=None,
        *,
        volumetric_heat_generation=0.0,
        contact_resistance=None,
    ):
        """Build a problem from a :class:`tat.properties.Material`.

        ``material`` exposes ``conductivity``, ``density`` and
        ``specific_heat``; each may be a constant, an array or a property
        object from :mod:`tat.properties`.
        """
        return cls(
            cv,
            conductivity=material.conductivity,
            density=material.density,
            specific_heat=material.specific_heat,
            boundary_conditions=list(boundary_conditions or []),
            volumetric_heat_generation=volumetric_heat_generation,
            contact_resistance=contact_resistance,
        )

    def _initial_temperature(self, initial_temperature):
        value = np.asarray(initial_temperature, dtype=float)

        if value.ndim == 0:
            return np.full(self.cv.shape, float(value))

        if value.shape != self.cv.shape:
            raise ValueError(
                f"initial_temperature must have shape {self.cv.shape}."
            )

        if not np.all(np.isfinite(value)):
            raise ValueError("initial_temperature must contain finite values.")

        return value

    def _check_constant_storage(self):
        for name in ("density", "specific_heat"):
            if hasattr(getattr(self, name), "evaluate"):
                raise TypeError(
                    f"A temperature-dependent {name} needs a nonlinear "
                    f"solve, which this toolkit does not implement."
                )

    def _conductivity(self, temperature):
        conductivity = evaluate_property(self.conductivity, temperature)

        if conductivity.ndim == 0:
            return float(conductivity)

        return conductivity

    def _conductivity_is_dependent(self):
        return hasattr(self.conductivity, "evaluate")

    def _needs_picard(self):
        return self._conductivity_is_dependent() or any(
            getattr(condition, "needs_surface_temperature", False)
            for condition in self.boundary_conditions
        )

    def _solve_steady_once(self, temperature, *, permc_spec=None):
        """One linearised steady solve at the given temperature iterate."""
        conductivity = self._conductivity(temperature)
        surface = _boundary_face_temperatures(self.cv, temperature)

        boundary_conductances, boundary_temperatures, inward_fluxes = (
            assemble_boundary_inputs(
                self.cv,
                conductivity,
                self.boundary_conditions,
                surface_temperature=surface,
            )
        )

        conduction, source = assemble_steady_conduction_system(
            self.cv,
            internal_conductances=self._internal(conductivity),
            boundary_conductances=boundary_conductances or None,
            boundary_temperatures=boundary_temperatures or None,
            inward_heat_fluxes=inward_fluxes or None,
            periodic_conductances=periodic_conductances(self.cv, conductivity)
            or None,
            volumetric_heat_generation=self.volumetric_heat_generation,
        )

        ordering = (
            default_permc_spec(self.cv.shape) if permc_spec is None
            else permc_spec
        )
        linear = solve_sparse_direct(conduction, source, permc_spec=ordering)

        return linear.solution.reshape(self.cv.shape)

    def _picard_steady(
        self,
        initial_temperature,
        *,
        picard_tolerance=1e-8,
        picard_max_iterations=100,
        permc_spec=None,
    ):
        _validate_picard_options(picard_tolerance, picard_max_iterations)

        temperature = np.array(initial_temperature, dtype=float, copy=True)
        delta = np.inf
        converged = False
        iterations = 0

        for iterations in range(1, int(picard_max_iterations) + 1):
            updated = self._solve_steady_once(temperature, permc_spec=permc_spec)
            delta = float(np.max(np.abs(updated - temperature)))
            temperature = updated
            if delta <= picard_tolerance:
                converged = True
                break

        return PicardResult(
            temperature=temperature,
            iterations=iterations,
            delta_temperature=delta,
            converged=converged,
        )

    def solve(self, dt, n_steps, initial_temperature, **options):
        """Advance the problem ``n_steps`` time steps of length ``dt``.

        The operator is constant over the run, so this is the fast path.
        Use :meth:`advance` when boundary data or sources vary with time;
        a callable ``volumetric_heat_generation`` is rejected here for
        that reason.  A temperature-dependent conductivity or a
        :class:`Radiation` boundary uses fixed-point iteration at every
        step; pass ``picard_tolerance`` and ``picard_max_iterations`` as
        options to control it.
        ``options`` are passed to
        :func:`tat.fvm.solver.solve_transient_conduction_steps`.
        """
        initial_temperature = self._initial_temperature(initial_temperature)
        self._check_constant_storage()

        if callable(self.volumetric_heat_generation):
            raise TypeError(
                "volumetric_heat_generation is time-dependent; use "
                "advance(), which evaluates q(cv, t) at every time level."
            )

        if not self._needs_picard():
            conductivity = self._conductivity(initial_temperature)

            boundary_conductances, boundary_temperatures, inward_fluxes = (
                assemble_boundary_inputs(
                    self.cv, conductivity, self.boundary_conditions
                )
            )

            return solve_transient_conduction_steps(
                self.cv,
                density=self.density,
                specific_heat=self.specific_heat,
                dt=dt,
                initial_temperature=initial_temperature,
                n_steps=n_steps,
                internal_conductances=self._internal(conductivity),
                boundary_conductances=boundary_conductances or None,
                boundary_temperatures=boundary_temperatures or None,
                inward_heat_fluxes=inward_fluxes or None,
                periodic_conductances=periodic_conductances(
                    self.cv, conductivity
                ) or None,
                volumetric_heat_generation=self.volumetric_heat_generation,
                **options,
            )

        return self._solve_picard_steps(
            dt, n_steps, initial_temperature, **options
        )

    def _solve_picard_steps(self, dt, n_steps, initial_temperature, **options):
        """Step the theta scheme with a Picard iteration per time step.

        Each sweep assembles and solves a single theta-scheme step inline,
        without re-entering the multi-step driver: the outer loop already
        validated the run and allocated the result, and the operator
        changes with every sweep anyway, so the one-step-per-call
        scaffolding of ``solve_transient_conduction_steps(n_steps=1)``
        would be pure overhead.
        """
        options = dict(options)
        tolerance = options.pop("picard_tolerance", 1e-8)
        max_iterations = options.pop("picard_max_iterations", 100)
        _validate_picard_options(tolerance, max_iterations)

        store_steps = options.pop("store_steps", "all")
        callback = options.pop("callback", None)
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable or None.")
        t0 = float(options.pop("t0", 0.0))
        if not np.isfinite(t0):
            raise ValueError("t0 must be finite.")

        theta = options.pop("theta", 1.0)
        if isinstance(theta, bool) or not isinstance(theta, Real):
            raise TypeError("theta must be a real number.")
        if not np.isfinite(theta) or not 0.0 <= theta <= 1.0:
            raise ValueError("theta must lie in [0, 1].")
        theta = float(theta)

        solver_name = str(options.pop("linear_solver", "direct")).lower()
        if solver_name != "direct" and solver_name not in (
            "cg",
            "gmres",
            "bicgstab",
            "minres",
        ):
            raise ValueError(
                "linear_solver must be 'direct', 'cg', 'gmres', 'bicgstab', "
                "or 'minres'."
            )

        solver_options = options.pop("solver_options", None)
        if solver_options is None:
            solver_options = {}
        elif not isinstance(solver_options, dict):
            raise TypeError("solver_options must be a dictionary or None.")
        elif solver_name == "direct" and solver_options:
            raise ValueError("solver_options are only used by iterative solvers.")

        permc_spec = options.pop("permc_spec", None)
        if permc_spec is None and solver_name == "direct":
            permc_spec = default_permc_spec(self.cv.shape)

        estimate_condition = bool(options.pop("estimate_condition", False))
        if estimate_condition and solver_name != "direct":
            raise ValueError(
                "Condition estimation is currently available only for the direct solver."
            )

        check_residuals = bool(options.pop("check_residuals", False))

        if options:
            raise TypeError(
                "solve() got unexpected option(s): "
                + ", ".join(sorted(options))
                + "."
            )

        if isinstance(n_steps, (bool, np.bool_)) or not isinstance(
            n_steps, (int, np.integer)
        ) or n_steps <= 0:
            raise ValueError("n_steps must be a positive integer.")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")

        storage = cell_transient_coefficient(
            self.cv, self.density, self.specific_heat, dt
        ).ravel()
        capacitance = cell_thermal_capacitance(
            self.cv, self.density, self.specific_heat
        ).ravel()

        temperature = initial_temperature.copy()
        temperatures = np.empty((n_steps + 1, *self.cv.shape), dtype=float)
        temperatures[0] = temperature
        residual_norms = np.full(n_steps, np.nan, dtype=float)
        relative_residuals = np.full(n_steps, np.nan, dtype=float)
        iterations = np.zeros(n_steps, dtype=int)
        converged = np.ones(n_steps, dtype=bool)

        for step in range(n_steps):
            old = temperature.ravel()
            guess = temperature
            delta = np.inf
            for iteration in range(1, int(max_iterations) + 1):
                conductivity = self._conductivity(guess)
                surface = _boundary_face_temperatures(self.cv, guess)
                boundary_conductances, boundary_temperatures, inward_fluxes = (
                    assemble_boundary_inputs(
                        self.cv,
                        conductivity,
                        self.boundary_conditions,
                        surface_temperature=surface,
                    )
                )
                conduction, source = assemble_steady_conduction_system(
                    self.cv,
                    internal_conductances=self._internal(conductivity),
                    boundary_conductances=boundary_conductances or None,
                    boundary_temperatures=boundary_temperatures or None,
                    inward_heat_fluxes=inward_fluxes or None,
                    periodic_conductances=periodic_conductances(
                        self.cv, conductivity
                    ) or None,
                    volumetric_heat_generation=self.volumetric_heat_generation,
                )

                if theta < 0.5:
                    _check_theta_step_stability(capacitance, conduction, theta, dt)

                rhs = storage * old

                if theta < 1.0:
                    rhs = rhs - (1.0 - theta) * (conduction @ old)

                rhs = rhs + source

                matrix = (
                    theta * conduction + diags(storage, format="csr")
                ).tocsr()

                if solver_name == "direct":
                    matrix_csc = matrix.tocsc()
                    factor = (
                        splu(matrix_csc, permc_spec=permc_spec)
                        if permc_spec
                        else splu(matrix_csc)
                    )
                    solution = factor.solve(rhs)
                    linear = None
                else:
                    linear = solve_iterative(
                        matrix, rhs, method=solver_name, **solver_options
                    )
                    solution = linear.solution

                updated = solution.reshape(self.cv.shape)
                delta = float(np.max(np.abs(updated - guess)))
                guess = updated
                if delta <= tolerance:
                    break

            if not np.all(np.isfinite(solution)):
                raise RuntimeError("The solver produced a non-finite solution.")

            temperature = guess
            temperatures[step + 1] = temperature
            if linear is not None:
                residual_norms[step] = linear.residual_norm
                relative_residuals[step] = linear.relative_residual
            elif check_residuals:
                residual_norms[step] = float(
                    np.linalg.norm(matrix @ solution - rhs)
                )
                rhs_norm = float(np.linalg.norm(rhs))
                relative_residuals[step] = (
                    residual_norms[step] / rhs_norm
                    if rhs_norm > 0.0
                    else residual_norms[step]
                )
            iterations[step] = iteration
            converged[step] = delta <= tolerance
            if callback is not None:
                callback(step + 1, t0 + dt * (step + 1), temperature.copy())

        snapshot_steps = _resolve_snapshot_steps(n_steps, store_steps)
        stored = temperatures
        if snapshot_steps is not None:
            stored = temperatures[snapshot_steps]

        return TransientTimeSeriesResult(
            times=t0 + dt * np.arange(n_steps + 1),
            temperatures=stored,
            residual_norms=residual_norms,
            relative_residuals=relative_residuals,
            iterations=iterations,
            converged=converged,
            snapshot_steps=snapshot_steps,
        )

    def _internal(self, conductivity):
        return internal_conductances(
            self.cv, conductivity, self.contact_resistance
        )

    def advance(
        self,
        times,
        initial_temperature,
        *,
        theta=1.0,
        linear_solver="direct",
        solver_options=None,
        permc_spec=None,
        picard_tolerance=1e-8,
        picard_max_iterations=100,
        check_residuals=False,
        rannacher_steps=0,
    ):
        """Advance through an arbitrary sequence of times.

        Unlike :meth:`solve`, boundary conditions and the volumetric source
        are re-evaluated at every time level, so a time-dependent
        temperature, heat flux, heat-transfer coefficient or source works.

        The theta scheme weights the source and the conduction operator
        between the two ends of each interval::

            (C/dt + theta K_new) T_new
                = C/dt T_old - (1 - theta) K_old T_old
                  + theta q_new + (1 - theta) q_old

        so ``theta = 0.5`` is second-order accurate (Crank-Nicolson) even
        when the boundary data or the source vary in time, and ``theta = 1``
        is backward Euler, which evaluates the data at the end of the
        interval.  The operator and source at the old level are carried
        over from the previous step, so each step performs exactly one new
        boundary/source assembly.

        With the direct solver the conduction operator is factorised once
        and the factors are reused for as long as the operator is unchanged
        (for example, a time-varying ambient temperature or heat flux keeps
        the same factor).  The operator is compared exactly against the
        cached one, and a step size that differs from the previous one only
        by floating-point noise (the usual case for ``np.linspace`` time
        levels) does not force a refactorisation.

        Parameters
        ----------
        times : array_like
            Strictly increasing time levels, length >= 2.  The step size
            may vary; the returned series carries these times.
        initial_temperature : float or ndarray
            Initial field; a scalar is expanded to the mesh shape.
        theta : float
            Theta-scheme weight (1.0 backward Euler, 0.5 Crank-Nicolson).
        linear_solver : str
            ``"direct"`` or a method accepted by
            :func:`tat.solvers.solve_iterative`.
        solver_options : dict, optional
            Options for the iterative solvers.
        permc_spec : str, optional
            SuperLU ordering for the direct solver; ``None`` uses
            ``MMD_AT_PLUS_A`` on a 3-D mesh and SciPy's default otherwise.
        picard_tolerance, picard_max_iterations : float, int
            Controls of the nonlinear outer iteration used when the
            conductivity depends on temperature or a :class:`Radiation`
            boundary is present.
        rannacher_steps : int, optional
            Number of backward-Euler substeps used to cover the first
            interval instead of the requested theta scheme (Rannacher
            startup smoothing).  Crank-Nicolson damps the stiffest modes
            only weakly (amplification factor tending to -1), so a sudden
            boundary change from a step initial field rings for many
            steps; two backward-Euler half-steps over the first interval
            damp those modes while keeping the scheme second-order
            overall.  The returned series is sampled at ``times`` only,
            and the diagnostics of the first interval are aggregated
            onto its single step.  Requires ``theta < 1``; the default
            ``0`` disables the smoothing.
        check_residuals : bool
            Compute the true-residual diagnostic at every step.  With the
            direct solver an LU solve is exact to machine precision, so
            the diagnostic costs one extra sparse matrix-vector product
            per step and is off by default: ``residual_norms`` and
            ``relative_residuals`` are NaN unless requested, the same
            policy as
            :func:`tat.fvm.solver.solve_transient_conduction_steps`.
            The iterative solvers always report the true residual of every
            Krylov solve.
        """
        times = np.asarray(times, dtype=float)

        if times.ndim != 1 or times.size < 2:
            raise ValueError("times must be a 1-D array with at least two values.")
        if not np.all(np.isfinite(times)):
            raise ValueError("times must be finite.")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("times must be strictly increasing.")
        if not np.isfinite(theta) or not 0.0 <= float(theta) <= 1.0:
            raise ValueError("theta must lie in [0, 1].")

        theta = float(theta)
        initial_temperature = self._initial_temperature(initial_temperature)
        self._check_constant_storage()
        _validate_picard_options(picard_tolerance, picard_max_iterations)
        _validate_rannacher_steps(rannacher_steps)
        if rannacher_steps and theta >= 1.0:
            raise ValueError(
                "rannacher_steps requires theta < 1; backward Euler "
                "(theta = 1) needs no startup smoothing."
            )
        if rannacher_steps:
            return self._advance_rannacher(
                times,
                initial_temperature,
                theta=theta,
                rannacher_steps=int(rannacher_steps),
                linear_solver=linear_solver,
                solver_options=solver_options,
                permc_spec=permc_spec,
                picard_tolerance=picard_tolerance,
                picard_max_iterations=picard_max_iterations,
                check_residuals=check_residuals,
            )

        if self._needs_picard():
            return self._advance_picard_steps(
                times,
                initial_temperature,
                theta=theta,
                linear_solver=linear_solver,
                solver_options=solver_options,
                permc_spec=permc_spec,
                picard_tolerance=picard_tolerance,
                picard_max_iterations=picard_max_iterations,
                check_residuals=check_residuals,
            )

        conductivity = self._conductivity(initial_temperature)

        internal = self._internal(conductivity)
        periodic = periodic_conductances(self.cv, conductivity) or None
        capacitance = cell_thermal_capacitance(
            self.cv, self.density, self.specific_heat
        ).ravel()

        n_steps = times.size - 1
        temperatures = np.empty((times.size, *self.cv.shape), dtype=float)
        residual_norms = np.full(n_steps, np.nan, dtype=float)
        relative_residuals = np.full(n_steps, np.nan, dtype=float)
        iterations = np.zeros(n_steps, dtype=int)
        converged = np.ones(n_steps, dtype=bool)
        temperatures[0] = initial_temperature

        solver_name = str(linear_solver).lower()
        if solver_name != "direct" and solver_name not in (
            "cg",
            "gmres",
            "bicgstab",
            "minres",
        ):
            raise ValueError(
                "linear_solver must be 'direct', 'cg', 'gmres', 'bicgstab' "
                "or 'minres'."
            )
        if solver_options is None:
            solver_options = {}
        elif not isinstance(solver_options, dict):
            raise TypeError("solver_options must be a dictionary or None.")

        def assemble_at(time):
            """Assemble the steady operator and source at one time level."""
            boundary_conductances, boundary_temperatures, inward_fluxes = (
                assemble_boundary_inputs(
                    self.cv,
                    conductivity,
                    self.boundary_conditions,
                    time=time,
                )
            )

            return assemble_steady_conduction_system(
                self.cv,
                internal_conductances=internal,
                boundary_conductances=boundary_conductances or None,
                boundary_temperatures=boundary_temperatures or None,
                inward_heat_fluxes=inward_fluxes or None,
                periodic_conductances=periodic,
                volumetric_heat_generation=evaluate_source(
                    self.volumetric_heat_generation, self.cv, time
                ),
            )

        factor = None
        matrix = None
        cached_conduction = None
        cached_storage = None

        conduction_old, source_old = assemble_at(float(times[0]))

        for step in range(n_steps):
            time = float(times[step + 1])
            dt = float(times[step + 1] - times[step])

            conduction, source = assemble_at(time)

            storage = capacitance / dt
            old = temperatures[step].ravel()
            rhs = storage * old + theta * source

            if theta < 1.0:
                # The explicit part of the theta scheme carries the operator
                # and the source of the old level; this is what makes
                # theta = 0.5 second order for time-dependent data.
                rhs = (
                    rhs
                    - (1.0 - theta) * (conduction_old @ old)
                    + (1.0 - theta) * source_old
                )

            _check_theta_step_stability(capacitance, conduction_old, theta, dt)

            if solver_name == "direct":
                if permc_spec is None:
                    ordering = default_permc_spec(self.cv.shape)
                else:
                    ordering = permc_spec

                # The factor may be reused only if the assembled operator
                # is genuinely the same matrix.  The conduction entries are
                # compared exactly (a sum and an nnz count do not identify
                # a matrix), while the storage diagonal may differ within
                # floating-point noise, as it does for the step sizes of
                # np.linspace.
                same_conduction = (
                    cached_conduction is not None
                    and np.array_equal(conduction.data, cached_conduction[0])
                    and np.array_equal(conduction.indices, cached_conduction[1])
                    and np.array_equal(conduction.indptr, cached_conduction[2])
                )
                same_storage = cached_storage is not None and np.allclose(
                    storage, cached_storage, rtol=1e-12, atol=0.0
                )

                if factor is None or not (same_conduction and same_storage):
                    matrix = (
                        theta * conduction + diags(storage, format="csr")
                    ).tocsc()
                    factor = (
                        splu(matrix, permc_spec=ordering)
                        if ordering
                        else splu(matrix)
                    )
                    cached_conduction = (
                        conduction.data.copy(),
                        conduction.indices.copy(),
                        conduction.indptr.copy(),
                    )
                    cached_storage = storage.copy()

                solution = factor.solve(rhs)
            else:
                matrix = (
                    theta * conduction + diags(storage, format="csr")
                ).tocsr()
                linear = solve_iterative(
                    matrix, rhs, method=solver_name, **solver_options
                )
                solution = linear.solution
                iterations[step] = linear.iterations
                converged[step] = linear.converged

            if not np.all(np.isfinite(solution)):
                raise RuntimeError("The solver produced a non-finite solution.")

            if solver_name != "direct":
                # The Krylov solver already reports the true residual.
                residual_norms[step] = linear.residual_norm
                relative_residuals[step] = linear.relative_residual
            elif check_residuals:
                if matrix is None:
                    matrix = (
                        theta * conduction + diags(storage, format="csr")
                    ).tocsr()

                residual_norms[step] = np.linalg.norm(matrix @ solution - rhs)
                rhs_norm = float(np.linalg.norm(rhs))
                relative_residuals[step] = (
                    residual_norms[step] / rhs_norm
                    if rhs_norm > 0.0
                    else residual_norms[step]
                )
            temperatures[step + 1] = solution.reshape(self.cv.shape)
            conduction_old, source_old = conduction, source

        return TransientTimeSeriesResult(
            times=times,
            temperatures=temperatures,
            residual_norms=residual_norms,
            relative_residuals=relative_residuals,
            iterations=iterations,
            converged=converged,
        )

    def _advance_rannacher(
        self,
        times,
        initial_temperature,
        *,
        theta,
        rannacher_steps,
        linear_solver,
        solver_options,
        permc_spec,
        picard_tolerance,
        picard_max_iterations,
        check_residuals,
    ):
        """Advance with backward-Euler substeps over the first interval.

        The first caller interval is covered by ``rannacher_steps``
        backward-Euler substeps and the remaining intervals by the
        requested theta scheme, by delegating to :meth:`advance` twice.
        Delegation keeps the linear and Picard paths single-sourced;
        the startup costs only the extra assemblies of the substeps.
        """
        options = dict(
            linear_solver=linear_solver,
            solver_options=solver_options,
            permc_spec=permc_spec,
            picard_tolerance=picard_tolerance,
            picard_max_iterations=picard_max_iterations,
            check_residuals=check_residuals,
        )
        sub_times = np.linspace(times[0], times[1], rannacher_steps + 1)
        first = self.advance(
            sub_times, initial_temperature, theta=1.0, **options
        )
        rest = None
        if times.size > 2:
            rest = self.advance(
                times[1:], first.temperatures[-1], theta=theta, **options
            )
        return self._combine_rannacher_segments(first, rest, times)

    @staticmethod
    def _combine_rannacher_segments(first, rest, times):
        """Sample Rannacher segments at ``times`` and align diagnostics.

        The substeps of the first interval collapse onto its single
        caller step: residuals report the worst substep, iteration
        counts sum, and convergence requires every substep converged.
        """
        sub_steps = first.times.size - 1

        def worst(values):
            return np.nan if np.all(np.isnan(values)) else np.nanmax(values)

        def combine(first_values, rest_values, reduce_head):
            if first_values is None:
                return None
            head = reduce_head(np.asarray(first_values)[:sub_steps])
            tail = (
                np.asarray(rest_values)
                if rest_values is not None
                else np.empty(0, dtype=np.asarray(first_values).dtype)
            )
            return np.concatenate([[head], tail])

        temperatures = np.concatenate(
            [first.temperatures[:1], first.temperatures[-1:]], axis=0
        )
        if rest is not None:
            temperatures = np.concatenate(
                [temperatures, rest.temperatures[1:]], axis=0
            )

        def rest_field(name):
            return getattr(rest, name) if rest is not None else None

        return TransientTimeSeriesResult(
            times=times,
            temperatures=temperatures,
            residual_norms=combine(
                first.residual_norms, rest_field("residual_norms"), worst
            ),
            relative_residuals=combine(
                first.relative_residuals,
                rest_field("relative_residuals"),
                worst,
            ),
            iterations=combine(
                first.iterations,
                rest_field("iterations"),
                lambda values: int(np.sum(values)),
            ),
            converged=combine(
                first.converged,
                rest_field("converged"),
                lambda values: bool(np.all(values)),
            ),
        )

    def _advance_picard_steps(
        self,
        times,
        initial_temperature,
        *,
        theta=1.0,
        linear_solver="direct",
        solver_options=None,
        permc_spec=None,
        picard_tolerance=1e-8,
        picard_max_iterations=100,
        check_residuals=False,
    ):
        """Advance through ``times`` with a Picard iteration at every step.

        Each time step solves the theta-scheme balance with a fixed-point
        iteration on the new temperature level; the operator and source of
        the old level enter the explicit part, so ``theta = 0.5`` keeps
        second-order accuracy for time-dependent data here as well.  The
        volumetric source is evaluated at both ends of the interval.  The
        per-step diagnostics hold the Picard iteration count and its
        convergence flag; the true residual of the converged linear solve
        is reported by the iterative solvers and, for the direct solver,
        only when ``check_residuals`` is set (NaN otherwise).
        """
        n_steps = times.size - 1
        temperatures = np.empty((times.size, *self.cv.shape), dtype=float)
        temperatures[0] = initial_temperature
        residual_norms = np.full(n_steps, np.nan, dtype=float)
        relative_residuals = np.full(n_steps, np.nan, dtype=float)
        iterations = np.zeros(n_steps, dtype=int)
        converged = np.ones(n_steps, dtype=bool)

        solver_name = str(linear_solver).lower()
        if solver_name != "direct" and solver_name not in (
            "cg",
            "gmres",
            "bicgstab",
            "minres",
        ):
            raise ValueError(
                "linear_solver must be 'direct', 'cg', 'gmres', 'bicgstab' "
                "or 'minres'."
            )
        if solver_options is None:
            solver_options = {}
        elif not isinstance(solver_options, dict):
            raise TypeError("solver_options must be a dictionary or None.")

        capacitance = cell_thermal_capacitance(
            self.cv, self.density, self.specific_heat
        ).ravel()

        def assemble_at(temperature, time):
            """Assemble K and q at one time level from a temperature field."""
            conductivity = self._conductivity(temperature)
            internal = self._internal(conductivity)
            periodic = periodic_conductances(self.cv, conductivity) or None
            surface = _boundary_face_temperatures(self.cv, temperature)
            boundary_conductances, boundary_temperatures, inward_fluxes = (
                assemble_boundary_inputs(
                    self.cv,
                    conductivity,
                    self.boundary_conditions,
                    time=time,
                    surface_temperature=surface,
                )
            )

            return assemble_steady_conduction_system(
                self.cv,
                internal_conductances=internal,
                boundary_conductances=boundary_conductances or None,
                boundary_temperatures=boundary_temperatures or None,
                inward_heat_fluxes=inward_fluxes or None,
                periodic_conductances=periodic,
                volumetric_heat_generation=evaluate_source(
                    self.volumetric_heat_generation, self.cv, time
                ),
            )

        temperature = initial_temperature
        conduction_old, source_old = assemble_at(temperature, float(times[0]))

        for step in range(n_steps):
            time = float(times[step + 1])
            dt = float(times[step + 1] - times[step])
            storage = capacitance / dt
            old = temperatures[step].ravel()

            _check_theta_step_stability(capacitance, conduction_old, theta, dt)

            guess = temperature
            delta = np.inf
            for iteration in range(1, int(picard_max_iterations) + 1):
                conduction, source = assemble_at(guess, time)
                rhs = storage * old + theta * source

                if theta < 1.0:
                    rhs = (
                        rhs
                        - (1.0 - theta) * (conduction_old @ old)
                        + (1.0 - theta) * source_old
                    )

                matrix = (
                    theta * conduction + diags(storage, format="csr")
                ).tocsr()

                if solver_name == "direct":
                    if permc_spec is None:
                        ordering = default_permc_spec(self.cv.shape)
                    else:
                        ordering = permc_spec
                    matrix_csc = matrix.tocsc()
                    factor = (
                        splu(matrix_csc, permc_spec=ordering)
                        if ordering
                        else splu(matrix_csc)
                    )
                    solution = factor.solve(rhs)
                    linear = None
                else:
                    linear = solve_iterative(
                        matrix, rhs, method=solver_name, **solver_options
                    )
                    solution = linear.solution

                updated = solution.reshape(self.cv.shape)
                delta = float(np.max(np.abs(updated - guess)))
                guess = updated
                if delta <= picard_tolerance:
                    break

            if not np.all(np.isfinite(solution)):
                raise RuntimeError("The solver produced a non-finite solution.")

            temperature = guess
            temperatures[step + 1] = temperature
            if linear is not None:
                residual_norms[step] = linear.residual_norm
                relative_residuals[step] = linear.relative_residual
            elif check_residuals:
                residual_norms[step] = float(
                    np.linalg.norm(matrix @ solution - rhs)
                )
                rhs_norm = float(np.linalg.norm(rhs))
                relative_residuals[step] = (
                    residual_norms[step] / rhs_norm
                    if rhs_norm > 0.0
                    else residual_norms[step]
                )
            iterations[step] = iteration
            converged[step] = delta <= picard_tolerance
            conduction_old, source_old = conduction, source

        return TransientTimeSeriesResult(
            times=times,
            temperatures=temperatures,
            residual_norms=residual_norms,
            relative_residuals=relative_residuals,
            iterations=iterations,
            converged=converged,
        )

    def _step_assembly(
        self, conductivity, internal, periodic, time, surface_temperature=None
    ):
        """Assemble the steady conduction operator and source at one time."""
        boundary_conductances, boundary_temperatures, inward_fluxes = (
            assemble_boundary_inputs(
                self.cv,
                conductivity,
                self.boundary_conditions,
                time=time,
                surface_temperature=surface_temperature,
            )
        )

        return assemble_steady_conduction_system(
            self.cv,
            internal_conductances=internal,
            boundary_conductances=boundary_conductances or None,
            boundary_temperatures=boundary_temperatures or None,
            inward_heat_fluxes=inward_fluxes or None,
            periodic_conductances=periodic,
            volumetric_heat_generation=evaluate_source(
                self.volumetric_heat_generation, self.cv, time
            ),
        )

    def _boundary_and_source_are_constant(self):
        """True when the boundary data and the source cannot depend on time.

        Every built-in boundary condition uses the supplied time only to
        evaluate callable values, so checking the value attributes for
        callables settles the question.  A duck-typed custom condition may
        use the time argument inside its own methods, so it always counts
        as time-dependent here.
        """
        if callable(self.volumetric_heat_generation):
            return False

        for condition in self.boundary_conditions:
            if not isinstance(condition, _BUILTIN_BOUNDARY_TYPES):
                return False
            for name in (
                "temperature",
                "ambient_temperature",
                "heat_transfer_coefficient",
                "inward_heat_flux",
                "emissivity",
            ):
                if callable(getattr(condition, name, None)):
                    return False

        return True

    def advance_adaptive(
        self,
        t_end,
        initial_temperature,
        *,
        dt0=None,
        dt_min=0.0,
        dt_max=None,
        rtol=1e-3,
        atol=1e-6,
        safety=0.9,
        max_steps=10000,
        picard_tolerance=1e-8,
        picard_max_iterations=100,
    ):
        """Advance to ``t_end`` with automatic time-step control.

        Each trial step computes a backward-Euler and a Crank-Nicolson
        solution of the same step; their difference estimates the O(dt^2)
        local error of backward Euler and is conservative for the accepted
        Crank-Nicolson value.  The step is accepted when
        ``|T_cn - T_be| <= atol + rtol * max(|T_cn|, |T_be|)`` in every cell,
        and the next step size is scaled by ``err**-0.5`` (clipped to
        [0.2, 2.0] and by ``safety``).  Rejected steps are retried with a
        smaller step; the returned solution is the accepted Crank-Nicolson
        value.

        Boundary data and the volumetric source are evaluated at the end of
        the step for backward Euler and at the midpoint for Crank-Nicolson.

        A temperature-dependent conductivity or a :class:`Radiation`
        boundary adds a Picard fixed-point iteration over the trial step,
        controlled by ``picard_tolerance`` and ``picard_max_iterations``.
        Only the Crank-Nicolson system takes part in the iteration; the
        backward-Euler solution that enters the error estimate is computed
        once from the converged state.  With time-independent boundary data
        and source, the conduction operator is assembled once for the whole
        run instead of twice per trial step.
        """
        t_end = float(t_end)
        if not np.isfinite(t_end) or t_end <= 0.0:
            raise ValueError("t_end must be finite and positive.")
        if not np.isfinite(rtol) or rtol < 0.0:
            raise ValueError("rtol must be finite and non-negative.")
        if not np.isfinite(atol) or atol < 0.0:
            raise ValueError("atol must be finite and non-negative.")
        if not np.isfinite(safety) or not 0.0 < safety <= 1.0:
            raise ValueError("safety must lie in (0, 1].")
        if not np.isfinite(dt_min) or dt_min < 0.0:
            raise ValueError("dt_min must be finite and non-negative.")

        if dt_max is None:
            dt_max = t_end
        if not np.isfinite(dt_max) or dt_max <= 0.0:
            raise ValueError("dt_max must be finite and positive.")
        if dt_min > dt_max:
            raise ValueError("dt_min must not exceed dt_max.")

        if dt0 is None:
            dt = min(t_end / 100.0, dt_max)
        else:
            if not np.isfinite(dt0) or dt0 <= 0.0:
                raise ValueError("dt0 must be finite and positive.")
            dt = min(float(dt0), dt_max)

        if isinstance(max_steps, (bool, np.bool_)) or not isinstance(
            max_steps, (int, np.integer)
        ) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")
        _validate_picard_options(picard_tolerance, picard_max_iterations)

        nonlinear = self._needs_picard()
        initial_temperature = self._initial_temperature(initial_temperature)
        self._check_constant_storage()
        conductivity = self._conductivity(initial_temperature)
        internal = self._internal(conductivity)
        periodic = periodic_conductances(self.cv, conductivity) or None
        capacitance = cell_thermal_capacitance(
            self.cv, self.density, self.specific_heat
        ).ravel()

        # With time-independent boundary data and source the operator and
        # the source are the same at the end and at the midpoint of every
        # trial step, so they are assembled once for the whole run instead
        # of twice per trial.
        constant_operator = (
            not nonlinear and self._boundary_and_source_are_constant()
        )
        if constant_operator:
            conduction_constant, source_constant = self._step_assembly(
                conductivity, internal, periodic, 0.0
            )

        times = [0.0]
        fields = [initial_temperature.copy()]
        sizes = []
        errors = []

        t = 0.0
        old = initial_temperature.ravel().copy()
        attempts = 0

        while t < t_end - 1e-14 * max(1.0, t_end):
            attempts += 1
            if attempts > max_steps:
                raise RuntimeError(
                    "adaptive stepping did not reach t_end within "
                    f"max_steps={max_steps} attempts."
                )

            trial = min(dt, t_end - t, dt_max)
            t_new = t + trial
            storage = capacitance / trial

            if nonlinear:
                # Picard: the conductivity and any surface-temperature
                # dependent boundary (radiation) are linearised about the
                # current iterate of the new time level.  Only the
                # Crank-Nicolson system drives the iteration; backward Euler
                # enters just the error estimate below and is assembled and
                # factorised once, from the converged state.
                guess = old.copy()
                for _ in range(int(picard_max_iterations)):
                    state = guess.reshape(self.cv.shape)
                    conductivity = self._conductivity(state)
                    internal = self._internal(conductivity)
                    periodic = (
                        periodic_conductances(self.cv, conductivity) or None
                    )
                    surface = _boundary_face_temperatures(self.cv, state)

                    conduction_mid, source_mid = self._step_assembly(
                        conductivity, internal, periodic, t + 0.5 * trial,
                        surface_temperature=surface,
                    )

                    cn = splu(
                        (0.5 * conduction_mid + diags(storage, format="csr")).tocsc()
                    ).solve(
                        storage * old - 0.5 * (conduction_mid @ old) + source_mid
                    )

                    if not np.all(np.isfinite(cn)):
                        raise RuntimeError(
                            "The solver produced a non-finite solution."
                        )

                    delta = float(np.max(np.abs(cn - guess)))
                    guess = cn.copy()
                    if delta <= picard_tolerance:
                        break
                else:
                    raise RuntimeError(
                        "The Picard iteration did not converge within "
                        f"picard_max_iterations={picard_max_iterations}; "
                        "raise picard_max_iterations or relax "
                        "picard_tolerance."
                    )

                state = guess.reshape(self.cv.shape)
                conductivity = self._conductivity(state)
                internal = self._internal(conductivity)
                periodic = periodic_conductances(self.cv, conductivity) or None
                surface = _boundary_face_temperatures(self.cv, state)

                conduction_end, source_end = self._step_assembly(
                    conductivity, internal, periodic, t_new,
                    surface_temperature=surface,
                )

                be = splu(
                    (conduction_end + diags(storage, format="csr")).tocsc()
                ).solve(storage * old + source_end)

                if not np.all(np.isfinite(be)):
                    raise RuntimeError(
                        "The solver produced a non-finite solution."
                    )
            else:
                if constant_operator:
                    conduction_end = conduction_constant
                    source_end = source_constant
                    conduction_mid = conduction_constant
                    source_mid = source_constant
                else:
                    surface = _boundary_face_temperatures(
                        self.cv, old.reshape(self.cv.shape)
                    )

                    conduction_end, source_end = self._step_assembly(
                        conductivity, internal, periodic, t_new,
                        surface_temperature=surface,
                    )
                    conduction_mid, source_mid = self._step_assembly(
                        conductivity, internal, periodic, t + 0.5 * trial,
                        surface_temperature=surface,
                    )

                be_factor = splu(
                    (conduction_end + diags(storage, format="csr")).tocsc()
                )
                be = be_factor.solve(storage * old + source_end)

                cn_factor = splu(
                    (0.5 * conduction_mid + diags(storage, format="csr")).tocsc()
                )
                cn = cn_factor.solve(
                    storage * old - 0.5 * (conduction_mid @ old) + source_mid
                )

                if not (np.all(np.isfinite(be)) and np.all(np.isfinite(cn))):
                    raise RuntimeError(
                        "The solver produced a non-finite solution."
                    )

            scale = atol + rtol * np.maximum(np.abs(cn), np.abs(be))
            difference = np.abs(cn - be)
            error = float(
                np.max(
                    np.divide(
                        difference,
                        scale,
                        out=np.zeros_like(difference),
                        where=scale > 0.0,
                    )
                )
            )
            if scale.size > 0 and np.any((scale == 0.0) & (difference > 0.0)):
                error = np.inf

            if error <= 1.0:
                t = t_new
                old = cn
                times.append(t)
                fields.append(cn.reshape(self.cv.shape).copy())
                sizes.append(trial)
                errors.append(error)

            if np.isnan(error):
                raise RuntimeError("The error estimate became non-finite.")

            factor = 2.0 if error == 0.0 else safety * error ** (-0.5)
            if error <= 1.0:
                dt = trial * min(2.0, factor)
            else:
                dt = trial * max(0.2, min(1.0, factor))

                if trial <= dt_min:
                    raise RuntimeError(
                        "The error tolerance could not be met at "
                        f"dt_min={dt_min:g} s; relax rtol/atol or lower dt_min."
                    )

            if dt < dt_min:
                dt = dt_min

        return AdaptiveTimeSeriesResult(
            times=np.asarray(times, dtype=float),
            temperatures=np.asarray(fields, dtype=float),
            step_sizes=np.asarray(sizes, dtype=float),
            error_estimates=np.asarray(errors, dtype=float),
            rejected_steps=attempts - len(sizes),
        )

    def solve_steady(
        self,
        *,
        permc_spec=None,
        picard_tolerance=1e-8,
        picard_max_iterations=100,
    ):
        """Solve the steady conduction problem and return the temperature.

        A steady state has no time, so a callable (time-dependent) boundary
        value is rejected with a TypeError.  ``permc_spec`` selects the
        SuperLU ordering; ``None`` uses the mesh-dependent default.

        A temperature-dependent conductivity or a :class:`Radiation`
        boundary is solved by fixed-point (Picard) iteration to
        ``picard_tolerance`` on the largest temperature change.
        """
        for condition in self.boundary_conditions:
            for name in (
                "temperature",
                "ambient_temperature",
                "heat_transfer_coefficient",
                "inward_heat_flux",
                "emissivity",
            ):
                if callable(getattr(condition, name, None)):
                    raise TypeError(
                        f"{type(condition).__name__}.{name} is time-dependent; "
                        "a steady solve needs constant boundary data."
                    )

        if callable(self.volumetric_heat_generation):
            raise TypeError(
                "volumetric_heat_generation is time-dependent; a steady "
                "solve needs a constant source."
            )

        if self._needs_picard():
            result = self._picard_steady(
                self._steady_initial_temperature(),
                picard_tolerance=picard_tolerance,
                picard_max_iterations=picard_max_iterations,
                permc_spec=permc_spec,
            )
            if not result.converged:
                raise RuntimeError(
                    "The steady Picard iteration did not converge within "
                    f"{picard_max_iterations} iterations "
                    f"(last change {result.delta_temperature:.3e} K)."
                )
            return result.temperature

        return self._solve_steady_once(
            np.zeros(self.cv.shape), permc_spec=permc_spec
        )

    def _steady_initial_temperature(self):
        """Starting field for the nonlinear steady iteration.

        The mean of the constant boundary temperatures if every boundary
        condition carries one; otherwise the steady solution with the
        initial constant conductivity.
        """
        temperatures = []

        for condition in self.boundary_conditions:
            for name in ("temperature", "ambient_temperature"):
                value = getattr(condition, name, None)
                if value is not None and not callable(value):
                    temperatures.append(np.asarray(value, dtype=float).mean())

        if temperatures:
            return np.full(
                self.cv.shape, float(np.mean(temperatures)), dtype=float
            )

        return self._solve_steady_once(
            np.zeros(self.cv.shape), permc_spec=None
        )


__all__ = [
    "AdaptiveTimeSeriesResult",
    "ConductionProblem",
    "PicardResult",
    "evaluate_source",
    "internal_conductances",
    "periodic_conductances",
]
