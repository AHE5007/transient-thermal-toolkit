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
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from tat.boundary_conditions import (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
    _as_field,
    assemble_boundary_inputs,
    radiation_face_temperature,
)
from tat.fvm.assembly import (
    assemble_steady_conduction_system,
    cell_thermal_capacitance,
)
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    boundary_face_conductance,
    boundary_face_resistance_coefficient,
    internal_face_conductance,
    internal_face_resistance_coefficients,
    periodic_face_conductance,
    periodic_face_resistance_coefficients,
)
from tat.fvm.solver import (
    TransientTimeSeriesResult,
    _resolve_snapshot_steps,
    solve_transient_conduction_steps,
)
from tat.properties import (
    evaluate_property,
    evaluate_property_derivative,
    evaluate_property_enthalpy_difference,
)
from tat.solvers import (
    resolve_preconditioner,
    solve_iterative,
    solve_sparse_direct,
)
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


#: Nonlinear iteration strategies accepted by the drivers.  ``"auto"``
#: picks Newton when an analytic Jacobian is available (and the requested
#: linear solver suits a non-symmetric Jacobian), else Picard; a Newton
#: step that fails under ``"auto"`` falls back to Picard for that step.
_NONLINEAR_SOLVERS = ("auto", "newton", "picard")


def _validate_nonlinear_solver(nonlinear_solver):
    if nonlinear_solver not in _NONLINEAR_SOLVERS:
        raise ValueError(
            "nonlinear_solver must be 'auto', 'newton' or 'picard'."
        )


class _NonlinearStepFailure(RuntimeError):
    """A Newton step could not make progress (line search exhausted)."""

    def __init__(self, message, iterations=0):
        super().__init__(message)
        self.iterations = iterations


def _validate_linear_solver_choice(linear_solver, solver_options):
    """Validate a ``linear_solver``/``solver_options`` pair.

    Returns ``(solver_name, options)`` with the name lower-cased and the
    options copied into a fresh dict.  Mirrors the validation in
    :meth:`ConductionProblem.solve`.
    """
    solver_name = str(linear_solver).lower()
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
    if solver_options is None:
        options = {}
    elif not isinstance(solver_options, dict):
        raise TypeError("solver_options must be a dictionary or None.")
    else:
        options = dict(solver_options)
    if solver_name == "direct" and options:
        raise ValueError("solver_options are only used by iterative solvers.")
    return solver_name, options


def _newton_step(
    residual,
    jacobian,
    guess,
    tolerance,
    max_iterations,
    *,
    solve_linear,
    guard_positive=False,
):
    """Solve ``F(T) = 0`` by damped Newton iteration.

    ``residual`` and ``jacobian`` take and return flat vectors/matrices;
    ``solve_linear(matrix, rhs)`` returns the flat correction.  A trial
    step is accepted when the residual norm does not grow by more than a
    factor of ten (a watchdog rather than a strict Armijo rule, which
    stalls on the mildly non-monotone path of these problems), halving the
    step otherwise; property evaluations that raise count as rejection.
    With ``guard_positive`` the step is additionally capped so no
    temperature crosses zero (the radiation balance needs the sign of its
    ``T**4`` term to stay physical during iteration).

    Returns ``(temperature, iterations, delta, converged)`` with the same
    convergence criterion as the Picard drivers: the largest accepted
    correction at most ``tolerance``.  Raises :class:`_NonlinearStepFailure`
    when the line search cannot accept any step.
    """
    temperature = np.asarray(guess, dtype=float).ravel().copy()
    delta = np.inf
    converged = False
    iterations = 0

    if temperature.size == 0:
        return temperature, 0, 0.0, True

    for iteration in range(1, int(max_iterations) + 1):
        iterations = iteration
        residual_value = residual(temperature)
        correction = solve_linear(jacobian(temperature), -residual_value)

        if not np.all(np.isfinite(correction)):
            raise _NonlinearStepFailure(
                "The Newton iteration produced a non-finite correction.",
                iterations=iteration - 1,
            )

        residual_norm = float(np.linalg.norm(residual_value))
        step = 1.0
        if guard_positive:
            falling = correction < 0.0
            if np.any(falling) and np.all(temperature[falling] > 0.0):
                step = min(
                    step,
                    0.9 * float(np.min(-temperature[falling] / correction[falling])),
                )

        accepted = False
        for _ in range(40):
            trial = temperature + step * correction
            try:
                trial_norm = float(np.linalg.norm(residual(trial)))
            except Exception:
                trial_norm = np.inf
            if np.isfinite(trial_norm) and trial_norm <= 10.0 * residual_norm:
                accepted = True
                break
            step *= 0.5

        if not accepted:
            raise _NonlinearStepFailure(
                "The Newton line search could not reduce the residual.",
                iterations=iteration - 1,
            )

        temperature = trial
        delta = float(np.max(np.abs(step * correction)))
        if delta <= tolerance:
            converged = True
            break

    return temperature, iterations, delta, converged


def _drive_nonlinear_step(
    *,
    picard_sweep,
    residual,
    jacobian,
    solve_linear,
    guess,
    tolerance,
    max_iterations,
    method,
    nonlinear_solver,
    guard_positive,
    failure_context,
):
    """Drive one nonlinear iteration to convergence.

    ``picard_sweep(flat)`` performs one fixed-point sweep and returns
    ``(solution, info)``; ``residual``/``jacobian``/``solve_linear`` feed
    the Newton iteration.  With ``method="picard"`` the sweeps run to
    ``tolerance``.  With ``method="newton"`` Picard sweeps first prime the
    guess — undamped Newton from a far guess can cycle on strongly
    nonlinear steps, while Picard is contractive — until the change falls
    to 2% of its first value; Newton then finishes quadratically.  A failed
    Newton phase continues with Picard sweeps under ``"auto"`` and raises
    under an explicit ``"newton"``.

    Returns ``(solution, iterations, delta, converged, used_newton, info)``
    where ``info`` is the last Picard sweep's diagnostics dict (empty when
    Newton converged).
    """
    guess = np.asarray(guess, dtype=float).ravel().copy()
    delta = np.inf
    iterations = 0
    info = {}

    def sweep_once():
        nonlocal guess, delta, iterations, info
        solution, info = picard_sweep(guess)
        iterations += 1
        delta = (
            float(np.max(np.abs(solution - guess))) if guess.size else 0.0
        )
        guess = solution
        return delta <= tolerance

    if method == "picard":
        while iterations < max_iterations and not sweep_once():
            pass
        return guess, iterations, delta, delta <= tolerance, False, info

    # Picard priming phase.
    first_delta = None
    converged = False
    while iterations < max_iterations:
        converged = sweep_once()
        if first_delta is None:
            first_delta = delta
        if converged:
            return guess, iterations, delta, True, False, info
        if delta <= max(tolerance, 0.02 * first_delta):
            break
    else:
        if nonlinear_solver == "newton":
            raise RuntimeError(
                "The Newton iteration did not converge "
                f"{failure_context} within "
                f"picard_max_iterations={max_iterations} (last change "
                f"{delta:.3e} K). Relax picard_tolerance, raise "
                "picard_max_iterations, or use nonlinear_solver='picard'."
            )
        return guess, iterations, delta, False, False, info

    if iterations >= max_iterations:
        if nonlinear_solver == "newton":
            raise RuntimeError(
                "The Newton iteration did not converge "
                f"{failure_context} within "
                f"picard_max_iterations={max_iterations} (last change "
                f"{delta:.3e} K). Relax picard_tolerance, raise "
                "picard_max_iterations, or use nonlinear_solver='picard'."
            )
        return guess, iterations, delta, False, False, info

    # Newton phase with the remaining iteration budget.
    try:
        solution, newton_iterations, newton_delta, newton_converged = (
            _newton_step(
                residual,
                jacobian,
                guess,
                tolerance,
                max_iterations - iterations,
                solve_linear=solve_linear,
                guard_positive=guard_positive,
            )
        )
    except _NonlinearStepFailure as exc:
        iterations += exc.iterations
        if nonlinear_solver == "newton":
            raise RuntimeError(
                f"The Newton iteration failed {failure_context}: {exc} "
                "Relax picard_tolerance, raise picard_max_iterations, or "
                "use nonlinear_solver='picard'."
            ) from exc
    else:
        iterations += newton_iterations
        delta = newton_delta
        if newton_converged:
            return solution, iterations, delta, True, True, {}
        if nonlinear_solver == "newton":
            raise RuntimeError(
                "The Newton iteration did not converge "
                f"{failure_context} within "
                f"picard_max_iterations={max_iterations} (last change "
                f"{delta:.3e} K). Relax picard_tolerance, raise "
                "picard_max_iterations, or use nonlinear_solver='picard'."
            )
        if np.all(np.isfinite(solution)):
            guess = solution

    # ``"auto"`` fallback: continue Picard sweeps from the current guess.
    while iterations < max_iterations and not sweep_once():
        pass
    return guess, iterations, delta, delta <= tolerance, False, info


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

    def _check_constant_density(self):
        """Reject a temperature-dependent density in transient drivers.

        The enthalpy storage form ``rho * (H(T_new) - H(T_old))`` needs a
        constant density: with ``rho(T)`` the product ``rho(T) H(T)`` would
        depend on the arbitrary enthalpy reference.  A temperature-dependent
        specific heat is supported through the enthalpy form.
        """
        if hasattr(self.density, "evaluate"):
            raise TypeError(
                "A temperature-dependent density is not supported by the "
                "transient drivers: the enthalpy storage form needs a "
                "constant density (a temperature-dependent specific heat "
                "is supported)."
            )

    def _density_volume(self, temperature):
        """Cell density times volume, ``rho * V`` (density is T-independent)."""
        density = np.asarray(evaluate_property(self.density, temperature), dtype=float)
        if density.ndim == 0:
            density = np.full(self.cv.shape, float(density))
        if density.shape != self.cv.shape:
            raise ValueError(
                f"density must have shape {self.cv.shape}; got {density.shape}."
            )
        if not np.all(np.isfinite(density)) or np.any(density <= 0.0):
            raise ValueError("density must contain finite positive values.")
        return density * self.cv.cell_volumes

    def _specific_heat_field(self, temperature):
        """Specific heat evaluated at ``temperature``, as a cell field."""
        specific_heat = np.asarray(
            evaluate_property(self.specific_heat, temperature), dtype=float
        )
        if specific_heat.ndim == 0:
            specific_heat = np.full(self.cv.shape, float(specific_heat))
        if specific_heat.shape != self.cv.shape:
            raise ValueError(
                f"specific_heat must have shape {self.cv.shape}; "
                f"got {specific_heat.shape}."
            )
        if not np.all(np.isfinite(specific_heat)) or np.any(specific_heat <= 0.0):
            raise ValueError("specific_heat must contain finite positive values.")
        return specific_heat

    def _storage_residual(self, temperature_new, temperature_old, dt, density_volume):
        """Flat enthalpy storage rate ``rho V (H_new - H_old) / dt``."""
        difference = evaluate_property_enthalpy_difference(
            self.specific_heat, temperature_old, temperature_new
        )
        return (density_volume * difference / dt).ravel()

    def _storage_jacobian_diagonal(self, temperature_new, dt, density_volume):
        """Flat diagonal of ``d(storage)/dT_new``: ``rho V cp(T_new) / dt``."""
        specific_heat = self._specific_heat_field(temperature_new)
        return (density_volume * specific_heat / dt).ravel()

    def _secant_storage_coefficient(self, guess, old, dt, density_volume):
        """Storage diagonal of the Picard linearisation about ``guess``.

        The secant specific heat ``(H(guess) - H(old)) / (guess - old)``
        makes the linearised storage ``storage * (T_new - old)`` exact at
        the guess; at ``guess == old`` it falls back to ``cp(old)``.
        """
        if not self._specific_heat_is_dependent():
            specific_heat = self._specific_heat_field(old)
            return (density_volume * specific_heat / dt).ravel()

        difference = evaluate_property_enthalpy_difference(
            self.specific_heat, old, guess
        )
        effective = self._specific_heat_field(old)
        delta = np.asarray(guess, dtype=float) - np.asarray(old, dtype=float)
        np.divide(
            difference,
            delta,
            out=effective,
            where=delta != 0.0,
        )
        return (density_volume * effective / dt).ravel()

    def _conductivity(self, temperature):
        conductivity = evaluate_property(self.conductivity, temperature)

        if conductivity.ndim == 0:
            return float(conductivity)

        return conductivity

    def _conductivity_is_dependent(self):
        return hasattr(self.conductivity, "evaluate")

    def _specific_heat_is_dependent(self):
        return hasattr(self.specific_heat, "evaluate")

    def _needs_nonlinear(self):
        return (
            self._conductivity_is_dependent()
            or self._specific_heat_is_dependent()
            or any(
                getattr(condition, "needs_surface_temperature", False)
                for condition in self.boundary_conditions
            )
        )

    def _has_radiation(self):
        return any(
            isinstance(condition, Radiation)
            for condition in self.boundary_conditions
        )

    def _jacobian_available(self):
        """True when every boundary condition can be differentiated.

        Built-in conditions are differentiated analytically; a duck-typed
        condition with only ``flux_field`` (dispatched first by
        :func:`tat.boundary_conditions.assemble_boundary_inputs`) carries no
        temperature dependence.  A duck-typed condition exposing
        ``conductances`` may depend on temperature in an unknown way and
        rules the analytic Jacobian out.
        """
        for condition in self.boundary_conditions:
            if isinstance(condition, _BUILTIN_BOUNDARY_TYPES):
                continue
            if callable(getattr(condition, "flux_field", None)):
                continue
            return False
        return True

    def _resolve_nonlinear_method(self, requested, linear_solver_name="direct"):
        """Resolve ``nonlinear_solver`` to ``"newton"`` or ``"picard"``.

        An explicit ``"newton"`` that cannot be honoured raises instead of
        silently degrading; ``"auto"`` falls back to Picard when the
        Jacobian is unavailable or the requested linear solver assumes a
        symmetric operator (CG/MINRES) while the Newton Jacobian of a
        temperature-dependent conductivity is non-symmetric.
        """
        _validate_nonlinear_solver(requested)

        if requested == "picard":
            return "picard"

        symmetric_only = linear_solver_name in ("cg", "minres")
        available = self._jacobian_available()

        if requested == "newton":
            if not available:
                raise ValueError(
                    "nonlinear_solver='newton' needs an analytic Jacobian, "
                    "which a custom boundary condition with 'conductances' "
                    "method does not provide; use nonlinear_solver='picard' "
                    "or 'auto'."
                )
            if symmetric_only:
                raise ValueError(
                    "nonlinear_solver='newton' with linear_solver="
                    f"'{linear_solver_name}' is not supported: CG/MINRES "
                    "assume a symmetric operator but the Newton Jacobian "
                    "is non-symmetric for temperature-dependent "
                    "conductivity. Use linear_solver='direct', 'gmres' or "
                    "'bicgstab', or nonlinear_solver='picard'."
                )
            return "newton"

        if available and not symmetric_only:
            return "newton"
        return "picard"

    def _steady_system(self, temperature):
        """Assemble the steady operator and source at a temperature field."""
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

        return assemble_steady_conduction_system(
            self.cv,
            internal_conductances=self._internal(conductivity),
            boundary_conductances=boundary_conductances or None,
            boundary_temperatures=boundary_temperatures or None,
            inward_heat_fluxes=inward_fluxes or None,
            periodic_conductances=periodic_conductances(self.cv, conductivity)
            or None,
            volumetric_heat_generation=self.volumetric_heat_generation,
        )

    def _solve_steady_once(
        self, temperature, *, permc_spec=None, linear_solver="direct",
        solver_options=None,
    ):
        """One linearised steady solve at the given temperature iterate."""
        conduction, source = self._steady_system(temperature)

        if str(linear_solver).lower() != "direct":
            options, preconditioner = resolve_preconditioner(
                solver_options, conduction
            )
            linear = solve_iterative(
                conduction, source, method=str(linear_solver).lower(),
                M=preconditioner, **options,
            )
            if not linear.converged:
                raise RuntimeError(
                    "The iterative steady solve did not converge "
                    f"(info={linear.info}, "
                    f"iterations={linear.iterations})."
                )
            return linear.solution.reshape(self.cv.shape)

        ordering = (
            default_permc_spec(self.cv.shape) if permc_spec is None
            else permc_spec
        )
        linear = solve_sparse_direct(conduction, source, permc_spec=ordering)

        return linear.solution.reshape(self.cv.shape)

    def _nonlinear_steady(
        self,
        initial_temperature,
        *,
        tolerance,
        max_iterations,
        method,
        nonlinear_solver,
        permc_spec=None,
        linear_solver="direct",
        solver_options=None,
    ):
        """Solve ``Phi(T) = K(T) T - q(T) = 0`` by the shared nonlinear driver."""
        ordering = (
            default_permc_spec(self.cv.shape) if permc_spec is None
            else permc_spec
        )

        def picard_sweep(flat):
            updated = self._solve_steady_once(
                flat.reshape(self.cv.shape),
                permc_spec=permc_spec,
                linear_solver=linear_solver,
                solver_options=solver_options,
            )
            return updated.ravel(), {}

        def residual(flat):
            conduction, source = self._steady_system(
                flat.reshape(self.cv.shape)
            )
            return conduction @ flat - source

        def jacobian(flat):
            return self._flux_jacobian(flat.reshape(self.cv.shape))

        def solve_linear(matrix, rhs):
            if str(linear_solver).lower() != "direct":
                options, preconditioner = resolve_preconditioner(
                    solver_options, matrix
                )
                linear = solve_iterative(
                    matrix, rhs, method=str(linear_solver).lower(),
                    M=preconditioner, **options,
                )
                if not linear.converged:
                    raise RuntimeError(
                        "The iterative Jacobian solve did not converge "
                        f"(info={linear.info}, "
                        f"iterations={linear.iterations})."
                    )
                return linear.solution
            matrix_csc = matrix.tocsc()
            if ordering:
                return splu(matrix_csc, permc_spec=ordering).solve(rhs)
            return splu(matrix_csc).solve(rhs)

        solution, iterations, delta, converged, _, _ = _drive_nonlinear_step(
            picard_sweep=picard_sweep,
            residual=residual if method == "newton" else None,
            jacobian=jacobian if method == "newton" else None,
            solve_linear=solve_linear,
            guess=np.asarray(initial_temperature, dtype=float),
            tolerance=tolerance,
            max_iterations=max_iterations,
            method=method,
            nonlinear_solver=nonlinear_solver,
            guard_positive=self._has_radiation(),
            failure_context="for the steady solve",
        )

        return PicardResult(
            temperature=solution.reshape(self.cv.shape),
            iterations=iterations,
            delta_temperature=delta,
            converged=converged,
        )


    def solve(self, dt, n_steps, initial_temperature, **options):
        """Advance the problem ``n_steps`` time steps of length ``dt``.

        The operator is constant over the run, so this is the fast path.
        Use :meth:`advance` when boundary data or sources vary with time;
        a callable ``volumetric_heat_generation`` is rejected here for
        that reason.  A temperature-dependent conductivity, specific heat
        (through the enthalpy storage form) or a :class:`Radiation`
        boundary uses a nonlinear iteration at every step; pass
        ``nonlinear_solver`` (``"auto"``/``"newton"``/``"picard"``),
        ``picard_tolerance`` and ``picard_max_iterations`` as options to
        control it.  Remaining ``options`` are passed to
        :func:`tat.fvm.solver.solve_transient_conduction_steps` on the
        linear path.
        """
        nonlinear_solver = options.pop("nonlinear_solver", "auto")
        _validate_nonlinear_solver(nonlinear_solver)
        initial_temperature = self._initial_temperature(initial_temperature)
        self._check_constant_density()

        if callable(self.volumetric_heat_generation):
            raise TypeError(
                "volumetric_heat_generation is time-dependent; use "
                "advance(), which evaluates q(cv, t) at every time level."
            )

        if not self._needs_nonlinear():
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
            dt,
            n_steps,
            initial_temperature,
            nonlinear_solver=nonlinear_solver,
            **options,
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
        nonlinear_solver = options.pop("nonlinear_solver", "auto")
        _validate_nonlinear_solver(nonlinear_solver)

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

        method = self._resolve_nonlinear_method(nonlinear_solver, solver_name)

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

        density_volume = self._density_volume(initial_temperature)
        specific_heat_dependent = self._specific_heat_is_dependent()

        temperature = initial_temperature.copy()
        temperatures = np.empty((n_steps + 1, *self.cv.shape), dtype=float)
        temperatures[0] = temperature
        residual_norms = np.full(n_steps, np.nan, dtype=float)
        relative_residuals = np.full(n_steps, np.nan, dtype=float)
        iterations = np.zeros(n_steps, dtype=int)
        converged = np.ones(n_steps, dtype=bool)

        def assemble_at(field):
            """Assemble K and q at a temperature field (no time dependence)."""
            conductivity = self._conductivity(field)
            surface = _boundary_face_temperatures(self.cv, field)
            boundary_conductances, boundary_temperatures, inward_fluxes = (
                assemble_boundary_inputs(
                    self.cv,
                    conductivity,
                    self.boundary_conditions,
                    surface_temperature=surface,
                )
            )
            return assemble_steady_conduction_system(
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

        def solve_linear(matrix, rhs):
            if solver_name == "direct":
                matrix_csc = matrix.tocsc()
                factor = (
                    splu(matrix_csc, permc_spec=permc_spec)
                    if permc_spec
                    else splu(matrix_csc)
                )
                return factor.solve(rhs), None
            options, preconditioner = resolve_preconditioner(
                solver_options, matrix
            )
            linear = solve_iterative(
                matrix, rhs, method=solver_name, M=preconditioner, **options
            )
            return linear.solution, linear

        for step in range(n_steps):
            old_field = temperature
            old = old_field.ravel()
            capacitance_old = (
                density_volume * self._specific_heat_field(old_field)
            ).ravel()
            storage_constant = (
                capacitance_old / dt if not specific_heat_dependent else None
            )

            def picard_sweep(flat_guess):
                field = flat_guess.reshape(self.cv.shape)
                conduction, source = assemble_at(field)

                if theta < 0.5:
                    _check_theta_step_stability(
                        capacitance_old, conduction, theta, dt
                    )

                storage = (
                    storage_constant
                    if storage_constant is not None
                    else self._secant_storage_coefficient(
                        field, old_field, dt, density_volume
                    )
                )

                rhs = storage * old

                if theta < 1.0:
                    rhs = rhs - (1.0 - theta) * (conduction @ old)

                rhs = rhs + source

                matrix = (
                    theta * conduction + diags(storage, format="csr")
                ).tocsr()

                solution, linear = solve_linear(matrix, rhs)
                return solution, {
                    "linear": linear,
                    "matrix": matrix,
                    "rhs": rhs,
                }

            residual = None
            jacobian = None
            if method == "newton":

                def residual(flat):
                    conduction, source = assemble_at(flat.reshape(self.cv.shape))
                    value = self._storage_residual(
                        flat.reshape(self.cv.shape), old_field, dt, density_volume
                    ) + theta * (conduction @ flat - source)
                    if theta < 1.0:
                        value = value + (1.0 - theta) * (conduction @ old - source)
                    return value

                def jacobian(flat):
                    field = flat.reshape(self.cv.shape)
                    value = theta * self._flux_jacobian(field)
                    if theta < 1.0:
                        value = value + (1.0 - theta) * self._flux_jacobian(
                            field, reference=old_field
                        )
                    value = value + diags(
                        self._storage_jacobian_diagonal(
                            field, dt, density_volume
                        ),
                        format="csr",
                    )
                    return value.tocsr()

            solution, step_iterations, delta, step_converged, used_newton, info = (
                _drive_nonlinear_step(
                    picard_sweep=picard_sweep,
                    residual=residual,
                    jacobian=jacobian,
                    solve_linear=lambda m, r: solve_linear(m, r)[0],
                    guess=old,
                    tolerance=tolerance,
                    max_iterations=max_iterations,
                    method=method,
                    nonlinear_solver=nonlinear_solver,
                    guard_positive=self._has_radiation(),
                    failure_context=f"for step {step + 1}",
                )
            )

            if not np.all(np.isfinite(solution)):
                raise RuntimeError("The solver produced a non-finite solution.")

            temperature = solution.reshape(self.cv.shape)
            temperatures[step + 1] = temperature
            if used_newton:
                if solver_name != "direct" or check_residuals:
                    final_norm = float(np.linalg.norm(residual(solution)))
                    initial_norm = float(np.linalg.norm(residual(old)))
                    residual_norms[step] = final_norm
                    relative_residuals[step] = (
                        final_norm / initial_norm
                        if initial_norm > 0.0
                        else final_norm
                    )
            elif info.get("linear") is not None:
                linear = info["linear"]
                residual_norms[step] = linear.residual_norm
                relative_residuals[step] = linear.relative_residual
            elif check_residuals and "matrix" in info:
                residual_norms[step] = float(
                    np.linalg.norm(info["matrix"] @ solution - info["rhs"])
                )
                rhs_norm = float(np.linalg.norm(info["rhs"]))
                relative_residuals[step] = (
                    residual_norms[step] / rhs_norm
                    if rhs_norm > 0.0
                    else residual_norms[step]
                )
            iterations[step] = step_iterations
            converged[step] = step_converged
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
        nonlinear_solver="auto",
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
            conductivity or specific heat depends on temperature or a
            :class:`Radiation` boundary is present.
        nonlinear_solver : str
            ``"auto"`` (the default) uses Picard-primed Newton with the
            analytic Jacobian when available and falls back to Picard
            iteration when Newton fails; ``"picard"`` forces the
            fixed-point iteration.  A temperature-dependent specific heat
            enters through the enthalpy storage form
            ``rho (H(T_new) - H(T_old)) / dt`` in both.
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
        self._check_constant_density()
        _validate_picard_options(picard_tolerance, picard_max_iterations)
        _validate_nonlinear_solver(nonlinear_solver)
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
                nonlinear_solver=nonlinear_solver,
                check_residuals=check_residuals,
            )

        if self._needs_nonlinear():
            return self._advance_picard_steps(
                times,
                initial_temperature,
                theta=theta,
                linear_solver=linear_solver,
                solver_options=solver_options,
                permc_spec=permc_spec,
                picard_tolerance=picard_tolerance,
                picard_max_iterations=picard_max_iterations,
                nonlinear_solver=nonlinear_solver,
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
        cached_preconditioner = None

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
                # Rebuild a named preconditioner only when the operator
                # changes; with a constant operator (the usual case) one
                # hierarchy serves every step.
                same_operator = cached_preconditioner is not None and (
                    np.array_equal(matrix.data, cached_preconditioner[1])
                    and np.array_equal(matrix.indices, cached_preconditioner[2])
                    and np.array_equal(matrix.indptr, cached_preconditioner[3])
                )
                if not same_operator:
                    _, preconditioner = resolve_preconditioner(
                        solver_options, matrix
                    )
                    cached_preconditioner = (
                        preconditioner,
                        matrix.data.copy(),
                        matrix.indices.copy(),
                        matrix.indptr.copy(),
                    )
                else:
                    preconditioner = cached_preconditioner[0]
                linear = solve_iterative(
                    matrix,
                    rhs,
                    method=solver_name,
                    M=preconditioner,
                    **(
                        {
                            key: value
                            for key, value in solver_options.items()
                            if key not in ("preconditioner", "M")
                        }
                    ),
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
        nonlinear_solver,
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
            nonlinear_solver=nonlinear_solver,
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
        nonlinear_solver="auto",
        check_residuals=False,
    ):
        """Advance through ``times`` with a nonlinear iteration at every step.

        Each time step solves the theta-scheme balance with the shared
        nonlinear driver (Picard-primed Newton when available, Picard
        otherwise; see :func:`_drive_nonlinear_step`); the operator and
        source of the old level enter the explicit part, so ``theta = 0.5``
        keeps second-order accuracy for time-dependent data here as well.
        The volumetric source is evaluated at both ends of the interval.
        The per-step diagnostics hold the nonlinear iteration count and its
        convergence flag; the true residual of the converged linear solve
        is reported by the iterative solvers and, for the direct solver,
        only when ``check_residuals`` is set (NaN otherwise).  When Newton
        solves a step, the reported residual is the nonlinear residual
        instead, normalised by its value at the old level.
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
                "linear_solver must be 'direct', 'cg', 'gmres', 'bicgstab', "
                "or 'minres'."
            )
        if solver_options is None:
            solver_options = {}
        elif not isinstance(solver_options, dict):
            raise TypeError("solver_options must be a dictionary or None.")

        method = self._resolve_nonlinear_method(nonlinear_solver, solver_name)
        density_volume = self._density_volume(initial_temperature)
        specific_heat_dependent = self._specific_heat_is_dependent()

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

        def solve_linear(matrix, rhs):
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
                return factor.solve(rhs), None
            options, preconditioner = resolve_preconditioner(
                solver_options, matrix
            )
            linear = solve_iterative(
                matrix, rhs, method=solver_name, M=preconditioner, **options
            )
            return linear.solution, linear

        temperature = initial_temperature
        conduction_old, source_old = assemble_at(temperature, float(times[0]))

        for step in range(n_steps):
            time = float(times[step + 1])
            dt = float(times[step + 1] - times[step])
            old_field = temperature
            old = old_field.ravel()
            capacitance_old = (
                density_volume * self._specific_heat_field(old_field)
            ).ravel()
            storage_constant = (
                capacitance_old / dt if not specific_heat_dependent else None
            )
            phi_old = conduction_old @ old - source_old

            _check_theta_step_stability(capacitance_old, conduction_old, theta, dt)

            def picard_sweep(flat_guess):
                field = flat_guess.reshape(self.cv.shape)
                conduction, source = assemble_at(field, time)
                storage = (
                    storage_constant
                    if storage_constant is not None
                    else self._secant_storage_coefficient(
                        field, old_field, dt, density_volume
                    )
                )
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

                solution, linear = solve_linear(matrix, rhs)
                return solution, {
                    "linear": linear,
                    "matrix": matrix,
                    "rhs": rhs,
                }

            residual = None
            jacobian = None
            if method == "newton":

                def residual(flat):
                    field = flat.reshape(self.cv.shape)
                    conduction, source = assemble_at(field, time)
                    value = self._storage_residual(
                        field, old_field, dt, density_volume
                    ) + theta * (conduction @ flat - source)
                    if theta < 1.0:
                        value = value + (1.0 - theta) * phi_old
                    return value

                def jacobian(flat):
                    field = flat.reshape(self.cv.shape)
                    value = theta * self._flux_jacobian(field, time=time)
                    value = value + diags(
                        self._storage_jacobian_diagonal(
                            field, dt, density_volume
                        ),
                        format="csr",
                    )
                    return value.tocsr()

            solution, step_iterations, delta, step_converged, used_newton, info = (
                _drive_nonlinear_step(
                    picard_sweep=picard_sweep,
                    residual=residual,
                    jacobian=jacobian,
                    solve_linear=lambda m, r: solve_linear(m, r)[0],
                    guess=old,
                    tolerance=picard_tolerance,
                    max_iterations=picard_max_iterations,
                    method=method,
                    nonlinear_solver=nonlinear_solver,
                    guard_positive=self._has_radiation(),
                    failure_context=f"for step {step + 1}",
                )
            )

            if not np.all(np.isfinite(solution)):
                raise RuntimeError("The solver produced a non-finite solution.")

            temperature = solution.reshape(self.cv.shape)
            temperatures[step + 1] = temperature
            if used_newton:
                if solver_name != "direct" or check_residuals:
                    final_norm = float(np.linalg.norm(residual(solution)))
                    initial_norm = float(np.linalg.norm(residual(old)))
                    residual_norms[step] = final_norm
                    relative_residuals[step] = (
                        final_norm / initial_norm
                        if initial_norm > 0.0
                        else final_norm
                    )
            elif info.get("linear") is not None:
                linear = info["linear"]
                residual_norms[step] = linear.residual_norm
                relative_residuals[step] = linear.relative_residual
            elif check_residuals and "matrix" in info:
                residual_norms[step] = float(
                    np.linalg.norm(info["matrix"] @ solution - info["rhs"])
                )
                rhs_norm = float(np.linalg.norm(info["rhs"]))
                relative_residuals[step] = (
                    residual_norms[step] / rhs_norm
                    if rhs_norm > 0.0
                    else residual_norms[step]
                )
            iterations[step] = step_iterations
            converged[step] = step_converged
            conduction_old, source_old = assemble_at(temperature, time)

        return TransientTimeSeriesResult(
            times=times,
            temperatures=temperatures,
            residual_norms=residual_norms,
            relative_residuals=relative_residuals,
            iterations=iterations,
            converged=converged,
        )


    def _flux_jacobian(self, temperature, time=None, reference=None):
        """Jacobian of the steady flux residual ``Phi(T) = K(T) T - q(T)``.

        With ``reference=None`` this is ``dPhi/dT`` at ``temperature``.
        With a reference field ``U`` it is ``d[K(T) U - q(T)]/dT`` at
        ``temperature`` — the derivative the theta drivers need when their
        fixed point mixes the operator at the new level with the old
        temperature field.  A face conductance follows
        ``G = 1 / (a_p/k_p + a_n/k_n + R_c)`` with geometry-only
        coefficients ``a_p, a_n``, so ``dG/dT_p = G^2 a_p (dk_p/dT_p) / k_p^2``;
        contact resistance is constant and enters only through ``G``.
        Radiation is differentiated through the local surface balance by
        implicit differentiation.
        """
        cv = self.cv
        temperature = np.asarray(temperature, dtype=float)
        conductivity = np.asarray(
            evaluate_property(self.conductivity, temperature), dtype=float
        )
        if conductivity.ndim == 0:
            conductivity = np.full(cv.shape, float(conductivity))
        dk = np.asarray(
            evaluate_property_derivative(self.conductivity, temperature),
            dtype=float,
        )

        cell_ids = cv.cell_ids
        rows = []
        cols = []
        data = []

        def add_face_pair(p_ids, n_ids, pp, pn, np_, nn):
            # Same (row, col) layout as assemble_internal_conduction:
            # (p, p), (n, n), (p, n), (n, p).
            rows.extend((p_ids, n_ids, p_ids, n_ids))
            cols.extend((p_ids, n_ids, n_ids, p_ids))
            data.extend((pp.ravel(), nn.ravel(), pn.ravel(), np_.ravel()))

        def face_entries(conductance, dg_p, dg_n, t_p, t_n, u_p, u_n):
            if reference is None:
                delta = t_p - t_n
                return (
                    conductance + delta * dg_p,
                    -conductance + delta * dg_n,
                    -conductance - delta * dg_p,
                    conductance - delta * dg_n,
                )
            delta = u_p - u_n
            return (
                dg_p * delta,
                dg_n * delta,
                -dg_p * delta,
                -dg_n * delta,
            )

        internal = self._internal(conductivity)
        for axis in range(cv.ndim):
            p, n, _ = cv.internal_face_slices(axis)
            conductance = np.asarray(internal[axis], dtype=float)
            a_p, a_n = internal_face_resistance_coefficients(cv, axis)
            dg_p = conductance**2 * a_p * dk[p] / conductivity[p] ** 2
            dg_n = conductance**2 * a_n * dk[n] / conductivity[n] ** 2
            entries = face_entries(
                conductance,
                dg_p,
                dg_n,
                temperature[p],
                temperature[n],
                reference[p] if reference is not None else None,
                reference[n] if reference is not None else None,
            )
            add_face_pair(cell_ids[p].ravel(), cell_ids[n].ravel(), *entries)

        for axis, values in periodic_conductances(cv, conductivity).items():
            last, first, _, _ = cv.periodic_face_slices(axis)
            conductance = np.asarray(values, dtype=float)
            a_last, a_first = periodic_face_resistance_coefficients(cv, axis)
            dg_last = (
                conductance**2 * a_last * dk[last] / conductivity[last] ** 2
            )
            dg_first = (
                conductance**2 * a_first * dk[first] / conductivity[first] ** 2
            )
            entries = face_entries(
                conductance,
                dg_last,
                dg_first,
                temperature[last],
                temperature[first],
                reference[last] if reference is not None else None,
                reference[first] if reference is not None else None,
            )
            add_face_pair(cell_ids[last].ravel(), cell_ids[first].ravel(), *entries)

        diagonal = np.zeros(cell_ids.size, dtype=float)
        for condition in self.boundary_conditions:
            if isinstance(condition, (Insulated, HeatFlux)):
                continue
            if not isinstance(condition, _BUILTIN_BOUNDARY_TYPES):
                if callable(getattr(condition, "flux_field", None)):
                    continue
                raise ValueError(
                    "The analytic flux Jacobian is not available for "
                    f"{type(condition).__name__}."
                )

            axis, side = condition.axis, condition.side
            cell, face = cv.boundary_face_slices(axis, side)
            ids = cell_ids[cell].ravel()
            t_cell = temperature[cell]
            k_cell = conductivity[cell]
            a_b = boundary_face_resistance_coefficient(cv, axis, side)
            dk_cell = dk[cell]
            u_cell = reference[cell] if reference is not None else None

            if isinstance(condition, PrescribedTemperature):
                conductance = boundary_face_conductance(
                    cv, conductivity, axis, side
                )
                boundary_temperature = condition.temperature_field(cv, time)
                dg = conductance**2 * a_b * dk_cell / k_cell**2
                if reference is None:
                    contribution = conductance + (t_cell - boundary_temperature) * dg
                else:
                    contribution = dg * (u_cell - boundary_temperature)
            elif isinstance(condition, Convection):
                conductance = condition.conductances(cv, conductivity, time)
                ambient = condition.temperature_field(cv, time)
                dg = conductance**2 * a_b * dk_cell / k_cell**2
                if reference is None:
                    contribution = conductance + (t_cell - ambient) * dg
                else:
                    contribution = dg * (u_cell - ambient)
            else:  # Radiation
                conduction = boundary_face_conductance(
                    cv, conductivity, axis, side
                )
                face_temperature = radiation_face_temperature(
                    cv, condition, conductivity, t_cell, time
                )
                ambient = condition.temperature_field(cv, time)
                shape = np.shape(t_cell)
                emissivity = _as_field(
                    condition.emissivity, shape, "emissivity", time
                )
                epsilon_sigma = emissivity * condition.sigma
                area = cv.face_areas[axis][face]
                d_conduction = conduction**2 * a_b * dk_cell / k_cell**2
                balance_derivative = (
                    conduction
                    + 4.0 * epsilon_sigma * area * face_temperature**3
                )
                d_face = np.divide(
                    conduction + d_conduction * (t_cell - face_temperature),
                    balance_derivative,
                    out=np.zeros(shape, dtype=float),
                    where=balance_derivative != 0.0,
                )
                if reference is None:
                    contribution = (
                        4.0 * epsilon_sigma * area * face_temperature**3 * d_face
                    )
                else:
                    conductance = condition.conductances(
                        cv,
                        conductivity,
                        time,
                        surface_temperature=t_cell,
                    )
                    radiative = (
                        epsilon_sigma
                        * (ambient**2 + face_temperature**2)
                        * (ambient + face_temperature)
                    )
                    convection = radiative * area
                    d_radiative = (
                        area
                        * epsilon_sigma
                        * (
                            ambient**2
                            + 2.0 * ambient * face_temperature
                            + 3.0 * face_temperature**2
                        )
                        * d_face
                    )
                    d_conductance = conductance**2 * (
                        np.divide(
                            d_conduction,
                            conduction**2,
                            out=np.zeros(shape, dtype=float),
                            where=conduction != 0.0,
                        )
                        + np.divide(
                            d_radiative,
                            convection**2,
                            out=np.zeros(shape, dtype=float),
                            where=convection != 0.0,
                        )
                    )
                    contribution = d_conductance * (u_cell - ambient)

            np.add.at(
                diagonal, ids, np.asarray(contribution, dtype=float).ravel()
            )

        indices = np.arange(cell_ids.size)
        rows.append(indices)
        cols.append(indices)
        data.append(diagonal)

        return coo_matrix(
            (
                np.concatenate(data),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(cell_ids.size, cell_ids.size),
        ).tocsr()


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
        nonlinear_solver="auto",
    ):
        """Advance to ``t_end`` with automatic time-step control.

        Each trial step computes a backward-Euler and a Crank-Nicolson
        solution of the same step; their difference estimates the O(dt^2)
        local error of backward Euler and is conservative for the accepted
        Crank-Nicolson value when the active spectrum is resolved.  It is
        a heuristic controller rather than a rigorous local-error bound
        (see ``examples/adaptive_estimator_study.py`` and VERIFICATION.md
        section 6.9 for the analysis against step-doubling and embedded
        Runge-Kutta estimates).  The step is accepted when
        ``|T_cn - T_be| <= atol + rtol * max(|T_cn|, |T_be|)`` in every cell,
        and the next step size is scaled by ``err**-0.5`` (clipped to
        [0.2, 2.0] and by ``safety``).  Rejected steps are retried with a
        smaller step; the returned solution is the accepted Crank-Nicolson
        value.

        Boundary data and the volumetric source are evaluated at the end of
        the step for backward Euler and at the midpoint for Crank-Nicolson.

        A temperature-dependent conductivity or specific heat, or a
        :class:`Radiation` boundary, adds a nonlinear iteration over the
        trial step, controlled by ``picard_tolerance``,
        ``picard_max_iterations`` and ``nonlinear_solver`` (``"auto"``
        uses Picard-primed Newton when available).  Only the
        Crank-Nicolson system takes part in the iteration; the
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
        _validate_nonlinear_solver(nonlinear_solver)

        nonlinear = self._needs_nonlinear()
        method = (
            self._resolve_nonlinear_method(nonlinear_solver)
            if nonlinear
            else "picard"
        )
        initial_temperature = self._initial_temperature(initial_temperature)
        self._check_constant_density()
        conductivity = self._conductivity(initial_temperature)
        internal = self._internal(conductivity)
        periodic = periodic_conductances(self.cv, conductivity) or None
        density_volume = self._density_volume(initial_temperature)
        specific_heat_dependent = self._specific_heat_is_dependent()
        capacitance = (
            density_volume * self._specific_heat_field(initial_temperature)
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
                # Nonlinear iteration: the conductivity and any
                # surface-temperature dependent boundary (radiation) are
                # linearised about the current iterate of the new time
                # level, driven by the shared Picard-primed Newton driver.
                # Only the Crank-Nicolson system takes part in the
                # iteration; backward Euler enters just the error estimate
                # below and is assembled and factorised once, from the
                # converged state.
                old_field = old.reshape(self.cv.shape)
                t_mid = t + 0.5 * trial

                def assemble_mid(field):
                    conductivity_mid = self._conductivity(field)
                    internal_mid = self._internal(conductivity_mid)
                    periodic_mid = (
                        periodic_conductances(self.cv, conductivity_mid) or None
                    )
                    surface_mid = _boundary_face_temperatures(self.cv, field)
                    return self._step_assembly(
                        conductivity_mid,
                        internal_mid,
                        periodic_mid,
                        t_mid,
                        surface_temperature=surface_mid,
                    )

                def picard_sweep_cn(flat_guess):
                    field = flat_guess.reshape(self.cv.shape)
                    conduction_mid, source_mid = assemble_mid(field)
                    storage_sweep = (
                        storage
                        if not specific_heat_dependent
                        else self._secant_storage_coefficient(
                            field, old_field, trial, density_volume
                        )
                    )
                    cn = splu(
                        (
                            0.5 * conduction_mid
                            + diags(storage_sweep, format="csr")
                        ).tocsc()
                    ).solve(
                        storage_sweep * old
                        - 0.5 * (conduction_mid @ old)
                        + source_mid
                    )
                    return cn, {}

                residual_cn = None
                jacobian_cn = None
                if method == "newton":

                    def residual_cn(flat):
                        field = flat.reshape(self.cv.shape)
                        conduction_mid, source_mid = assemble_mid(field)
                        return self._storage_residual(
                            field, old_field, trial, density_volume
                        ) + 0.5 * (
                            (conduction_mid @ flat - source_mid)
                            + (conduction_mid @ old - source_mid)
                        )

                    def jacobian_cn(flat):
                        field = flat.reshape(self.cv.shape)
                        value = 0.5 * self._flux_jacobian(field, time=t_mid)
                        value = value + 0.5 * self._flux_jacobian(
                            field, time=t_mid, reference=old_field
                        )
                        value = value + diags(
                            self._storage_jacobian_diagonal(
                                field, trial, density_volume
                            ),
                            format="csr",
                        )
                        return value.tocsr()

                def solve_cn_linear(matrix, rhs):
                    return splu(matrix.tocsc()).solve(rhs)

                cn, _, _, cn_converged, _, _ = _drive_nonlinear_step(
                    picard_sweep=picard_sweep_cn,
                    residual=residual_cn,
                    jacobian=jacobian_cn,
                    solve_linear=solve_cn_linear,
                    guess=old,
                    tolerance=picard_tolerance,
                    max_iterations=picard_max_iterations,
                    method=method,
                    nonlinear_solver=nonlinear_solver,
                    guard_positive=self._has_radiation(),
                    failure_context="for an adaptive step",
                )

                if not cn_converged:
                    raise RuntimeError(
                        "The nonlinear iteration did not converge within "
                        f"picard_max_iterations={picard_max_iterations}; "
                        "raise picard_max_iterations or relax "
                        "picard_tolerance."
                    )

                if not np.all(np.isfinite(cn)):
                    raise RuntimeError(
                        "The solver produced a non-finite solution."
                    )

                guess = cn
                state = guess.reshape(self.cv.shape)
                conductivity = self._conductivity(state)
                internal = self._internal(conductivity)
                periodic = periodic_conductances(self.cv, conductivity) or None
                surface = _boundary_face_temperatures(self.cv, state)

                conduction_end, source_end = self._step_assembly(
                    conductivity, internal, periodic, t_new,
                    surface_temperature=surface,
                )

                storage_be = (
                    storage
                    if not specific_heat_dependent
                    else self._secant_storage_coefficient(
                        state, old_field, trial, density_volume
                    )
                )

                be = splu(
                    (conduction_end + diags(storage_be, format="csr")).tocsc()
                ).solve(storage_be * old + source_end)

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
        nonlinear_solver="auto",
        linear_solver="direct",
        solver_options=None,
    ):
        """Solve the steady conduction problem and return the temperature.

        A steady state has no time, so a callable (time-dependent) boundary
        value is rejected with a TypeError.  ``permc_spec`` selects the
        SuperLU ordering; ``None`` uses the mesh-dependent default.

        A temperature-dependent conductivity or a :class:`Radiation`
        boundary is solved by a nonlinear iteration to
        ``picard_tolerance`` on the largest temperature change:
        ``nonlinear_solver="auto"`` (the default) uses Picard-primed
        Newton with the analytic Jacobian when available, falling back to
        fixed-point (Picard) iteration when Newton fails; ``"newton"``
        raises on failure instead.

        For large systems ``linear_solver`` may be ``"cg"``, ``"gmres"``,
        ``"bicgstab"`` or ``"minres"`` with ``solver_options`` passed to
        the iterative solver - including ``{"preconditioner": "amg"}``
        for a PyAMG-preconditioned solve (optional ``tat[amg]`` extra),
        which keeps the iteration count essentially independent of mesh
        size in 3D.  ``permc_spec`` applies only to the direct solver.
        """
        _validate_nonlinear_solver(nonlinear_solver)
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

        solver_name, options = _validate_linear_solver_choice(
            linear_solver, solver_options
        )

        if self._needs_nonlinear():
            method = self._resolve_nonlinear_method(
                nonlinear_solver, solver_name
            )
            result = self._nonlinear_steady(
                self._steady_initial_temperature(),
                tolerance=picard_tolerance,
                max_iterations=picard_max_iterations,
                method=method,
                nonlinear_solver=nonlinear_solver,
                permc_spec=permc_spec,
                linear_solver=solver_name,
                solver_options=options,
            )
            if not result.converged:
                raise RuntimeError(
                    "The steady nonlinear iteration did not converge within "
                    f"{picard_max_iterations} iterations "
                    f"(last change {result.delta_temperature:.3e} K)."
                )
            return result.temperature

        return self._solve_steady_once(
            np.zeros(self.cv.shape),
            permc_spec=permc_spec,
            linear_solver=solver_name,
            solver_options=options,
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
