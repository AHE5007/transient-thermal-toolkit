"""Nonlinear iteration machinery for conduction solves.

Picard-primed Newton with the analytic flux Jacobian, the enthalpy
(storage) form for temperature-dependent ``cp``, and the
``_NonlinearMixin`` methods of :class:`tat.models.ConductionProblem`
that detect, resolve and drive the nonlinear iteration.  Split from
the former monolithic ``tat/models.py`` (P2-11); import the public
names from :mod:`tat.models`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from tat.boundary_conditions import (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
    _as_field,
    radiation_face_temperature,
)
from tat.fvm.assembly import _get_assembly_pattern
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    boundary_face_conductance,
    boundary_face_resistance_coefficient,
    internal_face_resistance_coefficients,
    periodic_face_conductance,
    periodic_face_resistance_coefficients,
)
from tat.properties import (
    evaluate_property,
    evaluate_property_derivative,
    evaluate_property_enthalpy_difference,
)
from tat.solvers import (
    resolve_preconditioner,
    solve_iterative,
)
from tat.solvers.linear import default_permc_spec

_BUILTIN_BOUNDARY_TYPES = (
    Convection,
    HeatFlux,
    Insulated,
    PrescribedTemperature,
    Radiation,
)


def _scalar_or_field(cv: ControlVolume, value: object, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=float)

    if value.ndim == 0:
        return float(value)

    if value.shape != cv.shape:
        raise ValueError(f"{name} must be scalar or have shape {cv.shape}.")

    return value


def periodic_conductances(
    cv: ControlVolume, conductivity: float | np.ndarray
) -> dict[int, np.ndarray]:
    """Conductances across the periodic seams, keyed by periodic axis."""
    conductivity = _scalar_or_field(cv, conductivity, "Conductivity")

    seams = {}

    for axis in range(cv.ndim):
        if cv.periodic_axes[axis]:
            seams[axis] = periodic_face_conductance(cv, conductivity, axis)

    return seams


def _boundary_face_temperatures(
    cv: ControlVolume, field: np.ndarray
) -> dict[tuple[int, str], np.ndarray]:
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


def _validate_nonlinear_solver(nonlinear_solver: str) -> None:
    if nonlinear_solver not in _NONLINEAR_SOLVERS:
        raise ValueError(
            "nonlinear_solver must be 'auto', 'newton' or 'picard'."
        )


class _NonlinearStepFailure(RuntimeError):
    """A Newton step could not make progress (line search exhausted)."""

    def __init__(self, message: str, iterations: int = 0) -> None:
        super().__init__(message)
        self.iterations = iterations


def _newton_step(
    residual: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], csr_matrix],
    guess: np.ndarray,
    tolerance: float,
    max_iterations: int,
    *,
    solve_linear: Callable[[csr_matrix, np.ndarray], np.ndarray],
    guard_positive: bool = False,
) -> tuple[np.ndarray, int, float, bool]:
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
    picard_sweep: Callable[[np.ndarray], tuple[np.ndarray, dict]],
    residual: Callable[[np.ndarray], np.ndarray] | None,
    jacobian: Callable[[np.ndarray], csr_matrix] | None,
    solve_linear: Callable[[csr_matrix, np.ndarray], np.ndarray],
    guess: np.ndarray,
    tolerance: float,
    max_iterations: int,
    method: str,
    nonlinear_solver: str,
    guard_positive: bool,
    failure_context: str,
) -> tuple[np.ndarray, int, float, bool, bool, dict]:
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


def _validate_picard_options(
    picard_tolerance: float, picard_max_iterations: int
) -> None:
    if not np.isfinite(picard_tolerance) or picard_tolerance <= 0.0:
        raise ValueError("picard_tolerance must be finite and positive.")
    if isinstance(picard_max_iterations, (bool, np.bool_)) or not isinstance(
        picard_max_iterations, (int, np.integer)
    ) or picard_max_iterations < 1:
        raise ValueError("picard_max_iterations must be a positive integer.")


@dataclass
class PicardResult:
    """Result of the nonlinear (Picard) steady solve."""

    temperature: np.ndarray
    iterations: int
    delta_temperature: float
    converged: bool


class _NonlinearMixin:
    """Nonlinear detection/resolution and the flux Jacobian."""

    def _check_constant_density(self) -> None:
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

    def _density_volume(self, temperature: np.ndarray) -> np.ndarray:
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

    def _specific_heat_field(self, temperature: np.ndarray) -> np.ndarray:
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

    def _storage_residual(
        self,
        temperature_new: np.ndarray,
        temperature_old: np.ndarray,
        dt: float,
        density_volume: np.ndarray,
    ) -> np.ndarray:
        """Flat enthalpy storage rate ``rho V (H_new - H_old) / dt``."""
        difference = evaluate_property_enthalpy_difference(
            self.specific_heat, temperature_old, temperature_new
        )
        return (density_volume * difference / dt).ravel()

    def _storage_jacobian_diagonal(
        self, temperature_new: np.ndarray, dt: float, density_volume: np.ndarray
    ) -> np.ndarray:
        """Flat diagonal of ``d(storage)/dT_new``: ``rho V cp(T_new) / dt``."""
        specific_heat = self._specific_heat_field(temperature_new)
        return (density_volume * specific_heat / dt).ravel()

    def _secant_storage_coefficient(
        self,
        guess: np.ndarray,
        old: np.ndarray,
        dt: float,
        density_volume: np.ndarray,
    ) -> np.ndarray:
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

    def _conductivity_is_dependent(self) -> bool:
        return hasattr(self.conductivity, "evaluate")

    def _specific_heat_is_dependent(self) -> bool:
        return hasattr(self.specific_heat, "evaluate")

    def _needs_nonlinear(self) -> bool:
        return (
            self._conductivity_is_dependent()
            or self._specific_heat_is_dependent()
            or any(
                getattr(condition, "needs_surface_temperature", False)
                for condition in self.boundary_conditions
            )
        )

    def _has_radiation(self) -> bool:
        return any(
            isinstance(condition, Radiation)
            for condition in self.boundary_conditions
        )

    def _jacobian_available(self) -> bool:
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

    def _resolve_nonlinear_method(
        self, requested: str, linear_solver_name: str = "direct"
    ) -> str:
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

    def _nonlinear_steady(
        self,
        initial_temperature: np.ndarray,
        *,
        tolerance: float,
        max_iterations: int,
        method: str,
        nonlinear_solver: str,
        permc_spec: str | None = None,
        linear_solver: str = "direct",
        solver_options: dict | None = None,
    ) -> PicardResult:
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

    def _flux_jacobian(
        self,
        temperature: np.ndarray,
        time: float | None = None,
        reference: np.ndarray | None = None,
    ) -> csr_matrix:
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

        # Cached CSR pattern (assembly.py): face values accumulate
        # directly into CSR storage in the same per-entry order the
        # former COO emission summed them, so results are unchanged.
        internal = self._internal(conductivity)
        periodic = periodic_conductances(cv, conductivity)
        pattern = _get_assembly_pattern(
            cv,
            "full",
            internal_axes=tuple(internal),
            periodic_axes=tuple(periodic),
            diagonal="all",
        )
        data = np.zeros(pattern.nnz, dtype=float)

        def add_face_pair(slots, pp, nn, pn, np_):
            # Same (row, col) layout as assemble_internal_conduction:
            # (p, p), (n, n), (p, n), (n, p).
            slot_pp, slot_nn, slot_pn, slot_np = slots
            data[slot_pp] += np.asarray(pp, dtype=float).ravel()
            data[slot_nn] += np.asarray(nn, dtype=float).ravel()
            data[slot_pn] += np.asarray(pn, dtype=float).ravel()
            data[slot_np] += np.asarray(np_, dtype=float).ravel()

        def face_entries(conductance, dg_p, dg_n, t_p, t_n, u_p, u_n):
            # Returns ((p, p), (n, n), (p, n), (n, p)) entries.
            if reference is None:
                delta = t_p - t_n
                return (
                    conductance + delta * dg_p,
                    conductance - delta * dg_n,
                    -conductance + delta * dg_n,
                    -conductance - delta * dg_p,
                )
            delta = u_p - u_n
            return (
                dg_p * delta,
                -dg_n * delta,
                dg_n * delta,
                -dg_p * delta,
            )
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
            add_face_pair(pattern.internal_slots[axis], *entries)

        for axis, values in periodic.items():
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
            add_face_pair(pattern.periodic_slots[axis], *entries)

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

        data[pattern.diagonal_slots] += diagonal

        return pattern.matrix(data)
