"""Adaptive time-stepping driver for :class:`tat.models.ConductionProblem`.

The BE-CN difference indicator documented here is a heuristic
controller, not a rigorous local-error bound (see
``examples/adaptive_estimator_study.py`` and VERIFICATION.md
section 6.9).  Split from the former monolithic ``tat/models.py``
(P2-11); import the public names from :mod:`tat.models`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from tat.nonlinear import (
    _boundary_face_temperatures,
    _drive_nonlinear_step,
    _validate_nonlinear_solver,
    _validate_picard_options,
    periodic_conductances,
)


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
    def n_steps(self) -> int:
        return self.times.size - 1

    @property
    def final_temperature(self) -> np.ndarray:
        return self.temperatures[-1]


class _AdaptiveMixin:
    """``advance_adaptive`` driver."""

    def advance_adaptive(
        self,
        t_end: float,
        initial_temperature: float | np.ndarray,
        *,
        dt0: float | None = None,
        dt_min: float = 0.0,
        dt_max: float | None = None,
        rtol: float = 1e-3,
        atol: float = 1e-6,
        safety: float = 0.9,
        max_steps: int = 10000,
        picard_tolerance: float = 1e-8,
        picard_max_iterations: int = 100,
        nonlinear_solver: str = "auto",
    ) -> AdaptiveTimeSeriesResult:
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
