"""Fixed-step drivers for :class:`tat.models.ConductionProblem`.

Contains the assembly builders shared by the drivers
(:func:`evaluate_source`, :func:`internal_conductances`,
:func:`periodic_conductances`), the step-assembly helpers, and the
``_DriverMixin`` methods implementing ``solve``, ``advance`` and
``solve_steady`` (including the Rannacher startup segments).  Split
from the former monolithic ``tat/models.py`` (P2-11); import the
public names from :mod:`tat.models`.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

from tat.boundary_conditions import (
    assemble_boundary_inputs,
)
from tat.fvm.assembly import (
    assemble_steady_conduction_system,
    cell_thermal_capacitance,
)
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    internal_face_conductance,
)
from tat.fvm.solver import (
    TransientTimeSeriesResult,
    _resolve_snapshot_steps,
    _warn_unconverged_steps,
    solve_transient_conduction_steps,
)
from tat.nonlinear import (
    _BUILTIN_BOUNDARY_TYPES,
    _boundary_face_temperatures,
    _drive_nonlinear_step,
    _scalar_or_field,
    _validate_nonlinear_solver,
    _validate_picard_options,
    periodic_conductances,
)
from tat.properties import (
    evaluate_property,
)
from tat.solvers import (
    resolve_preconditioner,
    solve_iterative,
    solve_sparse_direct,
)
from tat.solvers.linear import default_permc_spec, validate_permc_spec


def evaluate_source(source, cv: ControlVolume, time: float) -> np.ndarray:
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


def internal_conductances(
    cv: ControlVolume,
    conductivity: float | np.ndarray,
    contact_resistance: dict | None = None,
) -> dict[int, np.ndarray]:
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


def _validate_contact_resistance(
    cv: ControlVolume, contact_resistance: dict | None
) -> None:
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


def _validate_linear_solver_choice(
    linear_solver: str, solver_options: dict | None
) -> tuple[str, dict]:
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


def _validate_rannacher_steps(rannacher_steps: int) -> None:
    if isinstance(rannacher_steps, (bool, np.bool_)) or not isinstance(
        rannacher_steps, (int, np.integer)
    ):
        raise TypeError("rannacher_steps must be an integer.")
    if rannacher_steps < 0:
        raise ValueError("rannacher_steps must be non-negative.")


def _check_theta_step_stability(
    capacitance: np.ndarray,
    conduction: csr_matrix,
    theta: float,
    dt: float,
) -> None:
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


class _DriverMixin:
    """``solve``/``advance``/``solve_steady`` drivers."""

    def _initial_temperature(
        self, initial_temperature: float | np.ndarray
    ) -> np.ndarray:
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

    def _conductivity(self, temperature: np.ndarray) -> float | np.ndarray:
        conductivity = evaluate_property(self.conductivity, temperature)

        if conductivity.ndim == 0:
            return float(conductivity)

        return conductivity

    def _internal(self, conductivity: float | np.ndarray) -> dict[int, np.ndarray]:
        return internal_conductances(
            self.cv, conductivity, self.contact_resistance
        )

    def _step_assembly(
        self,
        conductivity: float | np.ndarray,
        internal: dict,
        periodic: dict | None,
        time: float,
        surface_temperature: np.ndarray | None = None,
    ) -> tuple[csr_matrix, np.ndarray]:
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

    def _boundary_and_source_are_constant(self) -> bool:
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

    def _steady_system(self, temperature: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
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
        self,
        temperature: np.ndarray,
        *,
        permc_spec: str | None = None,
        linear_solver: str = "direct",
        solver_options: dict | None = None,
    ) -> np.ndarray:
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

    def _steady_initial_temperature(self) -> np.ndarray:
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

    def solve_steady(
        self,
        *,
        permc_spec: str | None = None,
        picard_tolerance: float = 1e-8,
        picard_max_iterations: int = 100,
        nonlinear_solver: str = "auto",
        linear_solver: str = "direct",
        solver_options: dict | None = None,
    ) -> np.ndarray:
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
        validate_permc_spec(permc_spec)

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

    def solve(
        self,
        dt: float,
        n_steps: int,
        initial_temperature: float | np.ndarray,
        **options: object,
    ) -> TransientTimeSeriesResult:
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
        validate_permc_spec(options.get("permc_spec"))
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

    def _solve_picard_steps(
        self,
        dt: float,
        n_steps: int,
        initial_temperature: float | np.ndarray,
        **options: object,
    ) -> TransientTimeSeriesResult:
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

            # The explicit half of the theta scheme must use the operator
            # assembled at the OLD field, K(T_old): using K at the
            # new-level guess instead (as this driver previously did)
            # makes the scheme only first-order in time for k(T) at any
            # theta < 1, however exactly the nonlinear iteration
            # converges.  phi_old is constant during the step, so it
            # enters the Picard right-hand side and the Newton residual
            # but not the Jacobian.  This mirrors _advance_picard_steps.
            phi_old = None
            if theta < 1.0:
                conduction_old, source_old = assemble_at(old_field)
                phi_old = conduction_old @ old - source_old
                if theta < 0.5:
                    _check_theta_step_stability(
                        capacitance_old, conduction_old, theta, dt
                    )

            def picard_sweep(flat_guess):
                field = flat_guess.reshape(self.cv.shape)
                conduction, source = assemble_at(field)

                storage = (
                    storage_constant
                    if storage_constant is not None
                    else self._secant_storage_coefficient(
                        field, old_field, dt, density_volume
                    )
                )

                rhs = storage * old + theta * source

                if theta < 1.0:
                    rhs = rhs - (1.0 - theta) * phi_old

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
                        value = value + (1.0 - theta) * phi_old
                    return value

                def jacobian(flat):
                    field = flat.reshape(self.cv.shape)
                    # phi_old does not depend on the new level, so the
                    # explicit half contributes nothing to d(residual)/dT.
                    value = theta * self._flux_jacobian(field)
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

        _warn_unconverged_steps(converged, "Nonlinear transient solve (solve)")

        return TransientTimeSeriesResult(
            times=t0 + dt * np.arange(n_steps + 1),
            temperatures=stored,
            residual_norms=residual_norms,
            relative_residuals=relative_residuals,
            iterations=iterations,
            converged=converged,
            snapshot_steps=snapshot_steps,
        )

    def advance(
        self,
        times: Sequence[float] | np.ndarray,
        initial_temperature: float | np.ndarray,
        *,
        theta: float = 1.0,
        linear_solver: str = "direct",
        solver_options: dict | None = None,
        permc_spec: str | None = None,
        picard_tolerance: float = 1e-8,
        picard_max_iterations: int = 100,
        nonlinear_solver: str = "auto",
        check_residuals: bool = False,
        rannacher_steps: int = 0,
    ) -> TransientTimeSeriesResult:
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
        if isinstance(theta, bool) or not isinstance(theta, Real):
            raise TypeError("theta must be a real number.")
        if not np.isfinite(theta) or not 0.0 <= float(theta) <= 1.0:
            raise ValueError("theta must lie in [0, 1].")

        theta = float(theta)
        # Shared solver-choice validation for every advance() path
        # (linear, nonlinear and Rannacher segments): an unknown solver
        # name, solver_options passed to the direct solver, or an
        # unknown permc_spec must raise here rather than be silently
        # ignored or surface as a raw SciPy error mid-run.
        linear_solver, solver_options = _validate_linear_solver_choice(
            linear_solver, solver_options
        )
        validate_permc_spec(permc_spec)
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

        if solver_name != "direct":
            _warn_unconverged_steps(
                converged, f"Iterative transient solve ({solver_name}, advance)"
            )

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
        times: Sequence[float] | np.ndarray,
        initial_temperature: float | np.ndarray,
        *,
        theta: float,
        rannacher_steps: int,
        linear_solver: str,
        solver_options: dict | None,
        permc_spec: str | None,
        picard_tolerance: float,
        picard_max_iterations: int,
        nonlinear_solver: str,
        check_residuals: bool,
    ) -> TransientTimeSeriesResult:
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
    def _combine_rannacher_segments(
        first: TransientTimeSeriesResult,
        rest: TransientTimeSeriesResult,
        times: Sequence[float] | np.ndarray,
    ) -> TransientTimeSeriesResult:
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
        times: Sequence[float] | np.ndarray,
        initial_temperature: float | np.ndarray,
        *,
        theta: float = 1.0,
        linear_solver: str = "direct",
        solver_options: dict | None = None,
        permc_spec: str | None = None,
        picard_tolerance: float = 1e-8,
        picard_max_iterations: int = 100,
        nonlinear_solver: str = "auto",
        check_residuals: bool = False,
    ) -> TransientTimeSeriesResult:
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

        # Same shared validation as advance() (which already ran it);
        # kept here so this private path is safe to call directly.
        solver_name, solver_options = _validate_linear_solver_choice(
            linear_solver, solver_options
        )
        validate_permc_spec(permc_spec)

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

        _warn_unconverged_steps(
            converged, "Nonlinear transient solve (advance)"
        )

        return TransientTimeSeriesResult(
            times=times,
            temperatures=temperatures,
            residual_norms=residual_norms,
            relative_residuals=relative_residuals,
            iterations=iterations,
            converged=converged,
        )
