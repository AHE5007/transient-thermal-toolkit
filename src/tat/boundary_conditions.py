"""Boundary conditions expressed in terms of face conductances.

The finite-volume assembly takes two dictionaries: a conductance and a
temperature for every boundary face group.  The objects in this module
produce those dictionaries from the physical description a user writes
down (a prescribed temperature, a heat flux, or a convection coefficient).

A boundary value may be a scalar, a face-shaped array, or a callable of
time ``f(t)`` returning either.  Time-dependent data are evaluated only
when a time is supplied to :func:`assemble_boundary_inputs` (or through
:meth:`tat.models.ConductionProblem.solve`), so a time-independent problem
is unaffected.

Dispatch is duck-typed: any object exposing ``axis``, ``side`` and the
appropriate ``conductances`` / ``temperature_field`` / ``flux_field``
methods participates, so a user-defined boundary condition needs no
change to this module.
"""

from __future__ import annotations

import numpy as np

from tat.fvm.face_flux import boundary_face_conductance


def _boundary_shape(cv, axis, side):
    cell, face = cv.boundary_face_slices(axis, side)
    return cv.face_areas[axis][face].shape


def _as_field(value, shape, name, time=None):
    if callable(value):
        if time is None:
            raise ValueError(
                f"{name} is callable but no time was supplied to evaluate it."
            )
        value = value(time)

    value = np.asarray(value, dtype=float)

    if value.ndim == 0:
        return np.full(shape, float(value))

    if value.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}.")

    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain finite values.")

    return value


def _validate_position(axis, side):
    if side not in ("lower", "upper"):
        raise ValueError("side must be 'lower' or 'upper'.")
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an integer.")
    if axis < 0:
        raise ValueError("axis must be non-negative.")


class PrescribedTemperature:
    """Dirichlet condition: hold a boundary face at a given temperature.

    ``temperature`` may be a scalar, a face-shaped array, or a callable
    ``f(t)`` returning either.
    """

    def __init__(self, axis, side, temperature):
        _validate_position(axis, side)
        self.axis = axis
        self.side = side
        self.temperature = temperature

    def conductances(self, cv, conductivity, time=None):
        return boundary_face_conductance(cv, conductivity, self.axis, self.side)

    def temperature_field(self, cv, time=None):
        return _as_field(
            self.temperature,
            _boundary_shape(cv, self.axis, self.side),
            "Boundary temperature",
            time,
        )


class Convection:
    """Robin condition: q = h (T_inf - T_face) into the domain.

    ``heat_transfer_coefficient`` and ``ambient_temperature`` may each be a
    scalar, a face-shaped array, or a callable ``f(t)``.
    """

    def __init__(self, axis, side, heat_transfer_coefficient, ambient_temperature):
        _validate_position(axis, side)
        self.axis = axis
        self.side = side
        self.heat_transfer_coefficient = heat_transfer_coefficient
        self.ambient_temperature = ambient_temperature

    def conductances(self, cv, conductivity, time=None):
        # Two resistances in series: conduction to the face and convection
        # from the fluid to that face.
        shape = _boundary_shape(cv, self.axis, self.side)
        area = cv.face_areas[self.axis][
            cv.boundary_face_slices(self.axis, self.side)[1]
        ]
        h = _as_field(self.heat_transfer_coefficient, shape, "h", time)
        if np.any(h < 0.0):
            raise ValueError("The heat transfer coefficient must be non-negative.")

        conduction = boundary_face_conductance(
            cv, conductivity, self.axis, self.side
        )

        convection = h * area

        with np.errstate(divide="ignore", invalid="ignore"):
            series = conduction * convection / (conduction + convection)

        # A zero conductance on either side means no heat flows through
        # that path, so the series conductance is zero there.
        return np.where(
            (conduction > 0.0) & (convection > 0.0),
            series,
            0.0,
        )

    def temperature_field(self, cv, time=None):
        return _as_field(
            self.ambient_temperature,
            _boundary_shape(cv, self.axis, self.side),
            "Ambient temperature",
            time,
        )


class HeatFlux:
    """Neumann condition: a prescribed inward heat flux [W/m^2].

    ``inward_heat_flux`` may be a scalar, a face-shaped array, or a callable
    ``f(t)``.
    """

    def __init__(self, axis, side, inward_heat_flux):
        _validate_position(axis, side)
        self.axis = axis
        self.side = side
        self.inward_heat_flux = inward_heat_flux

    def flux_field(self, cv, time=None):
        return _as_field(
            self.inward_heat_flux,
            _boundary_shape(cv, self.axis, self.side),
            "Inward heat flux",
            time,
        )


def _solve_radiation_face(conduction, adjacent, ambient, epsilon_sigma, area):
    """Solve ``Gc (T_cell - T_face) = eps sigma A (T_face^4 - T_inf^4)``.

    ``conduction`` is the face conductance [W/K] between the adjacent cell
    and the boundary face, ``adjacent`` the adjacent-cell temperature and
    ``ambient`` the radiative-environment temperature.  Vectorised Newton
    iteration starting from the adjacent-cell temperature; the residual is
    a heat rate [W] on both sides.
    """
    face_temperature = np.array(adjacent, dtype=float, copy=True)
    coefficient = epsilon_sigma * area

    for _ in range(60):
        residual = conduction * (adjacent - face_temperature) - coefficient * (
            face_temperature**4 - ambient**4
        )
        derivative = -conduction - 4.0 * coefficient * face_temperature**3
        step = np.divide(
            residual,
            derivative,
            out=np.zeros_like(residual),
            where=derivative != 0.0,
        )
        face_temperature = face_temperature - step
        if np.max(np.abs(step)) <= 1e-13 * max(
            1.0, float(np.max(np.abs(face_temperature)))
        ):
            break

    if not np.all(np.isfinite(face_temperature)):
        raise RuntimeError(
            "The radiation surface balance did not converge to a "
            "finite temperature."
        )

    return face_temperature


def radiation_face_temperature(cv, condition, conductivity, adjacent, time=None):
    """True boundary-face temperature of a :class:`Radiation` condition.

    Solves the local conduction-radiation balance at every face of the
    condition for the given adjacent-cell temperatures.  Used by the
    nonlinear drivers to differentiate the radiative flux.
    """
    shape = _boundary_shape(cv, condition.axis, condition.side)
    area = cv.face_areas[condition.axis][
        cv.boundary_face_slices(condition.axis, condition.side)[1]
    ]
    emissivity = _as_field(condition.emissivity, shape, "emissivity", time)
    ambient = _as_field(
        condition.ambient_temperature, shape, "Ambient temperature", time
    )
    adjacent = _as_field(adjacent, shape, "surface temperature")
    conduction = boundary_face_conductance(
        cv, conductivity, condition.axis, condition.side
    )
    return _solve_radiation_face(
        conduction, adjacent, ambient, emissivity * condition.sigma, area
    )


class Radiation:
    """Linearised radiation boundary: q = eps sigma (T_inf^4 - T_face^4) inward.

    The net radiative flux is linearised about the true face temperature as
    ``h_rad (T_inf - T_face)`` with
    ``h_rad = eps sigma (T_inf^2 + T_face^2) (T_inf + T_face)``.
    ``conductances`` places the radiation resistance in series with the
    conduction resistance to the boundary face, as in :class:`Convection`.

    ``surface_temperature``, when supplied, is the temperature of the cell
    adjacent to this face (that is what the ``ConductionProblem`` drivers
    pass from the nonlinear outer iteration).  ``conductances`` first
    solves the local surface balance

        G_c (T_cell - T_face) = eps sigma A (T_face^4 - T_inf^4)

    for the true face temperature ``T_face`` (a few vectorised Newton
    iterations) and evaluates ``h_rad`` there, so the linearised flux is
    exact at convergence of the outer iteration.  Without a supplied value
    the linearisation starts from ``T_face = T_inf`` (zero net flux).

    ``emissivity`` and ``ambient_temperature`` may each be a scalar, a
    face-shaped array, or a callable ``f(t)``.
    """

    needs_surface_temperature = True

    def __init__(self, axis, side, emissivity, ambient_temperature,
                 sigma=5.670374419e-8):
        _validate_position(axis, side)
        self.axis = axis
        self.side = side
        self.emissivity = emissivity
        self.ambient_temperature = ambient_temperature
        self.sigma = float(sigma)

    def conductances(self, cv, conductivity, time=None,
                     surface_temperature=None):
        shape = _boundary_shape(cv, self.axis, self.side)
        area = cv.face_areas[self.axis][
            cv.boundary_face_slices(self.axis, self.side)[1]
        ]

        emissivity = _as_field(self.emissivity, shape, "emissivity", time)
        if np.any(emissivity < 0.0) or np.any(emissivity > 1.0):
            raise ValueError("emissivity must lie in [0, 1].")

        ambient = self.temperature_field(cv, time)

        if surface_temperature is None:
            adjacent = ambient
        else:
            adjacent = _as_field(
                surface_temperature, shape, "surface temperature"
            )

        conduction = boundary_face_conductance(
            cv, conductivity, self.axis, self.side
        )

        # Solve the local surface balance between conduction and radiation
        # for the true face temperature T_face, starting from the supplied
        # cell-centre temperature.  This is what makes the linearised flux
        # exact at convergence of the nonlinear outer iteration.
        face_temperature = _solve_radiation_face(
            conduction,
            adjacent,
            ambient,
            emissivity * self.sigma,
            area,
        )

        radiative = (
            emissivity
            * self.sigma
            * (ambient**2 + face_temperature**2)
            * (ambient + face_temperature)
        )
        convection = radiative * area

        with np.errstate(divide="ignore", invalid="ignore"):
            series = conduction * convection / (conduction + convection)

        return np.where(
            (conduction > 0.0) & (convection > 0.0),
            series,
            0.0,
        )

    def temperature_field(self, cv, time=None):
        return _as_field(
            self.ambient_temperature,
            _boundary_shape(cv, self.axis, self.side),
            "Ambient temperature",
            time,
        )


class Insulated:
    """Adiabatic boundary: no conductance and no flux."""

    def __init__(self, axis, side):
        _validate_position(axis, side)
        self.axis = axis
        self.side = side


def _supports(condition, name):
    return callable(getattr(condition, name, None))


def assemble_boundary_inputs(
    cv, conductivity, conditions, time=None, surface_temperature=None
):
    """Turn a sequence of boundary condition objects into solver inputs.

    Parameters
    ----------
    time : float, optional
        Time at which callable boundary data are evaluated.  A callable
        boundary value requires an explicit time.
    surface_temperature : dict, optional
        Maps ``(axis, side)`` to the temperature of the cell adjacent to
        that face, used to linearise radiation conditions (the true face
        temperature is obtained from the local conduction-radiation
        balance).  Conditions that do not need it ignore it.

    Returns
    -------
    boundary_conductances : dict
        Keys are ``(axis, side)``.
    boundary_temperatures : dict
        Keys are ``(axis, side)``; only for conditions that have one.
    inward_heat_fluxes : dict
        Keys are ``(axis, side)``; only for prescribed-flux conditions.
    """
    boundary_conductances = {}
    boundary_temperatures = {}
    inward_heat_fluxes = {}
    periodic_axes = tuple(cv.periodic_axes)
    # Every face may carry at most one condition, Insulated included.
    # Recording insulated keys too makes duplicate detection independent
    # of condition order (previously [Insulated, PrescribedTemperature]
    # silently took the second condition, the reverse order raised).
    seen_keys = set()

    for condition in conditions:
        if not hasattr(condition, "axis") or not hasattr(condition, "side"):
            raise TypeError(
                f"Unsupported boundary condition {type(condition).__name__}: "
                "it must expose 'axis' and 'side'."
            )

        axis = condition.axis
        if isinstance(axis, (bool, np.bool_)) or not isinstance(
            axis, (int, np.integer)
        ):
            raise TypeError("axis must be an integer.")
        if not 0 <= int(axis) < cv.ndim:
            raise ValueError("axis is outside the mesh dimensions.")

        key = (condition.axis, condition.side)

        if key in seen_keys:
            raise ValueError(f"A boundary condition is already set for {key}.")
        seen_keys.add(key)

        if periodic_axes[condition.axis]:
            raise ValueError(
                f"Boundary condition {type(condition).__name__} on axis "
                f"{condition.axis} ({condition.side}): axis {condition.axis} "
                "is periodic and its seam faces are connected, not boundaries."
            )

        if isinstance(condition, Insulated):
            continue

        # A face of zero area (the axis of a solid body, a pole) cannot carry
        # any condition: the conductance there is identically zero.  Accepting
        # the condition would silently ignore it, so reject it loudly instead.
        side = condition.side
        face_group = cv.face_areas[axis][cv.boundary_face_slices(axis, side)[1]]
        if bool(np.all(face_group == 0.0)):
            raise ValueError(
                f"{type(condition).__name__} prescribes data on a face of zero "
                f"area (axis {axis}, side '{side}'): no such face carries "
                "heat flow. Use Insulated on this side."
            )

        if _supports(condition, "flux_field"):
            inward_heat_fluxes[key] = condition.flux_field(cv, time)
            continue

        if _supports(condition, "conductances") and _supports(
            condition, "temperature_field"
        ):
            if surface_temperature is not None and getattr(
                condition, "needs_surface_temperature", False
            ):
                boundary_conductances[key] = condition.conductances(
                    cv,
                    conductivity,
                    time,
                    surface_temperature=surface_temperature.get(key),
                )
            else:
                boundary_conductances[key] = condition.conductances(
                    cv, conductivity, time
                )
            boundary_temperatures[key] = condition.temperature_field(cv, time)
            continue

        raise TypeError(
            f"Unsupported boundary condition {type(condition).__name__}."
        )

    return boundary_conductances, boundary_temperatures, inward_heat_fluxes


__all__ = [
    "Convection",
    "HeatFlux",
    "Insulated",
    "PrescribedTemperature",
    "Radiation",
    "assemble_boundary_inputs",
]
