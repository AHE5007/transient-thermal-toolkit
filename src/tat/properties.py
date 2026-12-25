"""Material property helpers.

Every property is either a constant, a cell-centred array, or a callable of
temperature.  The helpers here turn any of those forms into a cell-centred
array, which is what the finite-volume assembly expects.
"""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.interpolate import interp1d


def _validate_temperature(temperature, shape):
    temperature = np.asarray(temperature, dtype=float)

    if temperature.shape != shape:
        raise ValueError(f"Temperature must have shape {shape}.")

    if not np.all(np.isfinite(temperature)):
        raise ValueError("Temperature must contain finite values.")

    return temperature


class ConstantProperty:
    """A property that does not depend on temperature."""

    def __init__(self, value, name="property", positive=True):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")

        value = float(value)

        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

        if positive and value <= 0.0:
            raise ValueError(f"{name} must be positive.")

        self.value = value
        self.name = name
        self.positive = positive

    def evaluate(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        return np.full(temperature.shape, self.value)

    def evaluate_derivative(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        return np.zeros(temperature.shape, dtype=float)

    def enthalpy_difference(self, temperature_old, temperature_new):
        """Integral of the constant value between two temperatures."""
        temperature_old = np.asarray(temperature_old, dtype=float)
        temperature_new = np.asarray(temperature_new, dtype=float)
        return self.value * (temperature_new - temperature_old)

    def __repr__(self):
        return f"{type(self).__name__}({self.value!r})"


class TabulatedProperty:
    """A property given as a table of values against temperature.

    Values outside the tabulated range are clamped to the nearest end point,
    which keeps a transient solve from failing when a cell overshoots the
    material data slightly.
    """

    def __init__(self, temperatures, values, name="property", positive=True):
        temperatures = np.asarray(temperatures, dtype=float)
        values = np.asarray(values, dtype=float)

        if temperatures.ndim != 1 or values.ndim != 1:
            raise ValueError("Property tables must be one-dimensional.")

        if temperatures.size != values.size:
            raise ValueError("Temperature and value tables must have equal length.")

        if temperatures.size < 2:
            raise ValueError("A property table needs at least two points.")

        if not np.all(np.isfinite(temperatures)) or not np.all(np.isfinite(values)):
            raise ValueError("Property tables must contain finite values.")

        if np.any(np.diff(temperatures) <= 0.0):
            raise ValueError("Property table temperatures must be increasing.")

        if positive and np.any(values <= 0.0):
            raise ValueError(f"{name} must be positive.")

        self.name = name
        self.positive = positive
        self.temperatures = temperatures
        self.values = values
        self._interpolator = interp1d(
            temperatures,
            values,
            kind="linear",
            bounds_error=False,
            fill_value=(values[0], values[-1]),
        )
        # Segment slopes of the piecewise-linear interpolant, and the exact
        # cumulative integral at the knots (trapezoid rule on each segment),
        # used for derivatives and enthalpy differences.
        self._slopes = np.diff(values) / np.diff(temperatures)
        self._cumulative = np.concatenate(
            ([0.0], np.cumsum(0.5 * (values[:-1] + values[1:]) * np.diff(temperatures)))
        )

    def evaluate(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        return np.asarray(self._interpolator(temperature), dtype=float)

    def evaluate_derivative(self, temperature):
        """Slope of the interpolant segment containing each temperature.

        Zero outside the tabulated range, matching the clamped values.
        """
        temperature = np.asarray(temperature, dtype=float)
        index = np.searchsorted(self.temperatures, temperature, side="right") - 1
        index = np.clip(index, 0, self._slopes.size - 1)
        derivative = self._slopes[index]
        outside = (temperature < self.temperatures[0]) | (
            temperature > self.temperatures[-1]
        )
        return np.where(outside, 0.0, derivative)

    def _integral(self, temperature):
        """Integral of the interpolant from the first knot to ``temperature``."""
        temperature = np.asarray(temperature, dtype=float)
        index = np.searchsorted(self.temperatures, temperature, side="right") - 1
        index = np.clip(index, 0, self._slopes.size - 1)
        knots = self.temperatures[index]
        delta = temperature - knots
        integral = (
            self._cumulative[index]
            + self.values[index] * delta
            + 0.5 * self._slopes[index] * delta**2
        )
        below = temperature < self.temperatures[0]
        above = temperature > self.temperatures[-1]
        integral = np.where(below, self.values[0] * delta, integral)
        integral = np.where(
            above,
            self._cumulative[-1] + self.values[-1] * (temperature - self.temperatures[-1]),
            integral,
        )
        return integral

    def enthalpy_difference(self, temperature_old, temperature_new):
        """Exact integral of the piecewise-linear interpolant between levels."""
        return self._integral(temperature_new) - self._integral(temperature_old)


class CallableProperty:
    """A property defined by a Python function of temperature.

    ``derivative`` may supply the analytic derivative ``dp/dT`` as another
    callable of temperature; without it, derivatives are estimated by
    central finite differences of ``function``.
    """

    def __init__(self, function, name="property", positive=True, derivative=None):
        if not callable(function):
            raise TypeError("function must be callable.")
        if derivative is not None and not callable(derivative):
            raise TypeError("derivative must be callable or None.")

        self.function = function
        self.name = name
        self.positive = positive
        self.derivative = derivative

    def evaluate(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        values = np.asarray(self.function(temperature), dtype=float)

        if values.shape != temperature.shape:
            raise ValueError(
                f"{self.name} must return an array with the shape of "
                f"temperature {temperature.shape}."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(f"{self.name} returned non-finite values.")

        if self.positive and np.any(values <= 0.0):
            raise ValueError(f"{self.name} must be positive.")

        return values

    def evaluate_derivative(self, temperature):
        temperature = np.asarray(temperature, dtype=float)

        if self.derivative is not None:
            values = np.asarray(self.derivative(temperature), dtype=float)
            if values.shape != temperature.shape:
                raise ValueError(
                    f"The derivative of {self.name} must return an array "
                    f"with the shape of temperature {temperature.shape}."
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"The derivative of {self.name} returned "
                                 "non-finite values.")
            return values

        return _central_difference(
            lambda values: np.asarray(self.function(values), dtype=float),
            temperature,
        )

    def enthalpy_difference(self, temperature_old, temperature_new):
        """Integral of the function between two temperatures (Gauss-Legendre)."""
        difference = _integrate_difference(
            self.evaluate, temperature_old, temperature_new
        )
        if not np.all(np.isfinite(difference)):
            raise ValueError(f"The enthalpy difference of {self.name} "
                             "returned non-finite values.")
        return difference


def evaluate_property(property_, temperature):
    """Evaluate a property specification at a cell-centred temperature.

    Accepts a scalar, a cell-centred array, or an object with an
    ``evaluate`` method.
    """
    temperature = np.asarray(temperature, dtype=float)

    if hasattr(property_, "evaluate"):
        return property_.evaluate(temperature)

    if isinstance(property_, bool):
        raise TypeError("A property cannot be a boolean.")

    if isinstance(property_, Real):
        return np.full(temperature.shape, float(property_))

    values = np.asarray(property_, dtype=float)

    if values.shape != temperature.shape:
        raise ValueError(
            f"A property array must have shape {temperature.shape}; "
            f"got {values.shape}."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("A property array must contain finite values.")

    return values


def _central_difference(function, temperature):
    """Elementwise central finite difference of ``function`` at ``temperature``."""
    temperature = np.asarray(temperature, dtype=float)
    step = 1e-6 * np.maximum(1.0, np.abs(temperature))
    above = np.asarray(function(temperature + step), dtype=float)
    below = np.asarray(function(temperature - step), dtype=float)

    if above.shape != temperature.shape or below.shape != temperature.shape:
        raise ValueError(
            "A finite-difference derivative needs the property function to "
            f"return the shape of its input {temperature.shape}."
        )

    return (above - below) / (2.0 * step)


def evaluate_property_derivative(property_, temperature):
    """Derivative ``dp/dT`` of a property specification at ``temperature``.

    Accepts the same forms as :func:`evaluate_property`.  Objects with an
    ``evaluate_derivative`` method use it; other objects with ``evaluate``
    are differentiated by central finite differences.  Scalars and
    cell-centred arrays do not depend on temperature and return zeros.
    """
    temperature = np.asarray(temperature, dtype=float)

    if hasattr(property_, "evaluate_derivative"):
        values = np.asarray(
            property_.evaluate_derivative(temperature), dtype=float
        )
        if values.shape != temperature.shape:
            raise ValueError(
                f"A property derivative must have shape {temperature.shape}; "
                f"got {values.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("A property derivative must contain finite values.")
        return values

    if hasattr(property_, "evaluate"):
        values = _central_difference(property_.evaluate, temperature)
        if not np.all(np.isfinite(values)):
            raise ValueError("A property derivative must contain finite values.")
        return values

    if isinstance(property_, bool):
        raise TypeError("A property cannot be a boolean.")

    if isinstance(property_, Real):
        return np.zeros(temperature.shape, dtype=float)

    values = np.asarray(property_, dtype=float)

    if values.shape != temperature.shape:
        raise ValueError(
            f"A property array must have shape {temperature.shape}; "
            f"got {values.shape}."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("A property array must contain finite values.")

    return np.zeros(temperature.shape, dtype=float)


def _integrate_difference(evaluate, temperature_old, temperature_new, order=12):
    """Integrate ``evaluate`` between two temperature fields (Gauss-Legendre)."""
    temperature_old = np.asarray(temperature_old, dtype=float)
    temperature_new = np.asarray(temperature_new, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    midpoint = 0.5 * (temperature_old + temperature_new)
    half = 0.5 * (temperature_new - temperature_old)
    total = np.zeros(np.broadcast_shapes(temperature_old.shape, temperature_new.shape))
    for node, weight in zip(nodes, weights):
        total = total + weight * np.asarray(
            evaluate(midpoint + half * node), dtype=float
        )
    return half * total


def evaluate_property_enthalpy_difference(property_, temperature_old, temperature_new):
    """Integral of a property between two temperature fields, cell by cell.

    This is the enthalpy difference per unit mass ``H(T_new) - H(T_old)``
    with ``dH/dT`` equal to the property, used for the storage term when
    the specific heat depends on temperature.  Objects with an
    ``enthalpy_difference`` method use it; other objects with ``evaluate``
    are integrated by Gauss-Legendre quadrature.  Scalars and arrays are
    temperature-independent, so the result is the value times the
    temperature difference.
    """
    temperature_old = np.asarray(temperature_old, dtype=float)
    temperature_new = np.asarray(temperature_new, dtype=float)

    if hasattr(property_, "enthalpy_difference"):
        values = np.asarray(
            property_.enthalpy_difference(temperature_old, temperature_new),
            dtype=float,
        )
        expected = np.broadcast_shapes(
            temperature_old.shape, temperature_new.shape
        )
        if values.shape != expected:
            raise ValueError(
                f"An enthalpy difference must have shape {expected}; "
                f"got {values.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("An enthalpy difference must contain finite values.")
        return values

    if hasattr(property_, "evaluate"):
        values = _integrate_difference(
            property_.evaluate, temperature_old, temperature_new
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("An enthalpy difference must contain finite values.")
        return values

    if isinstance(property_, bool):
        raise TypeError("A property cannot be a boolean.")

    if isinstance(property_, Real):
        return float(property_) * (temperature_new - temperature_old)

    values = np.asarray(property_, dtype=float)
    expected = np.broadcast_shapes(temperature_old.shape, temperature_new.shape)

    if values.shape != expected:
        raise ValueError(
            f"A property array must have shape {expected}; got {values.shape}."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("A property array must contain finite values.")

    return values * (temperature_new - temperature_old)


class Material:
    """A material defined by conductivity, density and specific heat."""

    def __init__(self, conductivity, density, specific_heat, name=None):
        self.conductivity = conductivity
        self.density = density
        self.specific_heat = specific_heat
        self.name = name

    def at(self, temperature):
        """Evaluate all three properties at a cell-centred temperature."""
        temperature = _validate_temperature(temperature, np.shape(temperature))

        return (
            evaluate_property(self.conductivity, temperature),
            evaluate_property(self.density, temperature),
            evaluate_property(self.specific_heat, temperature),
        )

    def derivatives_at(self, temperature):
        """Evaluate ``dk/dT``, ``drho/dT`` and ``dcp/dT`` at a temperature."""
        temperature = _validate_temperature(temperature, np.shape(temperature))

        return (
            evaluate_property_derivative(self.conductivity, temperature),
            evaluate_property_derivative(self.density, temperature),
            evaluate_property_derivative(self.specific_heat, temperature),
        )

    def __repr__(self):
        label = self.name or "Material"
        return (
            f"{label}(k={self.conductivity!r}, rho={self.density!r}, "
            f"cp={self.specific_heat!r})"
        )


__all__ = [
    "CallableProperty",
    "ConstantProperty",
    "Material",
    "TabulatedProperty",
    "evaluate_property",
]
