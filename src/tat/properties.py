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
        self._interpolator = interp1d(
            temperatures,
            values,
            kind="linear",
            bounds_error=False,
            fill_value=(values[0], values[-1]),
        )

    def evaluate(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        return np.asarray(self._interpolator(temperature), dtype=float)


class CallableProperty:
    """A property defined by a Python function of temperature."""

    def __init__(self, function, name="property", positive=True):
        if not callable(function):
            raise TypeError("function must be callable.")

        self.function = function
        self.name = name
        self.positive = positive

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
