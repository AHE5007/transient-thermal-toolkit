import numpy as np
import pytest

from tat.properties import (
    CallableProperty,
    ConstantProperty,
    Material,
    TabulatedProperty,
    evaluate_property,
    evaluate_property_derivative,
    evaluate_property_enthalpy_difference,
)


def test_constant_property_fills_the_temperature_shape():
    temperature = np.array([[300.0, 310.0], [320.0, 330.0]])

    values = ConstantProperty(15.0).evaluate(temperature)

    np.testing.assert_allclose(values, 15.0)
    assert values.shape == temperature.shape


def test_constant_property_rejects_non_positive_values():
    with pytest.raises(ValueError):
        ConstantProperty(0.0)


def test_callable_property_is_evaluated_elementwise():
    temperature = np.array([300.0, 400.0])

    values = CallableProperty(lambda t: 10.0 + 0.1 * t).evaluate(temperature)

    np.testing.assert_allclose(values, [40.0, 50.0])


def test_callable_property_rejects_a_wrong_output_shape():
    temperature = np.array([300.0, 400.0])

    with pytest.raises(ValueError):
        CallableProperty(lambda t: np.array([1.0])).evaluate(temperature)


def test_tabulated_property_interpolates_linearly():
    table = TabulatedProperty([300.0, 400.0], [10.0, 20.0])

    values = table.evaluate(np.array([300.0, 350.0, 400.0]))

    np.testing.assert_allclose(values, [10.0, 15.0, 20.0])


def test_tabulated_property_clamps_outside_the_table():
    table = TabulatedProperty([300.0, 400.0], [10.0, 20.0])

    values = table.evaluate(np.array([250.0, 450.0]))

    np.testing.assert_allclose(values, [10.0, 20.0])


def test_tabulated_property_rejects_decreasing_temperatures():
    with pytest.raises(ValueError):
        TabulatedProperty([400.0, 300.0], [10.0, 20.0])


def test_evaluate_property_accepts_a_scalar():
    temperature = np.array([300.0, 310.0])

    values = evaluate_property(25.0, temperature)

    assert values.shape == temperature.shape
    np.testing.assert_allclose(values, 25.0)


def test_evaluate_property_accepts_a_cell_array():
    temperature = np.array([300.0, 310.0])
    field = np.array([1.0, 2.0])

    np.testing.assert_allclose(evaluate_property(field, temperature), field)


def test_evaluate_property_rejects_a_mismatched_array():
    with pytest.raises(ValueError):
        evaluate_property(np.ones(3), np.ones(2))


def test_material_evaluates_all_three_properties():
    material = Material(
        conductivity=TabulatedProperty([300.0, 400.0], [10.0, 20.0]),
        density=7800.0,
        specific_heat=ConstantProperty(500.0),
        name="steel",
    )

    conductivity, density, specific_heat = material.at(np.array([350.0]))

    np.testing.assert_allclose(conductivity, [15.0])
    np.testing.assert_allclose(density, [7800.0])
    np.testing.assert_allclose(specific_heat, [500.0])
    assert "steel" in repr(material)


# ---------------------------------------------------------------------
# Validation behaviour (USER_GUIDE §6.5): malformed specifications are
# rejected at construction/evaluation time with clear errors.
# ---------------------------------------------------------------------


def test_tabulated_property_rejects_bad_tables():
    with pytest.raises(ValueError, match="one-dimensional"):
        TabulatedProperty([[300.0, 400.0]], [[10.0, 20.0]])
    with pytest.raises(ValueError, match="equal length"):
        TabulatedProperty([300.0, 400.0], [10.0])
    with pytest.raises(ValueError, match="at least two points"):
        TabulatedProperty([300.0], [10.0])
    with pytest.raises(ValueError, match="finite"):
        TabulatedProperty([300.0, np.nan], [10.0, 20.0])
    with pytest.raises(ValueError, match="increasing"):
        TabulatedProperty([400.0, 300.0], [10.0, 20.0])
    with pytest.raises(ValueError, match="positive"):
        TabulatedProperty([300.0, 400.0], [10.0, -1.0])


def test_callable_property_rejects_bad_callables():
    with pytest.raises(TypeError):
        CallableProperty(3.0)
    with pytest.raises(TypeError):
        CallableProperty(lambda t: t, derivative=3.0)

    temperature = np.array([300.0, 400.0])
    with pytest.raises(ValueError, match="non-finite"):
        CallableProperty(lambda t: np.full_like(t, np.nan)).evaluate(temperature)
    with pytest.raises(ValueError, match="positive"):
        CallableProperty(lambda t: -np.ones_like(t)).evaluate(temperature)


def test_callable_property_derivative_is_validated():
    temperature = np.array([300.0, 400.0])

    wrong_shape = CallableProperty(
        lambda t: 10.0 + 0.0 * t, derivative=lambda t: np.array([1.0])
    )
    with pytest.raises(ValueError, match="shape of temperature"):
        wrong_shape.evaluate_derivative(temperature)

    non_finite = CallableProperty(
        lambda t: 10.0 + 0.0 * t, derivative=lambda t: np.full_like(t, np.inf)
    )
    with pytest.raises(ValueError, match="non-finite"):
        non_finite.evaluate_derivative(temperature)


def test_constant_property_rejects_non_real_and_non_finite():
    with pytest.raises(TypeError):
        ConstantProperty("metal")
    with pytest.raises(TypeError):
        ConstantProperty(True)
    with pytest.raises(ValueError, match="finite"):
        ConstantProperty(np.inf)


def test_evaluate_property_rejects_bool_and_bad_arrays():
    temperature = np.array([300.0, 400.0])

    with pytest.raises(TypeError):
        evaluate_property(True, temperature)
    with pytest.raises(ValueError, match="finite"):
        evaluate_property(np.array([1.0, np.nan]), temperature)
    with pytest.raises(ValueError, match="shape"):
        evaluate_property(np.ones(3), temperature)


def test_evaluate_property_derivative_rejects_bool_and_bad_derivatives():
    temperature = np.array([300.0, 400.0])

    with pytest.raises(TypeError):
        evaluate_property_derivative(True, temperature)

    class WrongShapeDerivative:
        def evaluate_derivative(self, temperature):
            return np.array([1.0])

    with pytest.raises(ValueError, match="shape"):
        evaluate_property_derivative(WrongShapeDerivative(), temperature)

    class NonFiniteDerivative:
        def evaluate_derivative(self, temperature):
            return np.full_like(temperature, np.nan)

    with pytest.raises(ValueError, match="finite"):
        evaluate_property_derivative(NonFiniteDerivative(), temperature)


class _EvaluateOnlyQuad:
    """Custom property object with ``evaluate`` but no derivative."""

    def evaluate(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        return 2.0 + 0.001 * (temperature - 300.0) ** 2


def test_evaluate_only_property_derivative_by_finite_difference():
    temperature = np.array([350.0, 400.0])

    derivative = evaluate_property_derivative(_EvaluateOnlyQuad(), temperature)

    # Central differences are exact for a quadratic.
    np.testing.assert_allclose(derivative, 0.002 * (temperature - 300.0))


def test_enthalpy_difference_array_scalar_and_custom_property():
    old = np.array([300.0, 350.0])
    new = np.array([400.0, 360.0])

    # Cell-wise (array) specific heat: cp * (T_new - T_old).
    cp = np.array([500.0, 600.0])
    np.testing.assert_allclose(
        evaluate_property_enthalpy_difference(cp, old, new), cp * (new - old)
    )
    # Constant specific heat.
    np.testing.assert_allclose(
        evaluate_property_enthalpy_difference(500.0, old, new),
        500.0 * (new - old),
    )
    # Custom evaluate-only property: Gauss-Legendre quadrature of
    # 2 + 1e-3 (T - 300)^2 from 300 to 400 is 200 + 1e-3 * 100^3 / 3.
    custom = evaluate_property_enthalpy_difference(
        _EvaluateOnlyQuad(), np.array([300.0]), np.array([400.0])
    )
    np.testing.assert_allclose(custom, [200.0 + 1000.0 / 3.0], rtol=1e-10)


def test_enthalpy_difference_rejects_bad_inputs():
    old = np.array([300.0, 350.0])
    new = np.array([400.0, 360.0])

    with pytest.raises(TypeError):
        evaluate_property_enthalpy_difference(True, old, new)
    with pytest.raises(ValueError, match="shape"):
        evaluate_property_enthalpy_difference(np.ones(3), old, new)
    with pytest.raises(ValueError, match="finite"):
        evaluate_property_enthalpy_difference(
            np.array([1.0, np.inf]), old, new
        )
