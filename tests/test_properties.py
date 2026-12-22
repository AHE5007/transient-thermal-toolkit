import numpy as np
import pytest

from tat.properties import (
    CallableProperty,
    ConstantProperty,
    Material,
    TabulatedProperty,
    evaluate_property,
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
