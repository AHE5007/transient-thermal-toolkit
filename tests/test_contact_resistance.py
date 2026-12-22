"""Tests for internal thermal contact resistance.

A contact resistance R_c [m^2 K/W] in series with the two conductive
half-cell resistances reduces the face conductance to

    G = 1 / (d_p / (k A) + d_n / (k A) + R_c / A)

and produces the classic interface temperature jump
``ΔT_interface = q'' R_c``.
"""

import numpy as np
import pytest

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import internal_face_conductance
from tat.mesh import CartesianMesh, CylindricalMesh
from tat.models import ConductionProblem, internal_conductances


def slab(nx=10, length=0.1):
    return ControlVolume(CartesianMesh(bounds=((0.0, length),), cells=(nx,)))


def test_contact_resistance_reduces_the_face_conductance():
    cv = slab(nx=2, length=0.1)
    k = 20.0
    area = cv.face_areas[0][1:-1]

    base = internal_face_conductance(cv, k, 0)
    rc = 0.01  # m^2 K/W

    with_contact = internal_face_conductance(cv, k, 0, contact_resistance=rc)

    np.testing.assert_allclose(with_contact, 1.0 / (1.0 / base + rc / area))
    assert np.all(with_contact < base)


def test_zero_contact_resistance_is_a_no_op():
    cv = slab()
    plain = internal_face_conductance(cv, 15.0, 0)
    zero = internal_face_conductance(cv, 15.0, 0, contact_resistance=0.0)
    np.testing.assert_allclose(zero, plain)


def test_contact_resistance_matches_brazing_interface_flux():
    # Steady 1-D slab with a single contact resistance at its mid-plane.
    # The face conductance is reduced, so the interface temperature jump
    # across the two adjacent cells is flux * (dx/k + R_c), while the
    # far-field gradient remains -flux/k.
    length = 0.1
    n = 20
    dx = length / n
    k = 15.0
    rc = 1e-3  # m^2 K/W
    hot, cold = 400.0, 300.0

    # Only the 10th internal face (between cells 9 and 10) is resistive.
    contact = np.zeros(n - 1)
    contact[9] = rc

    cv = slab(nx=n, length=length)
    problem = ConductionProblem(
        cv,
        conductivity=k,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", hot),
            PrescribedTemperature(0, "upper", cold),
        ],
        contact_resistance={0: contact},
    )

    temperature = problem.solve_steady()
    flux = (hot - cold) / (length / k + rc)

    jump = temperature[9] - temperature[10]
    assert jump == pytest.approx(flux * (dx / k + rc), rel=1e-6)

    # The far-field gradient away from the interface is -flux / k.
    far = np.diff(temperature[:5]) / dx
    np.testing.assert_allclose(far, -flux / k, rtol=1e-6)


def test_contact_resistance_decreases_heat_flow():
    hot, cold = 400.0, 300.0
    length = 0.1
    n = 20
    dx = length / n
    rc = 1e-2

    def steady(contact):
        return ConductionProblem(
            slab(nx=n, length=length),
            conductivity=15.0,
            density=7800.0,
            specific_heat=500.0,
            boundary_conditions=[
                PrescribedTemperature(0, "lower", hot),
                PrescribedTemperature(0, "upper", cold),
            ],
            contact_resistance=contact,
        ).solve_steady()

    plain = steady(None)
    resistive = steady({0: rc})

    # Every internal face now carries rc: total R = L/k + (n-1) rc.
    expected_flux = (hot - cold) / (length / 15.0 + (n - 1) * rc)
    # Across one cell pair the drop is q'' (dx/k + rc).
    cell_jump = np.diff(resistive)[0]

    assert abs(cell_jump) == pytest.approx(
        expected_flux * (dx / 15.0 + rc), rel=1e-6
    )
    assert abs(cell_jump) > abs(np.diff(plain)[0])


def test_contact_resistance_applies_to_transient_and_steady_identically():
    cv = slab(nx=10)
    kwargs = dict(
        conductivity=15.0,
        density=7800.0,
        specific_heat=500.0,
        boundary_conditions=[
            PrescribedTemperature(0, "lower", 400.0),
            PrescribedTemperature(0, "upper", 300.0),
        ],
        contact_resistance={0: 5e-3},
    )
    problem = ConductionProblem(cv, **kwargs)

    steady = problem.solve_steady()
    transient = problem.solve(
        dt=50.0, n_steps=600, initial_temperature=300.0
    )

    np.testing.assert_allclose(transient.final_temperature, steady, atol=1e-4)


def test_contact_resistance_array_has_the_internal_face_shape():
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(4, 3))
    cv = ControlVolume(mesh)
    r = np.linspace(0.001, 0.004, 3)[:, None] * np.ones((1, 3))

    conductances = internal_conductances(cv, 10.0, contact_resistance={0: r})
    assert conductances[0].shape == (3, 3)


def test_contact_resistance_on_the_radial_axis():
    mesh = CylindricalMesh(
        bounds=((0.01, 0.05), (0.0, 2.0 * np.pi), (0.0, 0.1)),
        cells=(8, 4, 2),
    )
    cv = ControlVolume(mesh)
    plain = internal_face_conductance(cv, 15.0, 0)
    with_contact = internal_face_conductance(cv, 15.0, 0, contact_resistance=1e-3)
    assert np.all(with_contact < plain)


@pytest.mark.parametrize(
    "contact_resistance, error, match",
    [
        (0.01, TypeError, "dict"),
        ({True: 0.1}, TypeError, "axis"),
        ({5: 0.1}, ValueError, "outside"),
        ({0: -0.1}, ValueError, "non-negative"),
        ({0: np.array([0.1, 0.1, 0.1])}, ValueError, "scalar or"),
        ({0: np.array([0.1, np.nan])}, ValueError, "finite"),
    ],
)
def test_invalid_contact_resistance_is_rejected(contact_resistance, error, match):
    with pytest.raises(error, match=match):
        internal_conductances(slab(nx=3), 15.0, contact_resistance)


def test_face_flux_rejects_negative_contact_resistance():
    with pytest.raises(ValueError, match="non-negative"):
        internal_face_conductance(slab(), 15.0, 0, contact_resistance=-1.0)
