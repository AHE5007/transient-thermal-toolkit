"""Tests for the per-step callback option on the step driver."""

import numpy as np
import pytest

from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import solve_transient_conduction_steps
from tat.mesh import CartesianMesh
from tat.models import internal_conductances


def setup():
    cv = ControlVolume(CartesianMesh(bounds=((0.0, 1.0),), cells=(10,)))
    return dict(
        cv=cv,
        density=1000.0,
        specific_heat=500.0,
        dt=2.0,
        initial_temperature=np.full(cv.shape, 300.0),
        n_steps=4,
        internal_conductances=internal_conductances(cv, 10.0),
        boundary_conductances={(0, "lower"): np.array(200.0)},
        boundary_temperatures={(0, "lower"): np.array(400.0)},
    )


def test_callback_is_called_after_every_step_with_step_time_and_field():
    seen = []

    def observe(step, time, temperature):
        seen.append((step, time, temperature.copy()))

    result = solve_transient_conduction_steps(**setup(), callback=observe)

    assert [entry[0] for entry in seen] == [1, 2, 3, 4]
    assert [entry[1] for entry in seen] == [2.0, 4.0, 6.0, 8.0]
    for (_, _, field), stored in zip(seen, result.temperatures[1:]):
        np.testing.assert_allclose(field, stored)


def test_callback_works_with_store_steps_and_iterative_solver():
    seen = []

    def observe(step, time, temperature):
        seen.append(step)

    solve_transient_conduction_steps(
        **setup(),
        store_steps=2,
        callback=observe,
    )
    assert seen == [1, 2, 3, 4]

    seen.clear()
    kwargs = setup()
    kwargs["linear_solver"] = "cg"
    kwargs["solver_options"] = {"rtol": 1e-10, "maxiter": 500}
    solve_transient_conduction_steps(**kwargs, callback=observe)
    assert seen == [1, 2, 3, 4]


def test_callback_rejects_non_callable():
    with pytest.raises(TypeError, match="callable"):
        solve_transient_conduction_steps(**setup(), callback=42)


def test_callback_receives_a_copy_not_a_view():
    captured = {}

    def observe(step, time, temperature):
        if step == 1:
            captured["field"] = temperature
            temperature[:] = -1.0

    result = solve_transient_conduction_steps(**setup(), callback=observe)

    assert np.all(result.temperatures[1:] > 0.0)
    assert np.all(captured["field"] == -1.0)
