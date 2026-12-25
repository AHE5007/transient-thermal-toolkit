"""Regression tests for the mortar-sphere experimental validation.

`examples/mortar_sphere_validation.py` reproduces the cooling-phase
core-temperature measurements of Sammaritano et al. (J. Phys.: Conf.
Ser. 3302, 012012 (2026), doi:10.1088/1742-6596/3302/1/012012) for two
69 mm lime-mortar spheres.  The published geometry and material
properties are used unchanged; only the boundary quantities the paper
does not tabulate (convection coefficient, ambient temperature and
start offset) were identified by least squares.  These tests guard
that reproduction at coarse resolution: the production-resolution
agreement is RMSE 0.10 / 0.47 degC (TS_OF / HS3) against a Class 1
type-K thermocouple tolerance of +/-1.5 degC (see VERIFICATION.md,
section 6.4).
"""

import numpy as np

from examples.mortar_sphere_validation import (
    SPECIMENS,
    core_temperatures_at_data,
    error_metrics,
)


def _specimen(name):
    return next(spec for spec in SPECIMENS if spec["name"] == name)


def test_mortar_sphere_ts_of_reproduction():
    spec = _specimen("TS_OF")
    simulated = core_temperatures_at_data(spec, n_cells=40, dt=25.0)
    rmse, max_error = error_metrics(simulated, spec["t_exp"])
    # Production resolution: RMSE 0.096 degC, max 0.180 degC; the coarse
    # grid adds only a few hundredths of a degree.
    assert rmse < 0.35
    assert max_error < 0.8


def test_mortar_sphere_hs3_reproduction():
    spec = _specimen("HS3")
    simulated = core_temperatures_at_data(spec, n_cells=40, dt=12.5)
    rmse, max_error = error_metrics(simulated, spec["t_exp"])
    # Production resolution: RMSE 0.466 degC, max 0.780 degC.
    assert rmse < 0.75
    assert max_error < 1.5


def test_mortar_sphere_refinement_is_small():
    spec = _specimen("TS_OF")
    coarse = core_temperatures_at_data(spec, n_cells=40, dt=25.0)
    fine = core_temperatures_at_data(spec, n_cells=120, dt=12.5)
    assert np.max(np.abs(fine - coarse)) < 0.1
