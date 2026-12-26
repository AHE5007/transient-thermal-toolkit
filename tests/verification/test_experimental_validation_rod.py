"""Regression tests for the wind-tunnel rod experimental validation.

`examples/validation_rod_wind_tunnel.py` predicts the TC2-TC6 axial
excess-temperature histories of the Tomanek & Stutts wind-tunnel rod
dataset (Mendeley Data, doi:10.17632/sbcf36976g.1) with no fitted
parameters: published density/specific heat, handbook conductivity
(6061-T6 nominal, alloy uncertainty band), Churchill-Bernstein film
coefficient, and the measured TC1 history imposed at the hot end.
Production-resolution agreement (VERIFICATION.md section 6.11): worst
nominal RMSE 2.90 degC on the 100-class run (82 K transient) and at
least 96% of measured points inside the a-priori uncertainty
envelope.  These tests guard a coarse-resolution reproduction with
generous margins.
"""

import numpy as np

from examples.validation_rod_wind_tunnel import (
    H_CB,
    H_FACTORS,
    K_BAND,
    K_NOMINAL,
    error_metrics,
    load_run,
    simulate,
)


def _measured(excess):
    return np.column_stack([excess[f"TC{i}"] for i in range(1, 7)])


def test_rod_nominal_100al1_coarse():
    times, excess, tc1_smooth = load_run("100al1")
    simulated = simulate(
        times, tc1_smooth, K_NOMINAL, H_CB, n_cells=60, dt=1.0
    )
    measured = _measured(excess)
    rmse_tc3, _ = error_metrics(simulated[:, 2], measured[:, 2])
    rmse_tc6, _ = error_metrics(simulated[:, 5], measured[:, 5])
    # Production resolution: RMSE 1.51 degC (TC3) and 2.90 degC (TC6).
    assert rmse_tc3 < 3.0
    assert rmse_tc6 < 5.0


def test_rod_nominal_50al1_coarse():
    times, excess, tc1_smooth = load_run("50al1")
    simulated = simulate(
        times, tc1_smooth, K_NOMINAL, H_CB, n_cells=60, dt=1.0
    )
    measured = _measured(excess)
    rmse_tc6, _ = error_metrics(simulated[:, 5], measured[:, 5])
    # Production resolution: RMSE 1.42 degC at TC6.
    assert rmse_tc6 < 2.5


def test_rod_envelope_coverage_coarse():
    times, excess, tc1_smooth = load_run("100al1")
    measured = _measured(excess)
    corners = [
        simulate(
            times, tc1_smooth, k, H_CB * factor, n_cells=60, dt=1.0
        )
        for k in K_BAND
        for factor in H_FACTORS
    ]
    envelope_lo = np.min(corners, axis=0)
    envelope_hi = np.max(corners, axis=0)
    inside = (measured >= envelope_lo) & (measured <= envelope_hi)
    # Production resolution: coverage 96.5%-99.4% at TC2-TC6.
    assert inside[:, 1:].mean() >= 0.90
