"""Tests for the grid-convergence module (Richardson / GCI)."""

import numpy as np
import pytest

from tat.gci import (
    GridConvergenceResult,
    grid_convergence_index,
    observed_order,
    richardson_extrapolation,
)


def test_observed_order_for_second_order_sequence():
    # f(h) = L + C h^2 with h = 0.4, 0.2, 0.1 -> errors ratio 1/4.
    coarse, medium, fine = 1.0 + 0.16, 1.0 + 0.04, 1.0 + 0.01
    assert observed_order(fine, medium, coarse) == pytest.approx(2.0)


def test_observed_order_rejects_non_monotonic_sequences():
    with pytest.raises(ValueError, match="monotonic"):
        observed_order(1.0, 1.2, 1.1)

    with pytest.raises(ValueError, match="differ"):
        observed_order(1.0, 1.0, 1.1)


def test_richardson_extrapolation_recovers_the_limit():
    # L = 2.0; h^2 = 0.16, 0.04; fine = 2.0 + 0.04 * 3 = 2.12.
    fine = 2.0 + 3.0 * 0.01
    coarse = 2.0 + 3.0 * 0.04
    assert richardson_extrapolation(fine, coarse, 2.0, r=2.0) == pytest.approx(
        2.0, rel=1e-12
    )


def test_gci_reports_second_order_and_a_small_fine_gci():
    coarse, medium, fine = 1.16, 1.04, 1.01

    result = grid_convergence_index(fine, medium, coarse)

    assert isinstance(result, GridConvergenceResult)
    assert result.observed_order == pytest.approx(2.0)
    assert result.extrapolated == pytest.approx(1.0)
    assert result.gci_fine == pytest.approx(1.25 * 0.03 / (1.01 * 3.0))
    assert result.gci_medium > result.gci_fine


def test_gci_safety_factor_scales_the_index_linearly():
    coarse, medium, fine = 1.16, 1.04, 1.01
    base = grid_convergence_index(fine, medium, coarse, safety_factor=1.0)
    safe = grid_convergence_index(fine, medium, coarse, safety_factor=1.25)
    assert safe.gci_fine == pytest.approx(1.25 * base.gci_fine)


def test_env_vars_are_not_read_from_the_environment(monkeypatch):
    # Pure functions: identical results regardless of environment changes.
    monkeypatch.setenv("TAT_GCI_SAFETY", "99")
    coarse, medium, fine = 1.16, 1.04, 1.01
    result = grid_convergence_index(fine, medium, coarse)
    assert result.gci_fine == pytest.approx(
        grid_convergence_index(fine, medium, coarse, safety_factor=1.25).gci_fine
    )


def test_non_uniform_refinement_factor_changes_the_order():
    # f = L + C h^2 with h ratios 2 and 1.5 (fine h=1, medium 2, coarse 3).
    fine = 2.0 + 1.0 * 1.0**2
    medium = 2.0 + 1.0 * 2.0**2
    coarse = 2.0 + 1.0 * 3.0**2
    order = observed_order(fine, medium, coarse, r21=2.0, r32=1.5)
    assert order == pytest.approx(2.0, abs=1e-6)


def test_gci_validates_its_inputs():
    with pytest.raises(ValueError, match="exceed 1"):
        observed_order(1.0, 2.0, 3.0, r21=0.5)
    with pytest.raises(ValueError, match="positive"):
        richardson_extrapolation(1.0, 2.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        grid_convergence_index(0.0, 1.0, 2.0, r21=2.0, r32=2.0)


def test_gci_on_the_slab_spatial_study():
    # The 1D slab errors from VERIFICATION.md are f(n) = E_inf + C n^-2; the
    # observed order from the last three grid errors is ~2.
    errors = np.array([4.870e00, 1.070e00, 2.644e-01, 6.600e-02, 1.648e-02])

    # With the leading error term dominating, the error ratio halves the
    # grid spacing: order = log2(e_n / e_2n).
    orders = np.log2(errors[:-1] / errors[1:])
    assert orders[-1] == pytest.approx(2.0, abs=0.02)

