"""Application case: electronics cold plate (examples/electronics_cold_plate.py).

Pins the reported behaviour of the 540 W two-module cold plate on the
direct-solver grid sequence: monotone mesh convergence of the peak
interface temperature with a three-grid GCI in the asymptotic range,
global energy-balance closure at solver precision, and the expected
k/h/power sensitivities.
"""

import pytest

from examples.electronics_cold_plate import (
    H_COOLANT,
    K_NOMINAL,
    SENSITIVITY_GRID,
    T_COOLANT,
    solve_case,
)
from tat.gci import grid_convergence_index

GRIDS = ((24, 16, 2), (48, 32, 4), (96, 64, 8))


@pytest.fixture(scope="module")
def grid_results():
    return {cells: solve_case(cells) for cells in GRIDS}


def test_peak_temperature_converges_with_refinement(grid_results):
    peaks = [grid_results[cells]["t_peak_C"] for cells in GRIDS]
    assert peaks[0] > peaks[1] > peaks[2]
    # Finest-grid value (regression pin).
    assert peaks[-1] == pytest.approx(60.436, abs=0.05)
    # Peak thermal resistance of the plate (total 540 W).
    resistance = grid_results[GRIDS[-1]]["thermal_resistance_peak_K_per_W"]
    assert resistance == pytest.approx(0.0656, abs=0.002)


def test_energy_balance_closes_and_power_is_as_imposed(grid_results):
    for cells in GRIDS:
        result = grid_results[cells]
        # Two 30x30 mm footprints at 3e5 W/m^2 = 540 W on every grid
        # (footprint edges align with cell faces at all resolutions).
        assert result["q_in_W"] == pytest.approx(540.0, rel=1e-12)
        # Independently reconstructed convective outflow (bottom +
        # sides) closes the balance at solver precision.
        assert result["closure_rel_error"] < 1e-9
        # The coolant channel carries essentially all of the power.
        assert result["q_bottom_W"] / result["q_in_W"] > 0.999


def test_gci_on_grid_sequence(grid_results):
    coarse, medium, fine = (grid_results[cells]["t_peak_C"] for cells in GRIDS)
    result = grid_convergence_index(fine, medium, coarse, r21=2.0, r32=2.0)

    # Observed order below the formal 2 (the footprint-edge flux
    # discontinuity is a local singularity) but well into the
    # asymptotic range.
    assert 1.5 < result.observed_order < 2.0
    assert result.asymptotic_ratio == pytest.approx(1.0, abs=0.01)
    assert result.gci_fine * 100.0 < 0.2  # percent
    # Extrapolated continuum value lies within 0.1 K of the fine grid.
    assert abs(result.extrapolated - fine) < 0.1


@pytest.fixture(scope="module")
def sensitivity():
    cases = {
        "base": {},
        "k_low": {"k": 0.9 * K_NOMINAL},
        "k_high": {"k": 1.1 * K_NOMINAL},
        "h_low": {"h_coolant": 0.8 * H_COOLANT},
        "h_high": {"h_coolant": 1.2 * H_COOLANT},
        "power_high": {"heat_flux": 330000.0},
    }
    return {
        name: solve_case(SENSITIVITY_GRID, **overrides)
        for name, overrides in cases.items()
    }


def test_conductivity_sensitivity_direction_and_size(sensitivity):
    base = sensitivity["base"]["t_peak_C"]
    # Lower conductivity -> hotter interface; higher -> cooler.
    assert sensitivity["k_low"]["t_peak_C"] > base + 1.5
    assert sensitivity["k_high"]["t_peak_C"] < base - 1.2


def test_coolant_sensitivity_direction_and_size(sensitivity):
    base = sensitivity["base"]["t_peak_C"]
    # Weaker channel convection (-20 % h) is the largest single
    # uncertainty; stronger (+20 %) cools by a smaller increment
    # because the rise scales roughly as 1/h_eff.
    assert sensitivity["h_low"]["t_peak_C"] > base + 2.5
    assert sensitivity["h_high"]["t_peak_C"] < base - 1.5


def test_power_sensitivity_is_exactly_linear(sensitivity):
    # All boundary data are linear in the imposed power, so a +10 %
    # power increase scales the temperature rise by exactly 1.1.
    base_rise = sensitivity["base"]["t_peak_C"] - T_COOLANT
    high_rise = sensitivity["power_high"]["t_peak_C"] - T_COOLANT
    assert high_rise / base_rise == pytest.approx(1.1, rel=1e-9)
    assert sensitivity["power_high"]["closure_rel_error"] < 1e-9
