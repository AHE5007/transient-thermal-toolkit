"""Regression tests for the cold-plate parametric design study.

`examples/cold_plate_parametric_study.py` replaces the parent study's
flat film coefficient (VERIFICATION.md 6.8) with a channel
correlation h(Q), adds duty-cycle transients and uncertainty
corners.  Production findings (section 6.13): the assumed 80 x 4 mm
channel is laminar and thermally inadequate below ~7 L/min at
540 W (peak > 185 degC), the first turbulent point (8 L/min)
gives 79.2 degC continuous, and 50% duty cycling at 20 s period
swings 35 K against 53 K at 120 s period.  These tests guard the
orderings on a coarse grid with wide margins.
"""

import numpy as np

from examples.cold_plate_parametric_study import (
    duty_profile,
    steady_case,
    transient_case,
)


def _final_cycle_swing(times, peaks, period, cycles=2):
    window = peaks[times >= times[-1] - cycles * period]
    return float(window.max() - window.min())


def test_channel_h_increases_with_flow():
    from examples.cold_plate_parametric_study import channel_h

    def h_at(flow_l_min):
        return channel_h(flow_l_min * 1e-3 / 60.0)[0]

    assert h_at(2.0) < h_at(8.0) < h_at(16.0)
    # Laminar plateau: constant Nusselt number across 1-4 L/min.
    assert h_at(1.0) == h_at(4.0)


def test_steady_peak_drops_across_transition():
    laminar = steady_case(2.0, cells=(24, 16, 2))
    turbulent = steady_case(8.0, cells=(24, 16, 2))
    # Production grid: 187.0 degC (2 L/min) vs 79.2 degC (8 L/min).
    assert turbulent["t_peak_C"] < laminar["t_peak_C"] - 50.0


def test_duty_cycle_filtering_and_swing_ordering():
    coarse = {"cells": (24, 16, 2), "dt": 2.0, "t_end": 600.0}
    _, continuous = transient_case(None, **coarse)
    times20, duty20 = transient_case(
        duty_profile(20.0), mean_power_fraction=0.5, **coarse
    )
    times120, duty120 = transient_case(
        duty_profile(120.0), mean_power_fraction=0.5, **coarse
    )
    steady = steady_case(8.0, cells=(24, 16, 2))

    # The continuous step settles on the steady solve (production: exact).
    assert abs(continuous[-1] - steady["t_peak_C"]) < 3.0
    # Fast cycling is filtered by the plate capacitance: its peak stays
    # well below the continuous peak (production: 69.7 vs 79.2 degC).
    assert duty20.max() < continuous[-1] - 2.0
    # Slow cycling swings further (production: 53 K vs 35 K).
    swing20 = _final_cycle_swing(times20, duty20, 20.0)
    swing120 = _final_cycle_swing(times120, duty120, 120.0)
    assert swing120 > swing20 + 3.0
    assert np.all(np.isfinite(duty20))
