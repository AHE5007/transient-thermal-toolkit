"""Behaviour of the BE-CN adaptive-step indicator (heuristic controller).

The estimator ``D = |T_cn - T_be|`` is analysed in
``examples/adaptive_estimator_study.py`` against exact semi-discrete
one-step errors, step doubling, and an embedded Dormand-Prince pair.
These tests pin the conclusions on the smooth two-mode slab problem:

* D estimates the backward-Euler local error closely and bounds the
  accepted Crank-Nicolson local error from above (conservative), with
  a margin that grows as dt shrinks;
* step doubling and the RK45 embedded estimate have effectivity ~1
  for their target solutions at resolved step sizes;
* ``advance_adaptive`` global error tracks the requested ``rtol``
  proportionally over decades.
"""

import numpy as np
import pytest

from examples.adaptive_estimator_study import make_case, semi_exact, single_step_errors


@pytest.fixture(scope="module")
def case():
    return make_case()


@pytest.fixture(scope="module")
def one_step(case):
    return {dt: single_step_errors(case, dt) for dt in (2.0, 5.0, 10.0)}


def test_be_cn_difference_estimates_be_error(one_step):
    for row in one_step.values():
        # D is the BE local error to leading order (CN error is higher
        # order), so the effectivity against BE is close to 1.
        assert 0.9 < row["difference_over_true_be"] < 1.2


def test_be_cn_difference_is_conservative_for_cn(one_step):
    for row in one_step.values():
        assert row["difference_over_true_cn"] > 1.0
    # The margin grows as dt decreases (asymptotically ~ 1/(lambda dt)).
    assert one_step[2.0]["difference_over_true_cn"] > 3.0 * one_step[10.0]["difference_over_true_cn"]
    assert one_step[10.0]["difference_over_true_cn"] > 10.0


def test_step_doubling_effectivity_is_near_one(one_step):
    assert one_step[5.0]["step_doubling_effectivity"] == pytest.approx(1.0, abs=0.1)


def test_rk45_embedded_effectivity_is_near_one_for_rk4(one_step):
    # The embedded estimate targets the 4th-order companion solution.
    effectivity = one_step[5.0]["rk45_effectivity_vs_rk4"]
    assert 0.6 < effectivity < 1.1


def test_rtol_tracks_global_error_proportionally(case):
    t_end = 300.0
    reference = semi_exact(case, case["initial"], t_end)
    errors = {}
    for rtol in (1e-3, 1e-4, 1e-5):
        result = case["problem"].advance_adaptive(
            t_end,
            initial_temperature=case["initial"].copy(),
            rtol=rtol,
            atol=1e-10,
            max_steps=100000,
        )
        errors[rtol] = np.max(np.abs(result.final_temperature.ravel() - reference))

    assert errors[1e-3] > errors[1e-4] > errors[1e-5]
    # Roughly proportional tracking: one decade of rtol buys roughly
    # one decade of global error.
    for tighter, looser in ((1e-4, 1e-3), (1e-5, 1e-4)):
        ratio = errors[tighter] / errors[looser]
        assert 0.03 < ratio < 0.35
    assert errors[1e-5] < 1e-3
