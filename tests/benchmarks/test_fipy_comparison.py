"""Coarse-resolution guards for the FiPy head-to-head benchmark.

`examples/benchmark_fipy_comparison.py` solves three exact-reference
problems with this toolkit and with FiPy on identical grids.  These
tests re-run a coarse subset when FiPy is available (skipped in CI,
which does not install it) and assert that both codes meet the
reference tolerances — a cross-code regression check on the
discretisation, not a timing race.  Full tables: VERIFICATION.md
section 6.12.
"""

import numpy as np
import pytest

pytest.importorskip("fipy")

from examples.benchmark_fipy_comparison import (  # noqa: E402
    kofT_exact,
    radiation_exact,
    solve_kofT_fipy,
    solve_kofT_tat,
    solve_radiation_fipy,
    solve_radiation_tat,
    solve_transient_fipy,
    solve_transient_tat,
    transient_exact,
)


def _l2(values, exact):
    return float(np.sqrt(np.mean((np.asarray(values) - np.asarray(exact)) ** 2)))


def test_transient_both_codes_match_fourier_reference():
    n_cells, n_steps = 40, 800
    t_end = 0.1 * 0.1**2 / 1.0e-6
    x_tat, tat_values, _ = solve_transient_tat(n_cells, theta=0.5, n_steps=n_steps)
    x_fipy, fipy_values, _ = solve_transient_fipy(n_cells, n_steps=n_steps)
    exact = transient_exact(x_tat, t_end)
    tat_error = _l2(tat_values, exact)
    fipy_error = _l2(fipy_values, exact)
    # Full benchmark (2000 steps): 1.3e-4 (tat CN) and 1.8e-4 (FiPy BE)
    # at this resolution; fewer steps here, so allow a wide margin.
    assert tat_error < 1.0e-3
    assert fipy_error < 2.0e-3
    assert errors_comparable(tat_error, fipy_error)


def errors_comparable(tat_error, fipy_error):
    return tat_error < 20.0 * fipy_error and fipy_error < 20.0 * tat_error


def test_kofT_both_codes_match_kirchhoff_reference():
    n_cells = 40
    x_tat, tat_values, _ = solve_kofT_tat(n_cells)
    x_fipy, fipy_values, _ = solve_kofT_fipy(n_cells)
    exact = kofT_exact(x_tat)
    tat_error = _l2(tat_values, exact)
    fipy_error = _l2(fipy_values, exact)
    # Full benchmark at N=40: 0.012 K (toolkit) and 0.014 K (FiPy).
    assert tat_error < 0.05
    assert fipy_error < 0.05
    assert 0.2 < tat_error / fipy_error < 5.0


def test_radiation_both_codes_match_flux_balance():
    n_cells = 40
    x_tat, tat_values, _ = solve_radiation_tat(n_cells)
    x_fipy, fipy_values, _ = solve_radiation_fipy(n_cells)
    exact = radiation_exact(x_tat)
    # The exact profile is linear, which finite volumes reproduce to
    # solver precision at any resolution.
    assert _l2(tat_values, exact) < 1.0e-6
    assert _l2(fipy_values, exact) < 1.0e-6
