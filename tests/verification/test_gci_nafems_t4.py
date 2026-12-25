"""Three-grid GCI study of NAFEMS T4 through the toolkit's own ``tat.gci``.

The study grids and quantity of interest match
``examples/gci_study_nafems_t4.py`` (and the published-value test in
``test_external_benchmarks.py``): the surface temperature at
(0.6 m, 0.2 m), reference 18.25 degC.  Systematic refinement with
r = 2 over nx = 30, 60, 120, 240 puts both consecutive triples in the
asymptotic range: observed order ~2 (the formal order), asymptotic
ratio ~1, and Richardson-extrapolated values that agree with each
other and with the published reference far more tightly than either
raw grid value.
"""

import pytest

from examples.gci_study_nafems_t4 import REFERENCE, WIDTH, gci_triples, solve_t4


@pytest.fixture(scope="module")
def study():
    rows = []
    for nx in (30, 60, 120, 240):
        result = solve_t4(nx)
        rows.append(
            {
                "nx": nx,
                "dx_m": WIDTH / nx,
                "qoi_K": result["qoi_K"],
                "status": "success",
            }
        )
    triples = [t for t in gci_triples(rows) if t["status"] == "success"]
    return rows, triples


def test_t4_qoi_converges_monotonically_to_published_value(study):
    rows, _ = study
    values = [row["qoi_K"] for row in rows]

    # Monotone convergence from above towards 18.25 degC.
    assert values[0] > values[1] > values[2] > values[3] > REFERENCE
    # The finest grid is within 0.1 % of the published value.
    assert abs(values[-1] - REFERENCE) / REFERENCE < 0.001


def test_t4_gci_finest_triple_is_in_asymptotic_range(study):
    _, triples = study
    assert len(triples) == 2
    finest = triples[-1]

    # Observed order matches the formal second order of the scheme.
    assert finest["observed_order_p"] == pytest.approx(2.0, abs=0.05)
    # Asymptotic ratio ~1: the grids are in the asymptotic range.
    assert finest["asymptotic_ratio"] == pytest.approx(1.0, abs=0.01)
    # Fine-grid discretisation uncertainty is tiny.
    assert finest["gci_fine_pct"] < 0.01
    assert finest["gci_medium_pct"] > finest["gci_fine_pct"]


def test_t4_gci_extrapolated_value_beats_published_reference_check(study):
    rows, triples = study
    finest = triples[-1]

    # Extrapolated continuum value agrees with the published 18.25 degC
    # to within 0.05 % (observed: 0.02 % - the published value carries
    # only three significant figures).
    extrapolated_error = abs(finest["extrapolated_K"] - REFERENCE) / REFERENCE
    assert extrapolated_error < 5e-4
    # And extrapolation improves on the finest raw grid value.
    assert abs(finest["extrapolated_K"] - REFERENCE) < abs(
        rows[-1]["qoi_K"] - REFERENCE
    )


def test_t4_gci_triples_agree_on_extrapolated_value(study):
    _, triples = study
    first, second = triples
    # Both triples are asymptotic (ratio ~1, p ~2) ...
    for triple in triples:
        assert triple["asymptotic_ratio"] == pytest.approx(1.0, abs=0.01)
        assert triple["observed_order_p"] == pytest.approx(2.0, abs=0.1)
    # ... so their independent extrapolations coincide tightly.
    assert abs(first["extrapolated_K"] - second["extrapolated_K"]) < 1e-4
