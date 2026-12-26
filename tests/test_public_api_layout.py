"""Public import surface after the models.py split (P2-11).

``tat.models`` is now a facade: ``ConductionProblem`` composes the
driver mixins from ``tat.drivers`` / ``tat.nonlinear`` /
``tat.adaptive``.  These tests pin the historical import paths and
method surface so the split cannot silently break user code.
"""

import tat
from tat.models import (
    AdaptiveTimeSeriesResult,
    ConductionProblem,
    PicardResult,
    evaluate_source,
    internal_conductances,
    periodic_conductances,
)


def test_public_names_import_from_tat_models():
    assert tat.ConductionProblem is ConductionProblem
    assert tat.AdaptiveTimeSeriesResult is AdaptiveTimeSeriesResult
    assert tat.PicardResult is PicardResult
    for name in (evaluate_source, internal_conductances, periodic_conductances):
        assert callable(name)


def test_driver_mixins_are_composed():
    import tat.adaptive as adaptive
    import tat.drivers as drivers
    import tat.nonlinear as nonlinear

    assert issubclass(ConductionProblem, drivers._DriverMixin)
    assert issubclass(ConductionProblem, nonlinear._NonlinearMixin)
    assert issubclass(ConductionProblem, adaptive._AdaptiveMixin)


def test_all_driver_methods_present():
    for name in (
        "solve",
        "advance",
        "advance_adaptive",
        "solve_steady",
        "from_material",
    ):
        assert callable(getattr(ConductionProblem, name))


def test_gci_submodule_is_public():
    import tat.gci as gci_module

    assert tat.gci is gci_module
    assert "gci" in tat.__all__
    assert callable(tat.gci.grid_convergence_index)
    assert callable(tat.gci.observed_order)
    assert callable(tat.gci.richardson_extrapolation)
