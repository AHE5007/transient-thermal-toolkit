"""Convenience layer that assembles everything a conduction solve needs.

The solver functions take flat dictionaries of conductances and boundary
fields.  That keeps the numerical layer explicit, but a study script would
repeat the same assembly code for every run.  The builder functions here
cover that step, and ``ConductionProblem`` bundles mesh, material, boundary
conditions and source term so that a run is a single call.

Implementation layout (split from the former monolithic ``models.py``):

* :mod:`tat.drivers` - fixed-step drivers (``solve`` / ``advance`` /
  ``solve_steady``), step assembly, and the shared assembly builders
  (:func:`evaluate_source`, :func:`internal_conductances`,
  :func:`periodic_conductances`).
* :mod:`tat.nonlinear` - Picard-primed Newton iteration, the analytic
  flux Jacobian, and the enthalpy (storage) form for ``cp(T)``.
* :mod:`tat.adaptive` - the adaptive-stepping driver
  (:meth:`ConductionProblem.advance_adaptive`).

This module re-exports the public names and defines
:class:`ConductionProblem` by composing the three driver mixins, so
existing imports (``from tat.models import ConductionProblem``) are
unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from tat.adaptive import AdaptiveTimeSeriesResult, _AdaptiveMixin
from tat.drivers import (
    _DriverMixin,
    evaluate_source,
    internal_conductances,
    periodic_conductances,
)
from tat.fvm.control_volume import ControlVolume
from tat.nonlinear import PicardResult, _NonlinearMixin
from tat.properties import Material

__all__ = [
    "AdaptiveTimeSeriesResult",
    "ConductionProblem",
    "PicardResult",
    "evaluate_source",
    "internal_conductances",
    "periodic_conductances",
]


@dataclass
class ConductionProblem(_DriverMixin, _NonlinearMixin, _AdaptiveMixin):
    """A transient conduction problem ready to be advanced in time.

    Parameters
    ----------
    cv : ControlVolume
        Discretised domain.
    conductivity, density, specific_heat : float, ndarray or property
        Material data.  A property object from :mod:`tat.properties` is
        evaluated at the initial temperature before the run; constant data
        is used as given.
    boundary_conditions : sequence
        Objects from :mod:`tat.boundary_conditions`.  A boundary value may
        be a callable ``f(t)``; it is evaluated by :meth:`advance`.
    volumetric_heat_generation : float, ndarray, or callable, optional
        Volumetric heat source [W/m^3]; a callable is called as ``q(cv, t)``
        by :meth:`advance` and :meth:`advance_adaptive` (the fixed-step
        :meth:`solve` needs constant data and rejects a callable).
    contact_resistance : dict, optional
        Area-specific thermal contact resistance [m^2 K/W] on internal faces,
        ``{axis: R_contact}``.  Each value is a scalar or an array shaped
        like the internal faces of that axis.
    """

    cv: ControlVolume
    conductivity: object
    density: object
    specific_heat: object
    boundary_conditions: list = field(default_factory=list)
    volumetric_heat_generation: object = 0.0
    contact_resistance: object = None

    @classmethod
    def from_material(
        cls,
        cv: ControlVolume,
        material: Material,
        boundary_conditions: Sequence[object] | None = None,
        *,
        volumetric_heat_generation: object = 0.0,
        contact_resistance: dict | None = None,
    ) -> ConductionProblem:
        """Build a problem from a :class:`tat.properties.Material`.

        ``material`` exposes ``conductivity``, ``density`` and
        ``specific_heat``; each may be a constant, an array or a property
        object from :mod:`tat.properties`.
        """
        return cls(
            cv,
            conductivity=material.conductivity,
            density=material.density,
            specific_heat=material.specific_heat,
            boundary_conditions=list(boundary_conditions or []),
            volumetric_heat_generation=volumetric_heat_generation,
            contact_resistance=contact_resistance,
        )
