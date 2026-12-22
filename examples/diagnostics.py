"""Post-processing diagnostics for a transient run.

This example solves a 1-D slab and then reports the energy balance of the
final temperature field using the library's face-flux helpers:

- heat conducted into the domain across each boundary, and
- the net internal face balance in every cell (zero for a converged solve),

so a reader can see how ``cell_heat_balance`` and the ``*_heat_rate``
helpers combine.  Run from the repository root:

    python examples/diagnostics.py
"""

import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.fvm.face_flux import (
    boundary_face_heat_rate,
    cell_heat_balance,
    internal_face_heat_rate,
)
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem

# ---------------------------------------------------------------- problem
length = 0.1
nx = 40
k = 15.0

mesh = CartesianMesh(bounds=((0.0, length),), cells=(nx,))
cv = ControlVolume(mesh)

hot, cold = 400.0, 300.0

problem = ConductionProblem(
    cv,
    conductivity=k,
    density=7800.0,
    specific_heat=500.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", hot),
        PrescribedTemperature(0, "upper", cold),
    ],
)

# Steady temperature field; the helpers below take a cell-centred field.
temperature = problem.solve_steady()

# ------------------------------------------------------------- diagnostics
internal = {
    axis: internal_face_heat_rate(cv, temperature, k, axis)
    for axis in range(cv.ndim)
}
boundary = {
    (0, "lower"): boundary_face_heat_rate(cv, temperature, hot, k, 0, "lower"),
    (0, "upper"): boundary_face_heat_rate(cv, temperature, cold, k, 0, "upper"),
}

net = cell_heat_balance(
    cv,
    internal_heat_rates=internal,
    boundary_heat_rates=boundary,
)

analytic_flux = k * (hot - cold) / length
assert np.isclose(boundary[(0, "lower")].item(), analytic_flux)

print(f"Analytic heat rate: {analytic_flux:.2f} W")
print(f"Net cell balance (should be ~0): {np.abs(net).max():.3e} W")
print(f"Boundary heat rates: lower={boundary[(0, 'lower')].item():.2f} W, "
      f"upper={boundary[(0, 'upper')].item():.2f} W")
