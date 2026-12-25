# 2-D plate demonstration: a short guided demonstration of the API on a textbook
# problem with illustrative (not measured) data.  It is a demo,
# not a validation result; see examples/README.md and
# VERIFICATION.md for benchmark and application cases.
import matplotlib.pyplot as plt
import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.visualization import plot_temperature_contours

# Geometry
lx = 0.20
ly = 0.12

nx = 40
ny = 24

k = 20.0

mesh = CartesianMesh(
    bounds=((0.0, lx), (0.0, ly)),
    cells=(nx, ny),
)
cv = ControlVolume(mesh)

# Material properties
density = 2700.0
specific_heat = 900.0

# Initial and boundary temperatures
initial_temperature = np.full(cv.shape, 300.0)

# Localized heat source
x, y = mesh.cell_centers
X, Y = np.meshgrid(x, y, indexing="ij")

source = np.zeros(cv.shape)

source_region = (
    (X >= 0.08)
    & (X <= 0.12)
    & (Y >= 0.045)
    & (Y <= 0.075)
)

source[source_region] = 5.0e6

# Transient simulation
dt = 0.5
n_steps = 200

problem = ConductionProblem(
    cv,
    conductivity=k,
    density=density,
    specific_heat=specific_heat,
    boundary_conditions=[
        PrescribedTemperature(axis, side, 300.0)
        for axis in range(2)
        for side in ("lower", "upper")
    ],
    volumetric_heat_generation=source,
)

result = problem.solve(
    dt=dt,
    n_steps=n_steps,
    initial_temperature=initial_temperature,
)

print("Maximum final temperature:", result.temperatures[-1].max())
print("Minimum final temperature:", result.temperatures[-1].min())

# Temperature contours
fig, axes = plot_temperature_contours(
    mesh,
    result,
    steps=[0, 20, 50, 100, 200],
    levels=25,
)

fig.suptitle("Transient heating of a rectangular plate")
plt.show()
