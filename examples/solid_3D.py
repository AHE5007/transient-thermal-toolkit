# 3-D solid demonstration: a short guided demonstration of the API on a textbook
# problem with illustrative (not measured) data.  It is a demo,
# not a validation result; see examples/README.md and
# VERIFICATION.md for benchmark and application cases.
import matplotlib.pyplot as plt
import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.visualization import plot_temperature_slices

# Geometry
lx = 0.10
ly = 0.08
lz = 0.06

nx = 20
ny = 16
nz = 12

k = 35.0

mesh = CartesianMesh(
    bounds=((0.0, lx), (0.0, ly), (0.0, lz)),
    cells=(nx, ny, nz),
)
cv = ControlVolume(mesh)

# Material properties
density = 7800.0
specific_heat = 500.0

initial_temperature = np.full(cv.shape, 300.0)

# Central volumetric heat generation
x, y, z = mesh.cell_centers

X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

source = np.zeros(cv.shape)

source_region = (
    (np.abs(X - lx / 2) <= 0.01)
    & (np.abs(Y - ly / 2) <= 0.01)
    & (np.abs(Z - lz / 2) <= 0.01)
)

source[source_region] = 2.0e7

# Transient simulation
dt = 0.1
n_steps = 100

problem = ConductionProblem(
    cv,
    conductivity=k,
    density=density,
    specific_heat=specific_heat,
    boundary_conditions=[
        PrescribedTemperature(axis, side, 300.0)
        for axis in range(3)
        for side in ("lower", "upper")
    ],
    volumetric_heat_generation=source,
)

result = problem.solve(
    dt=dt,
    n_steps=n_steps,
    initial_temperature=initial_temperature,
)

print("Final maximum temperature:", result.temperatures[-1].max())
print("Final minimum temperature:", result.temperatures[-1].min())

# Orthogonal temperature slices
fig, axes = plot_temperature_slices(
    mesh,
    result,
    step=100,
)

fig.suptitle("3D solid temperature distribution")
plt.show()
