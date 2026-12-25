# 1-D rod demonstration: a short guided demonstration of the API on a textbook
# problem with illustrative (not measured) data.  It is a demo,
# not a validation result; see examples/README.md and
# VERIFICATION.md for benchmark and application cases.
import matplotlib.pyplot as plt
import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.visualization import (
    plot_cell_temperature_history,
    plot_temperature_profiles,
)

# Geometry
length = 0.5
nx = 40
k = 15.0

mesh = CartesianMesh(
    bounds=((0.0, length),),
    cells=(nx,),
)
cv = ControlVolume(mesh)

# Material: stainless-steel-like illustrative properties
density = 8000.0
specific_heat = 500.0

# Operating conditions
initial_temperature = np.full(cv.shape, 300.0)

generation = np.full(cv.shape, 2.0e5)

problem = ConductionProblem(
    cv,
    conductivity=k,
    density=density,
    specific_heat=specific_heat,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 300.0),
        PrescribedTemperature(0, "upper", 300.0),
    ],
    volumetric_heat_generation=generation,
)

dt = 1.0
n_steps = 300

result = problem.solve(
    dt=dt,
    n_steps=n_steps,
    initial_temperature=initial_temperature,
)

print("Final temperature range:")
print(result.temperatures[-1].min(), result.temperatures[-1].max())

# Temperature histories
fig1, ax1 = plot_cell_temperature_history(
    result,
    cell_indices=[0, 5, 10, 20, 30, 39],
)
ax1.set_ylabel("Temperature [K]")
ax1.set_title("Rod temperature histories")

# Spatial profiles
fig2, ax2 = plot_temperature_profiles(
    result,
    coordinates=mesh.cell_centers[0],
    steps=[0, 10, 30, 60, 120, 300],
)
ax2.set_xlabel("Position [m]")
ax2.set_ylabel("Temperature [K]")
ax2.set_title("Rod temperature profiles")

plt.show()
