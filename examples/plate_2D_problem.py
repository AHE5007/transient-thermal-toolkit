"""2D transient plate written with the ConductionProblem API."""

import numpy as np

from tat.boundary_conditions import PrescribedTemperature
from tat.fvm.control_volume import ControlVolume
from tat.mesh.structured import CartesianMesh
from tat.models import ConductionProblem
from tat.visualization import plot_temperature_contours

length_x = 0.20
length_y = 0.12
nx, ny = 40, 24

mesh = CartesianMesh(
    bounds=((0.0, length_x), (0.0, length_y)),
    cells=(nx, ny),
)
cv = ControlVolume(mesh)

problem = ConductionProblem(
    cv,
    conductivity=20.0,
    density=2700.0,
    specific_heat=900.0,
    boundary_conditions=[
        PrescribedTemperature(0, "lower", 400.0),
        PrescribedTemperature(0, "upper", 400.0),
        PrescribedTemperature(1, "lower", 400.0),
        PrescribedTemperature(1, "upper", 400.0),
    ],
)

dt = 5.0
result = problem.solve(
    dt=dt,
    n_steps=40,
    initial_temperature=np.full(cv.shape, 300.0),
)

print("Final temperature range:")
print(result.final_temperature.min(), result.final_temperature.max())

plot_temperature_contours(mesh, result, steps=[0, 10, 20, 40])
