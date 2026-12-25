# 1-D visualization demonstration: a short guided demonstration of the API on a textbook
# problem with illustrative (not measured) data.  It is a demo,
# not a validation result; see examples/README.md and
# VERIFICATION.md for benchmark and application cases.
import matplotlib.pyplot as plt
import numpy as np

from tat.fvm.control_volume import ControlVolume
from tat.fvm.solver import solve_transient_conduction_steps
from tat.mesh.structured import CartesianMesh
from tat.visualization import (
    plot_cell_temperature_history,
    plot_temperature_profiles,
)

mesh = CartesianMesh(
    bounds=((0.0, 1.0),),
    cells=(20,),
)

cv = ControlVolume(mesh)

initial_temperature = np.full(cv.shape, 400.0)

result = solve_transient_conduction_steps(
    cv,
    density=1000.0,
    specific_heat=2000.0,
    dt=0.1,
    initial_temperature=initial_temperature,
    n_steps=100,
    internal_conductances={
        0: np.full(19, 10.0),
    },
)

plot_cell_temperature_history(
    result,
    cell_indices=[0, 5, 10, 19],
)

plot_temperature_profiles(
    result,
    coordinates=mesh.cell_centers[0],
    steps=[0, 25, 50, 100],
)

plt.show()
