# Scientific benchmark examples

The examples use the same interface as the library. If you prefer
[`uv`](https://docs.astral.sh/uv/), the commands below work unchanged; plain
`python` with an editable install works just as well.

## 2D transient square plate

`benchmark_plate_2d.py` solves transient conduction in a homogeneous square
plate that starts at a uniform temperature and is suddenly subjected to a
uniform prescribed temperature on all four boundaries. The numerical solution
uses the toolkit's backward-Euler finite-volume solver. A double Fourier-series
solution provides an analytical reference at cell centers.

Run from the repository root:

```bash
uv sync --extra visualization
uv run --extra visualization python examples/benchmark_plate_2d.py
```

The example creates the following under `results/benchmark_plate_2d/`:

- `temperature_evolution.png` — six temperature contour snapshots
- `numerical_analytical_error.png` — FVM/reference/error contour comparison
- `surface_and_center_history.png` — 3D temperature surface and center history
- `benchmark_data.npz` — simulation arrays and final analytical comparison
- `validation_report.txt` — model setup and error metrics

The model, material, mesh, time step, and Fourier-series mode limit are
configurable near the top of the script.


## Iterative linear solvers

The linear-system layer uses SciPy's sparse iterative solvers; the toolkit
does not reimplement Krylov algorithms. The direct solver remains the default.
For a transient conduction solve, select an iterative method and pass its
SciPy options separately:

```python
result = solve_transient_conduction(
    cv,
    density=rho,
    specific_heat=cp,
    dt=dt,
    old_temperature=temperature,
    internal_conductances=internal,
    boundary_conductances=boundary,
    boundary_temperatures=boundary_temperature,
    linear_solver="cg",
    solver_options={"rtol": 1e-9, "atol": 0.0, "maxiter": 2000},
)
```

Available methods are `cg`, `gmres`, `bicgstab`, and `minres`. Choose a method
according to the matrix properties: CG requires a symmetric positive-definite
system; MINRES requires a symmetric system; GMRES and BiCGSTAB support general
nonsymmetric systems. The result reports convergence status, iteration count,
and final residual. For multi-step runs, these diagnostics are available as
`result.converged` and `result.iterations` arrays.

Jacobi and ILU preconditioners are available from `tat.solvers.iterative`:

```python
from tat.solvers.iterative import make_jacobi_preconditioner

M = make_jacobi_preconditioner(matrix)
result = solve_iterative(matrix, rhs, method="cg", M=M)
```

SciPy's preconditioner convention is used: `M` approximates the inverse of
the system matrix. ILU is generally appropriate for GMRES/BiCGSTAB; it is not
automatically suitable for CG or MINRES because those methods impose symmetry
requirements on the preconditioner.
