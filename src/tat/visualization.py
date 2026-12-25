"""Visualization utilities for transient thermal results."""

from numbers import Integral

import numpy as np


def _result_arrays(result):
    """Extract and validate one-dimensional transient results."""

    times = np.asarray(result.times, dtype=float)
    temperatures = np.asarray(result.temperatures, dtype=float)

    if times.ndim != 1 or times.size < 2:
        raise ValueError("result.times must be a 1D array with at least two values.")

    if temperatures.ndim != 2:
        raise ValueError("Visualization currently supports 1D temperature fields.")

    if temperatures.shape[0] != times.size:
        raise ValueError("Temperature history and time array lengths must match.")

    if temperatures.shape[1] < 1:
        raise ValueError("Temperature history must contain at least one cell.")

    if not np.all(np.isfinite(times)):
        raise ValueError("Times must contain only finite values.")

    if not np.all(np.isfinite(temperatures)):
        raise ValueError("Temperatures must contain only finite values.")

    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Times must be strictly increasing.")

    return times, temperatures


def _validate_indices(indices, upper_bound, name):
    """Validate a nonempty collection of integer indices."""

    if isinstance(indices, (bool, np.bool_)):
        raise TypeError(f"{name} must contain integer indices.")

    if isinstance(indices, Integral):
        indices = [indices]
    else:
        try:
            indices = list(indices)
        except TypeError as exc:
            raise TypeError(f"{name} must be an integer or iterable.") from exc

    if not indices:
        raise ValueError(f"{name} must not be empty.")

    validated = []

    for index in indices:
        if isinstance(index, (bool, np.bool_)) or not isinstance(
            index, Integral
        ):
            raise TypeError(f"{name} must contain only integer indices.")

        index = int(index)

        if index < 0 or index >= upper_bound:
            raise IndexError(f"{name} contains an out-of-range index.")

        validated.append(index)

    if len(set(validated)) != len(validated):
        raise ValueError(f"{name} must not contain duplicate indices.")

    return validated


def _get_pyplot():
    """Import Matplotlib only when visualization is requested."""

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for visualization. "
            "Install it with: uv add --optional visualization matplotlib"
        ) from exc

    return plt


def _history_arrays(result, ndim):
    """Extract validated times and temperatures for an ``ndim`` field."""
    times = np.asarray(result.times, dtype=float)
    temperatures = np.asarray(result.temperatures, dtype=float)

    if times.ndim != 1 or times.size < 2:
        raise ValueError("result.times must be a 1D array with at least two values.")

    if temperatures.ndim != ndim + 1:
        raise ValueError(
            f"Visualization requires {ndim}D temperature fields, got "
            f"{temperatures.ndim - 1}D."
        )

    snapshots = getattr(result, "snapshot_steps", None)
    if snapshots is not None:
        snapshots = np.asarray(snapshots, dtype=int)
        if snapshots.size != temperatures.shape[0]:
            raise ValueError("snapshot_steps must match the stored snapshots.")
        if snapshots.size < 2:
            raise ValueError("At least two stored snapshots are required.")
        times = times[snapshots]

    if temperatures.shape[0] != times.size:
        raise ValueError("Temperature history and time array lengths must match.")

    if not np.all(np.isfinite(times)):
        raise ValueError("Times must contain only finite values.")

    if not np.all(np.isfinite(temperatures)):
        raise ValueError("Temperatures must contain only finite values.")

    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Times must be strictly increasing.")

    return times, temperatures


def plot_cell_temperature_history_2d(
    result,
    cells,
    *,
    labels=None,
    ax=None,
):
    """Plot temperature histories at selected cells of a 2D field.

    ``cells`` is a sequence of ``(i, j)`` index pairs.  When ``result`` was
    produced with ``store_steps`` only the stored snapshots are plotted.
    """
    times, temperatures = _history_arrays(result, 2)

    pairs = []
    for cell in cells:
        try:
            i, j = cell
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "cells must contain (i, j) index pairs for a 2D field."
            ) from exc
        if isinstance(i, (bool, np.bool_)) or isinstance(j, (bool, np.bool_)):
            raise TypeError("cell indices must be integers.")
        if not isinstance(i, Integral) or not isinstance(j, Integral):
            raise TypeError("cell indices must be integers.")
        if not 0 <= int(i) < temperatures.shape[1] or not 0 <= int(j) < temperatures.shape[2]:
            raise IndexError("cell index is outside the field shape.")
        pairs.append((int(i), int(j)))

    if not pairs:
        raise ValueError("cells must not be empty.")

    if labels is not None and len(list(labels)) != len(pairs):
        raise ValueError("labels must match the number of selected cells.")

    plt = _get_pyplot()
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    for position, (i, j) in enumerate(pairs):
        label = (
            list(labels)[position] if labels is not None else f"Cell ({i}, {j})"
        )
        ax.plot(times, temperatures[:, i, j], label=label)

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Temperature")
    ax.set_title("Temperature History")
    ax.grid(True)
    ax.legend()

    return fig, ax


def plot_cell_temperature_history(
    result,
    cell_indices,
    *,
    labels=None,
    ax=None,
):
    """Plot temperature histories at selected cells.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes.
    """

    times, temperatures = _result_arrays(result)

    indices = _validate_indices(
        cell_indices,
        temperatures.shape[1],
        "cell_indices",
    )

    if labels is not None:
        labels = list(labels)

        if len(labels) != len(indices):
            raise ValueError("labels must match the number of selected cells.")

    plt = _get_pyplot()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    for position, cell_index in enumerate(indices):
        label = (
            labels[position]
            if labels is not None
            else f"Cell {cell_index}"
        )

        ax.plot(
            times,
            temperatures[:, cell_index],
            label=label,
        )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Temperature")
    ax.set_title("Temperature History")
    ax.grid(True)
    ax.legend()

    return fig, ax


def plot_temperature_profiles(
    result,
    coordinates,
    steps,
    *,
    labels=None,
    ax=None,
):
    """Plot spatial temperature profiles at selected time steps.

    Parameters
    ----------
    result
        TransientTimeSeriesResult.
    coordinates
        1D cell-center coordinates.
    steps
        One time-step index or an iterable of indices.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes.
    """

    times, temperatures = _result_arrays(result)

    coordinates = np.asarray(coordinates, dtype=float)

    if coordinates.ndim != 1:
        raise ValueError("coordinates must be a 1D array.")

    if coordinates.size != temperatures.shape[1]:
        raise ValueError("coordinates must match the number of cells.")

    if not np.all(np.isfinite(coordinates)):
        raise ValueError("coordinates must contain only finite values.")

    if np.any(np.diff(coordinates) <= 0.0):
        raise ValueError("coordinates must be strictly increasing.")

    selected_steps = _validate_indices(
        steps,
        temperatures.shape[0],
        "steps",
    )

    if labels is not None:
        labels = list(labels)

        if len(labels) != len(selected_steps):
            raise ValueError("labels must match the number of selected steps.")

    plt = _get_pyplot()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    for position, step in enumerate(selected_steps):
        label = (
            labels[position]
            if labels is not None
            else f"t = {times[step]:g} s"
        )

        ax.plot(
            coordinates,
            temperatures[step],
            marker="o",
            label=label,
        )

    ax.set_xlabel("Coordinate")
    ax.set_ylabel("Temperature")
    ax.set_title("Spatial Temperature Profiles")
    ax.grid(True)
    ax.legend()

    return fig, ax


def plot_temperature_contours(
    mesh,
    result,
    steps,
    *,
    labels=None,
    ax=None,
    levels=20,
    vmin=None,
    vmax=None,
):
    """Plot 2D transient temperature fields as filled contours."""

    import numpy as np

    plt = _get_pyplot()

    times = np.asarray(result.times, dtype=float)
    temperatures = np.asarray(result.temperatures, dtype=float)

    if mesh.ndim != 2:
        raise ValueError("Contour visualization requires a 2D mesh.")

    if times.ndim != 1 or times.size < 2:
        raise ValueError("result.times must be a 1D array with at least two values.")

    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("result.times must be finite and strictly increasing.")

    if temperatures.ndim != 3:
        raise ValueError(
            "2D contour visualization requires a 3D temperature array."
        )

    if temperatures.shape[0] != times.size:
        raise ValueError("Temperature and time dimensions do not match.")

    if tuple(temperatures.shape[1:]) != tuple(mesh.shape):
        raise ValueError("Temperature field shape does not match mesh shape.")

    if not np.all(np.isfinite(temperatures)):
        raise ValueError("Temperature values must be finite.")

    x, y = mesh.cell_centers

    if (
        x.ndim != 1
        or y.ndim != 1
        or x.size != mesh.shape[0]
        or y.size != mesh.shape[1]
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or np.any(np.diff(x) <= 0)
        or np.any(np.diff(y) <= 0)
    ):
        raise ValueError("Mesh cell-center coordinates must be finite and increasing.")

    if x.size < 2 or y.size < 2:
        raise ValueError("At least two cells are required in each direction.")

    selected_steps = np.atleast_1d(steps)

    if selected_steps.size == 0:
        raise ValueError("At least one time step must be selected.")

    if not np.issubdtype(selected_steps.dtype, np.integer):
        raise TypeError("Step indices must be integers.")

    if np.any(selected_steps < 0) or np.any(selected_steps >= times.size):
        raise IndexError("A selected time step is out of range.")

    if np.unique(selected_steps).size != selected_steps.size:
        raise ValueError("Selected time steps must be unique.")

    color_min, color_max = _temperature_color_limits(
    temperatures[selected_steps],
    vmin=vmin,
    vmax=vmax,
    )

    if not isinstance(levels, (int, np.integer)) or levels < 2:
        raise ValueError("levels must be an integer greater than or equal to 2.")

    if labels is not None:
        if len(labels) != selected_steps.size:
            raise ValueError("Number of labels must match number of selected steps.")
        if not all(isinstance(label, str) for label in labels):
            raise TypeError("Labels must be strings.")

    if ax is not None:
        if selected_steps.size != 1:
            raise ValueError(
                "An existing Axes can only be used with one selected step."
            )
        fig = ax.figure
        plot_axes = [ax]
    else:
        fig, created_axes = plt.subplots(
            1,
            selected_steps.size,
            squeeze=False,
            figsize=(6 * selected_steps.size, 5),
        )
        plot_axes = list(created_axes.ravel())

    X, Y = np.meshgrid(x, y, indexing="xy")

    for i, step in enumerate(selected_steps):
        axis = plot_axes[i]
        field = temperatures[step]

        contour = axis.contourf(
            X,
            Y,
            field.T,
            levels=levels,
            vmin=color_min,
            vmax=color_max,
        )

        fig.colorbar(contour, ax=axis)

        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_title(
            labels[i] if labels is not None else f"Time = {times[step]:g}"
        )
        axis.set_aspect("equal")

    return fig, np.asarray(plot_axes, dtype=object)

def plot_temperature_slices(
    mesh,
    result,
    step,
    *,
    xy_index=None,
    xz_index=None,
    yz_index=None,
    levels=20,
    vmin=None,
    vmax=None,
):
    """Plot XY, XZ, and YZ slices of a 3D transient temperature field."""

    plt = _get_pyplot()

    times = np.asarray(result.times, dtype=float)
    temperatures = np.asarray(result.temperatures, dtype=float)

    if mesh.ndim != 3:
        raise ValueError("3D slice visualization requires a 3D mesh.")

    if times.ndim != 1 or times.size < 2:
        raise ValueError("result.times must be a 1D array with at least two values.")

    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("result.times must be finite and strictly increasing.")

    if temperatures.ndim != 4:
        raise ValueError(
            "3D slice visualization requires a 4D temperature array."
        )

    if temperatures.shape[0] != times.size:
        raise ValueError("Temperature and time dimensions do not match.")

    if tuple(temperatures.shape[1:]) != tuple(mesh.shape):
        raise ValueError("Temperature field shape does not match mesh shape.")

    if not np.all(np.isfinite(temperatures)):
        raise ValueError("Temperature values must be finite.")

    if isinstance(step, (bool, np.bool_)) or not isinstance(
        step, (int, np.integer)
    ):
        raise TypeError("step must be an integer.")

    if step < 0 or step >= times.size:
        raise IndexError("Selected time step is out of range.")

    if not isinstance(levels, (int, np.integer)) or isinstance(
        levels, (bool, np.bool_)
    ) or levels < 2:
        raise ValueError("levels must be an integer greater than or equal to 2.")

    nx, ny, nz = mesh.shape

    if min(nx, ny, nz) < 2:
        raise ValueError("At least two cells are required in each direction.")

    def validate_slice_index(index, size, name):
        if index is None:
            return size // 2

        if isinstance(index, (bool, np.bool_)) or not isinstance(
            index, (int, np.integer)
        ):
            raise TypeError(f"{name} must be an integer.")

        if index < 0 or index >= size:
            raise IndexError(f"{name} is out of range.")

        return int(index)

    xy_index = validate_slice_index(xy_index, nz, "xy_index")
    xz_index = validate_slice_index(xz_index, ny, "xz_index")
    yz_index = validate_slice_index(yz_index, nx, "yz_index")

    x, y, z = mesh.cell_centers

    for coordinates, size, name in (
        (x, nx, "x"),
        (y, ny, "y"),
        (z, nz, "z"),
    ):
        if (
            coordinates.ndim != 1
            or coordinates.size != size
            or not np.all(np.isfinite(coordinates))
            or np.any(np.diff(coordinates) <= 0)
        ):
            raise ValueError(
                f"{name} cell-center coordinates must be finite and increasing."
            )

    field = temperatures[step]

    color_min, color_max = _temperature_color_limits(
        field,
        vmin=vmin,
        vmax=vmax,
    )

    fig, created_axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        squeeze=False,
    )
    axes = created_axes.ravel()

    # XY plane: fixed z, x horizontal, y vertical.
    X, Y = np.meshgrid(x, y, indexing="xy")
    contour = axes[0].contourf(
        X, Y, field[:, :, xy_index].T, levels=levels, vmin=color_min,vmax=color_max
    )
    fig.colorbar(contour, ax=axes[0])
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title(f"XY slice (z index = {xy_index})")
    axes[0].set_aspect("equal")

    # XZ plane: fixed y, x horizontal, z vertical.
    X, Z = np.meshgrid(x, z, indexing="xy")
    contour = axes[1].contourf(
        X, Z, field[:, xz_index, :].T, levels=levels, vmin=color_min,vmax=color_max
    )
    fig.colorbar(contour, ax=axes[1])
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("z")
    axes[1].set_title(f"XZ slice (y index = {xz_index})")
    axes[1].set_aspect("equal")

    # YZ plane: fixed x, y horizontal, z vertical.
    Y, Z = np.meshgrid(y, z, indexing="xy")
    contour = axes[2].contourf(
        Y, Z, field[yz_index, :, :].T, levels=levels, vmin=color_min,vmax=color_max
    )
    fig.colorbar(contour, ax=axes[2])
    axes[2].set_xlabel("y")
    axes[2].set_ylabel("z")
    axes[2].set_title(f"YZ slice (x index = {yz_index})")
    axes[2].set_aspect("equal")

    fig.suptitle(f"Temperature slices at time = {times[step]:g}")

    return fig, axes

def _temperature_color_limits(temperatures, vmin=None, vmax=None):
    """Determine and validate shared temperature color limits."""

    values = np.asarray(temperatures, dtype=float)

    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Temperature values must be finite and non-empty.")

    data_min = float(np.min(values))
    data_max = float(np.max(values))

    def validate_limit(value, name):
        if value is None:
            return None

        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must be a finite number.")

        value = float(value)

        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")

        return value

    vmin = validate_limit(vmin, "vmin")
    vmax = validate_limit(vmax, "vmax")

    lower = data_min if vmin is None else vmin
    upper = data_max if vmax is None else vmax

    if lower > upper:
        raise ValueError("vmin must be less than vmax.")

    if lower == upper:
        if vmin is not None or vmax is not None:
            raise ValueError("vmin must be strictly less than vmax.")

        delta = max(abs(lower) * 1e-6, 1e-6)
        lower -= delta
        upper += delta

    return lower, upper
