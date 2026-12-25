
import numpy as np
import pytest

pytest.importorskip("matplotlib")

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace

from tat.fvm.solver import TransientTimeSeriesResult
from tat.mesh.structured import CartesianMesh
from tat.visualization import (
    plot_cell_temperature_history,
    plot_temperature_contours,
    plot_temperature_profiles,
    plot_temperature_slices,
)


@pytest.fixture
def result():
    return TransientTimeSeriesResult(
        times=np.array([0.0, 0.5, 1.0]),
        temperatures=np.array([
            [400.0, 350.0, 300.0],
            [380.0, 345.0, 310.0],
            [360.0, 340.0, 320.0],
        ]),
        residual_norms=np.zeros(2),
        relative_residuals=np.zeros(2),
    )


# ---------------------------------------------------------------------
# Phase 7.2: 1D visualization
# ---------------------------------------------------------------------

def test_plot_cell_temperature_history(result):
    fig, ax = plot_cell_temperature_history(
        result,
        cell_indices=[0, 2],
    )

    assert len(ax.lines) == 2
    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        result.temperatures[:, 0],
    )
    np.testing.assert_array_equal(
        ax.lines[1].get_ydata(),
        result.temperatures[:, 2],
    )

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_cell_temperature_history_with_labels(result):
    fig, ax = plot_cell_temperature_history(
        result,
        cell_indices=[1, 2],
        labels=["Middle", "Right"],
    )

    assert [line.get_label() for line in ax.lines] == [
        "Middle",
        "Right",
    ]

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_cell_temperature_history_with_existing_axes(result):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()

    returned_fig, returned_ax = plot_cell_temperature_history(
        result,
        cell_indices=1,
        ax=ax,
    )

    assert returned_fig is fig
    assert returned_ax is ax

    plt.close(fig)


def test_plot_cell_temperature_history_rejects_invalid_index(result):
    with pytest.raises(IndexError):
        plot_cell_temperature_history(result, cell_indices=3)


def test_plot_cell_temperature_history_rejects_empty_selection(result):
    with pytest.raises(ValueError):
        plot_cell_temperature_history(result, cell_indices=[])


def test_plot_temperature_profiles(result):
    coordinates = np.array([0.1, 0.5, 0.9])

    fig, ax = plot_temperature_profiles(
        result,
        coordinates,
        steps=[0, 2],
    )

    assert len(ax.lines) == 2

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        coordinates,
    )

    np.testing.assert_array_equal(
        ax.lines[1].get_ydata(),
        result.temperatures[2],
    )

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_profiles_rejects_invalid_step(result):
    with pytest.raises(IndexError):
        plot_temperature_profiles(
            result,
            coordinates=[0.1, 0.5, 0.9],
            steps=3,
        )


def test_plot_temperature_profiles_rejects_wrong_coordinates(result):
    with pytest.raises(ValueError):
        plot_temperature_profiles(
            result,
            coordinates=[0.1, 0.5],
            steps=1,
        )


def test_plot_temperature_profiles_rejects_nonmonotonic_coordinates(result):
    with pytest.raises(ValueError):
        plot_temperature_profiles(
            result,
            coordinates=[0.1, 0.9, 0.5],
            steps=1,
        )


def test_plot_temperature_profiles_rejects_wrong_labels(result):
    with pytest.raises(ValueError):
        plot_temperature_profiles(
            result,
            coordinates=[0.1, 0.5, 0.9],
            steps=[0, 1],
            labels=["Initial"],
        )


# ---------------------------------------------------------------------
# Phase 7.3: 2D temperature contours
# ---------------------------------------------------------------------

def make_2d_result(mesh, n_times=3):
    nx, ny = mesh.shape
    x, y = mesh.cell_centers

    temperatures = np.empty((n_times, nx, ny))

    for step in range(n_times):
        for i in range(nx):
            for j in range(ny):
                temperatures[step, i, j] = (
                    100.0 * step + 10.0 * x[i] + y[j]
                )

    return SimpleNamespace(
        times=np.arange(n_times, dtype=float),
        temperatures=temperatures,
    )


def test_plot_temperature_contours_multiple_steps():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    fig, axes = plot_temperature_contours(
        mesh,
        result,
        steps=[0, 2],
    )

    assert len(axes) == 2
    assert axes[0].get_title()
    assert axes[1].get_title()
    assert axes[0].get_xlabel()
    assert axes[0].get_ylabel()

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_contours_with_labels():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    fig, axes = plot_temperature_contours(
        mesh,
        result,
        steps=[0, 2],
        labels=["Initial", "Final"],
    )

    assert "Initial" in axes[0].get_title()
    assert "Final" in axes[1].get_title()

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_contours_with_existing_axes():
    import matplotlib.pyplot as plt

    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    fig, ax = plt.subplots()

    returned_fig, axes = plot_temperature_contours(
        mesh,
        result,
        steps=1,
        ax=ax,
    )

    assert returned_fig is fig
    assert len(axes) == 1
    assert axes[0] is ax

    plt.close(fig)


def test_plot_temperature_contours_rejects_non_2d_mesh():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0),),
        cells=(3,),
    )
    result = SimpleNamespace(
        times=np.array([0.0]),
        temperatures=np.array([[300.0, 310.0, 320.0]]),
    )

    with pytest.raises(ValueError):
        plot_temperature_contours(mesh, result, steps=0)


def test_plot_temperature_contours_rejects_shape_mismatch():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = SimpleNamespace(
        times=np.array([0.0, 1.0]),
        temperatures=np.zeros((2, 2, 3)),
    )

    with pytest.raises(ValueError):
        plot_temperature_contours(mesh, result, steps=0)


def test_plot_temperature_contours_rejects_invalid_step():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    with pytest.raises(IndexError):
        plot_temperature_contours(mesh, result, steps=3)


def test_plot_temperature_contours_rejects_single_cell_direction():
    mesh = CartesianMesh(
        bounds=((0.0, 1.0), (0.0, 2.0)),
        cells=(1, 2),
    )
    result = make_2d_result(mesh, n_times=1)

    with pytest.raises(ValueError):
        plot_temperature_contours(mesh, result, steps=0)


def make_3d_result(mesh, n_times=3):
    nx, ny, nz = mesh.shape
    x, y, z = mesh.cell_centers

    temperatures = np.empty((n_times, nx, ny, nz))

    for step in range(n_times):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    temperatures[step, i, j, k] = (
                        100.0 * step + 10.0 * x[i] + 2.0 * y[j] + z[k]
                    )

    return SimpleNamespace(
        times=np.arange(n_times, dtype=float),
        temperatures=temperatures,
    )


def test_plot_temperature_slices():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    fig, axes = plot_temperature_slices(mesh, result, step=1)

    assert len(axes) == 3
    assert [ax.get_xlabel() for ax in axes] == ["x", "x", "y"]
    assert [ax.get_ylabel() for ax in axes] == ["y", "z", "z"]

    assert "XY slice" in axes[0].get_title()
    assert "XZ slice" in axes[1].get_title()
    assert "YZ slice" in axes[2].get_title()

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_slices_with_custom_indices():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    fig, axes = plot_temperature_slices(
        mesh,
        result,
        step=2,
        xy_index=1,
        xz_index=0,
        yz_index=2,
    )

    assert "z index = 1" in axes[0].get_title()
    assert "y index = 0" in axes[1].get_title()
    assert "x index = 2" in axes[2].get_title()

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_slices_rejects_non_3d_mesh():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = SimpleNamespace(
        times=np.array([0.0, 1.0]),
        temperatures=np.zeros((2, 3, 2)),
    )

    with pytest.raises(ValueError):
        plot_temperature_slices(mesh, result, step=0)


def test_plot_temperature_slices_rejects_invalid_step():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    with pytest.raises(IndexError):
        plot_temperature_slices(mesh, result, step=3)


def test_plot_temperature_slices_rejects_invalid_slice_index():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    with pytest.raises(IndexError):
        plot_temperature_slices(
            mesh, result, step=0, xy_index=4
        )


def test_plot_temperature_slices_rejects_shape_mismatch():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = SimpleNamespace(
        times=np.array([0.0, 1.0]),
        temperatures=np.zeros((2, 3, 2, 3)),
    )

    with pytest.raises(ValueError):
        plot_temperature_slices(mesh, result, step=0)

def test_plot_temperature_contours_uses_shared_color_limits():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    fig, axes = plot_temperature_contours(
        mesh, result, steps=[0, 2]
    )

    limits = [ax.collections[0].get_clim() for ax in axes]

    assert limits[0] == limits[1]

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_contours_accepts_custom_color_limits():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    fig, axes = plot_temperature_contours(
        mesh, result, steps=[0, 2], vmin=0.0, vmax=300.0
    )

    for ax in axes:
        assert ax.collections[0].get_clim() == (0.0, 300.0)

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_contours_rejects_invalid_color_limits():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0)),
        cells=(3, 2),
    )
    result = make_2d_result(mesh)

    with pytest.raises(ValueError):
        plot_temperature_contours(
            mesh, result, steps=[0, 2], vmin=300.0, vmax=100.0
        )


def test_plot_temperature_slices_uses_shared_color_limits():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    fig, axes = plot_temperature_slices(mesh, result, step=1)

    limits = [ax.collections[0].get_clim() for ax in axes]

    assert limits[0] == limits[1] == limits[2]

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_slices_accepts_custom_color_limits():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    fig, axes = plot_temperature_slices(
        mesh, result, step=1, vmin=0.0, vmax=300.0
    )

    for ax in axes:
        assert ax.collections[0].get_clim() == (0.0, 300.0)

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_temperature_slices_rejects_invalid_color_limits():
    mesh = CartesianMesh(
        bounds=((0.0, 3.0), (0.0, 2.0), (0.0, 4.0)),
        cells=(3, 2, 4),
    )
    result = make_3d_result(mesh)

    with pytest.raises(ValueError):
        plot_temperature_slices(
            mesh, result, step=1, vmin=300.0, vmax=100.0
        )


# ---------------------------------------------------------------------
# 2D cell histories
# ---------------------------------------------------------------------

def _result_2d():
    return TransientTimeSeriesResult(
        times=np.array([0.0, 1.0, 2.0]),
        temperatures=np.array(
            [
                [[400.0, 350.0], [300.0, 320.0]],
                [[380.0, 345.0], [310.0, 330.0]],
                [[360.0, 340.0], [320.0, 340.0]],
            ]
        ),
        residual_norms=np.zeros(2),
        relative_residuals=np.zeros(2),
    )


def test_plot_cell_temperature_history_2d():
    from tat.visualization import plot_cell_temperature_history_2d

    result = _result_2d()
    fig, ax = plot_cell_temperature_history_2d(result, [(0, 0), (1, 1)])

    assert len(ax.lines) == 2
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [400.0, 380.0, 360.0])
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), [320.0, 330.0, 340.0])

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_cell_temperature_history_2d_rejects_bad_inputs():
    from tat.visualization import plot_cell_temperature_history_2d

    result = _result_2d()

    with pytest.raises(ValueError, match="index pairs"):
        plot_cell_temperature_history_2d(result, [1])
    with pytest.raises(ValueError, match="must not be empty"):
        plot_cell_temperature_history_2d(result, [])
    with pytest.raises(IndexError):
        plot_cell_temperature_history_2d(result, [(5, 0)])
    with pytest.raises(TypeError, match="integers"):
        plot_cell_temperature_history_2d(result, [(0.5, 0)])
    with pytest.raises(ValueError, match="labels"):
        plot_cell_temperature_history_2d(result, [(0, 0)], labels=["a", "b"])


def test_plot_cell_temperature_history_2d_rejects_a_1d_result(result):
    from tat.visualization import plot_cell_temperature_history_2d

    with pytest.raises(ValueError, match="2D"):
        plot_cell_temperature_history_2d(result, [(0, 0)])


def test_plot_cell_temperature_history_2d_uses_stored_snapshots():
    from tat.visualization import plot_cell_temperature_history_2d

    full = _result_2d()
    sparse = TransientTimeSeriesResult(
        times=full.times,
        temperatures=full.temperatures[[0, 2]],
        residual_norms=full.residual_norms,
        relative_residuals=full.relative_residuals,
        snapshot_steps=np.array([0, 2]),
    )

    fig, ax = plot_cell_temperature_history_2d(sparse, [(0, 0)])
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0.0, 2.0])
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [400.0, 360.0])

    import matplotlib.pyplot as plt
    plt.close(fig)


# ---------------------------------------------------------------------
# Input validation: malformed results and selections are rejected with
# clear errors instead of producing misleading plots.
# ---------------------------------------------------------------------


def _bad_result(times, temperatures):
    times = np.asarray(times, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)
    return TransientTimeSeriesResult(
        times=times,
        temperatures=temperatures,
        residual_norms=np.zeros(max(len(times) - 1, 0)),
        relative_residuals=np.zeros(max(len(times) - 1, 0)),
    )


def test_history_rejects_single_time_value(result):
    bad = _bad_result([0.0], [[300.0, 310.0, 320.0]])
    with pytest.raises(ValueError, match="at least two"):
        plot_cell_temperature_history(bad, cell_indices=[0])


def test_history_rejects_non_increasing_times(result):
    bad = _bad_result([0.0, 0.0, 1.0], result.temperatures)
    with pytest.raises(ValueError, match="strictly increasing"):
        plot_cell_temperature_history(bad, cell_indices=[0])


def test_history_rejects_mismatched_lengths(result):
    bad = _bad_result([0.0, 1.0], result.temperatures)
    with pytest.raises(ValueError, match="lengths must match"):
        plot_cell_temperature_history(bad, cell_indices=[0])


def test_history_rejects_non_finite_temperatures(result):
    temps = result.temperatures.copy()
    temps[0, 0] = np.nan
    bad = _bad_result(result.times, temps)
    with pytest.raises(ValueError, match="finite"):
        plot_cell_temperature_history(bad, cell_indices=[0])


def test_history_rejects_duplicate_and_non_integer_indices(result):
    with pytest.raises(ValueError, match="duplicate"):
        plot_cell_temperature_history(result, cell_indices=[0, 0])
    with pytest.raises(TypeError):
        plot_cell_temperature_history(result, cell_indices=[0.5])


def test_history_rejects_mismatched_labels(result):
    with pytest.raises(ValueError, match="labels must match"):
        plot_cell_temperature_history(result, cell_indices=[0, 1], labels=["only"])


def test_profiles_reject_non_finite_coordinates(result):
    with pytest.raises(ValueError, match="finite"):
        plot_temperature_profiles(
            result, coordinates=np.array([0.25, np.nan, 0.75]), steps=[0]
        )


def test_contours_reject_bad_step_selection(result):
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(3, 2))
    field = _bad_result(
        result.times, np.full((3, 3, 2), 350.0)
    )
    with pytest.raises(ValueError, match="At least one"):
        plot_temperature_contours(mesh, field, steps=[])
    with pytest.raises(IndexError, match="out of range"):
        plot_temperature_contours(mesh, field, steps=[99])
    with pytest.raises(ValueError, match="unique"):
        plot_temperature_contours(mesh, field, steps=[0, 0])


def test_contours_reject_bad_levels_and_limits(result):
    mesh = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(3, 2))
    field = _bad_result(result.times, np.full((3, 3, 2), 350.0))
    with pytest.raises(ValueError, match="levels"):
        plot_temperature_contours(mesh, field, steps=[0], levels=1)
    with pytest.raises(ValueError, match="vmin must be less than vmax"):
        plot_temperature_contours(mesh, field, steps=[0], vmin=400.0, vmax=300.0)


def test_slices_reject_bad_step_and_2d_mesh(result):
    mesh2d = CartesianMesh(bounds=((0.0, 1.0), (0.0, 1.0)), cells=(3, 2))
    field = _bad_result(result.times, np.full((3, 3, 2, 2), 350.0))
    with pytest.raises(TypeError, match="step must be an integer"):
        plot_temperature_slices(
            CartesianMesh(bounds=((0.0, 1.0),) * 3, cells=(3, 2, 2)),
            field,
            step="last",
        )
    with pytest.raises(ValueError, match="3D"):
        plot_temperature_slices(mesh2d, field, step=0)
