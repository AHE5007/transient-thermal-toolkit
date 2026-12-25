from numbers import Real

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags


def _face_group(values, expected_shape, description):
    """Return ``values`` laid out as a face group.

    A boundary face group has the shape of the mesh with ``1`` on its own
    axis (the layout of ``face_areas``, of the ``ControlVolume`` slices and
    of :mod:`tat.fvm.face_flux`); an internal face group has ``cells - 1``
    on its axis.  A 0-d value means "the same value on every face of the
    group" and is broadcast to that shape.  Any other shape is rejected, so
    a value can never be attached to the wrong face.
    """
    values = np.asarray(values, dtype=float)

    if values.ndim == 0 and np.isfinite(values):
        values = np.broadcast_to(values, expected_shape)

    if values.shape != expected_shape:
        raise ValueError(f"{description} must have shape {expected_shape}.")

    return values


def assemble_internal_conduction(cv, internal_conductances):
    """Assemble internal conductive-face contributions into a CSR matrix."""
    cell_ids = cv.cell_ids

    rows = []
    cols = []
    data = []

    for axis, conductances in internal_conductances.items():
        p, n, face = cv.internal_face_slices(axis)

        conductances = np.asarray(conductances, dtype=float)
        expected_shape = cv.face_areas[axis][face].shape

        if conductances.shape != expected_shape:
            raise ValueError(
                f"Conductances for axis {axis} must have shape {expected_shape}."
            )

        if not np.all(np.isfinite(conductances)):
            raise ValueError("Conductances must be finite.")

        if np.any(conductances < 0.0):
            raise ValueError("Conductances must be non-negative.")

        p_ids = cell_ids[p].ravel()
        n_ids = cell_ids[n].ravel()
        g = conductances.ravel()

        rows.extend((p_ids, n_ids, p_ids, n_ids))
        cols.extend((p_ids, n_ids, n_ids, p_ids))
        data.extend((g, g, -g, -g))

    if data:
        matrix = coo_matrix(
            (
                np.concatenate(data),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(cell_ids.size, cell_ids.size),
        )
    else:
        matrix = coo_matrix(
            (cell_ids.size, cell_ids.size),
            dtype=float,
        )

    return matrix.tocsr()


def assemble_temperature_boundaries(cv, boundary_conductances, boundary_temperatures):
    """Assemble prescribed-temperature boundary contributions."""
    cell_ids = cv.cell_ids

    rows = []
    cols = []
    data = []
    rhs = np.zeros(cell_ids.size, dtype=float)

    if set(boundary_conductances) != set(boundary_temperatures):
        raise ValueError("Conductance and temperature boundary keys must match.")

    for key, conductances in boundary_conductances.items():
        axis, side = key
        cell, face = cv.boundary_face_slices(axis, side)

        expected_shape = cv.face_areas[axis][face].shape

        try:
            g = _face_group(
                conductances, expected_shape, f"Boundary conductances for {key}"
            )
            tb = _face_group(
                boundary_temperatures[key],
                expected_shape,
                f"Boundary temperatures for {key}",
            )
        except ValueError:
            raise ValueError(
                f"Boundary fields for {key} must have shape {expected_shape}."
            ) from None

        if not np.all(np.isfinite(g)) or np.any(g < 0.0):
            raise ValueError("Boundary conductances must be finite and non-negative.")

        if not np.all(np.isfinite(tb)):
            raise ValueError("Boundary temperatures must be finite.")

        ids = cell_ids[cell].ravel()
        g = g.ravel()
        tb = tb.ravel()

        rows.append(ids)
        cols.append(ids)
        data.append(g)

        np.add.at(rhs, ids, g * tb)

    if data:
        matrix = coo_matrix(
            (
                np.concatenate(data),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(cell_ids.size, cell_ids.size),
        ).tocsr()
    else:
        matrix = coo_matrix(
            (cell_ids.size, cell_ids.size),
            dtype=float,
        ).tocsr()

    return matrix, rhs


def assemble_heat_flux_boundaries(cv, inward_heat_fluxes):
    """Assemble prescribed inward boundary heat fluxes into the RHS."""
    rhs = np.zeros(np.prod(cv.shape), dtype=float)
    cell_ids = cv.cell_ids

    for (axis, side), flux in inward_heat_fluxes.items():
        cell, face = cv.boundary_face_slices(axis, side)

        area = cv.face_areas[axis][face]

        q = _face_group(
            flux, area.shape, f"Heat flux for axis {axis}, side {side}"
        )

        if not np.all(np.isfinite(q)):
            raise ValueError("Heat fluxes must be finite.")

        ids = cell_ids[cell].ravel()
        heat_rates = (q * area).ravel()

        np.add.at(rhs, ids, heat_rates)

    return rhs


def assemble_heat_generation(cv, volumetric_heat_generation):
    """Assemble volumetric heat generation into the RHS."""
    q = np.asarray(volumetric_heat_generation, dtype=float)

    if q.ndim == 0:
        if not np.isfinite(q):
            raise ValueError("Heat generation must be finite.")
    elif q.shape != cv.shape:
        raise ValueError(f"Heat generation must have shape {cv.shape}.")
    elif not np.all(np.isfinite(q)):
        raise ValueError("Heat generation must be finite.")

    return (q * cv.cell_volumes).ravel()


def assemble_periodic_conduction(cv, periodic_conductances):
    """Assemble periodic conductive connections into a CSR matrix."""

    cell_ids = cv.cell_ids

    rows = []
    cols = []
    data = []

    for axis, conductances in periodic_conductances.items():
        last, first, lower, upper = cv.periodic_face_slices(axis)

        expected_shape = cv.face_areas[axis][lower].shape

        g = _face_group(
            conductances, expected_shape, f"Periodic conductances for axis {axis}"
        )

        if not np.all(np.isfinite(g)) or np.any(g < 0.0):
            raise ValueError("Periodic conductances must be finite and non-negative.")

        last_ids = cell_ids[last].ravel()
        first_ids = cell_ids[first].ravel()
        g = g.ravel()

        rows.extend((last_ids, first_ids, last_ids, first_ids))
        cols.extend((last_ids, first_ids, first_ids, last_ids))
        data.extend((g, g, -g, -g))

    if data:
        matrix = coo_matrix(
            (
                np.concatenate(data),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(cell_ids.size, cell_ids.size),
        )
    else:
        matrix = coo_matrix(
            (cell_ids.size, cell_ids.size),
            dtype=float,
        )

    return matrix.tocsr()


def assemble_steady_conduction_system(
    cv,
    internal_conductances=None,
    boundary_conductances=None,
    boundary_temperatures=None,
    inward_heat_fluxes=None,
    periodic_conductances=None,
    volumetric_heat_generation=None,
):
    """Assemble the steady conduction system A*T = b."""
    n_cells = int(np.prod(cv.shape))

    matrix = csr_matrix((n_cells, n_cells), dtype=float)
    rhs = np.zeros(n_cells, dtype=float)

    if internal_conductances is not None:
        matrix += assemble_internal_conduction(cv, internal_conductances)

    if (boundary_conductances is None) != (boundary_temperatures is None):
        raise ValueError(
            "Boundary conductances and temperatures must be provided together."
        )

    if boundary_conductances is not None:
        boundary_matrix, boundary_rhs = assemble_temperature_boundaries(
            cv,
            boundary_conductances,
            boundary_temperatures,
        )
        matrix += boundary_matrix
        rhs += boundary_rhs

    if inward_heat_fluxes is not None:
        rhs += assemble_heat_flux_boundaries(cv, inward_heat_fluxes)

    if periodic_conductances is not None:
        matrix += assemble_periodic_conduction(cv, periodic_conductances)

    if volumetric_heat_generation is not None:
        rhs += assemble_heat_generation(cv, volumetric_heat_generation)

    return matrix.tocsr(), rhs


def assemble_transient_conduction_system(
    cv,
    density,
    specific_heat,
    dt,
    old_temperature,
    internal_conductances=None,
    boundary_conductances=None,
    boundary_temperatures=None,
    inward_heat_fluxes=None,
    periodic_conductances=None,
    volumetric_heat_generation=None,
    *,
    theta=1.0,
):
    """Assemble one theta-scheme transient conduction step.

    With K the steady conduction operator and q its right-hand side, the
    semi-discrete balance C dT/dt + K T = q is discretised as

        (C/dt + theta K) T_new = C/dt T_old - (1 - theta) (K T_old - q) + q

    theta = 1 is backward Euler and is the default, theta = 0.5 is
    Crank-Nicolson and theta = 0 is forward Euler.

    Returns
    -------
    matrix : csr_matrix
        Transient system matrix.
    rhs : ndarray
        Flattened transient right-hand side.
    """
    if isinstance(theta, bool) or not isinstance(theta, Real):
        raise TypeError("theta must be a real number.")
    if not np.isfinite(theta) or not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1].")

    old_temperature = np.asarray(old_temperature, dtype=float)

    if old_temperature.shape != cv.shape:
        raise ValueError(
            f"old_temperature must have shape {cv.shape}; "
            f"got {old_temperature.shape}."
        )

    if not np.all(np.isfinite(old_temperature)):
        raise ValueError("old_temperature must contain finite values.")

    conduction, source = assemble_steady_conduction_system(
        cv,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
    )

    storage = cell_transient_coefficient(cv, density, specific_heat, dt)

    matrix = (theta * conduction + diags(storage.ravel(), format="csr")).tocsr()

    rhs = storage.ravel() * old_temperature.ravel()

    if theta < 1.0:
        # The conduction operator is weighted between the old and new
        # temperature; the source is constant over the step and carries
        # a total weight of one.
        rhs = rhs - (1.0 - theta) * (conduction @ old_temperature.ravel())

    rhs = rhs + source

    return matrix, rhs


def cell_thermal_capacitance(cv, density, specific_heat):
    """
    Calculate cell-wise thermal capacitance.

    C_P = rho_P * cp_P * V_P

    Parameters
    ----------
    cv : ControlVolume
        Finite-volume control volume.
    density : float or ndarray
        Density [kg/m^3].
    specific_heat : float or ndarray
        Specific heat capacity [J/(kg K)].

    Returns
    -------
    ndarray
        Cell thermal capacitance [J/K], with shape cv.shape.
    """
    volumes = np.asarray(cv.cell_volumes, dtype=float)

    def expand_property(value, name):
        value = np.asarray(value, dtype=float)

        if value.ndim == 0:
            value = np.full(cv.shape, value.item())
        elif value.shape != cv.shape:
            raise ValueError(
                f"{name} must be a scalar or have shape {cv.shape}; "
                f"got {value.shape}."
            )

        if not np.all(np.isfinite(value)) or np.any(value <= 0.0):
            raise ValueError(f"{name} must contain finite positive values.")

        return value

    if volumes.shape != cv.shape:
        raise ValueError(
            f"cell_volumes must have shape {cv.shape}; got {volumes.shape}."
        )

    if not np.all(np.isfinite(volumes)) or np.any(volumes <= 0.0):
        raise ValueError("Cell volumes must be finite and positive.")

    rho = expand_property(density, "density")
    cp = expand_property(specific_heat, "specific_heat")

    return rho * cp * volumes

def cell_transient_coefficient(cv, density, specific_heat, dt):
    """
    Calculate the transient storage coefficient for each cell.

    a_P^0 = rho * cp * V / dt

    Parameters
    ----------
    cv : ControlVolume
        Finite-volume control volume.
    density : float or ndarray
        Density [kg/m^3].
    specific_heat : float or ndarray
        Specific heat capacity [J/(kg K)].
    dt : float
        Time step [s].

    Returns
    -------
    ndarray
        Transient coefficient [W/K], with shape cv.shape.
    """
    dt = float(dt)

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("Time step dt must be finite and positive.")

    return cell_thermal_capacitance(
        cv, density, specific_heat
    ) / dt

def cell_transient_source(cv, density, specific_heat, dt, old_temperature):
    """
    Calculate the transient storage source for each cell.

    b_P^0 = (rho * cp * V / dt) * T_old

    Returns
    -------
    ndarray
        Transient source [W], with shape cv.shape.
    """
    coefficient = cell_transient_coefficient(
        cv, density, specific_heat, dt
    )

    old_temperature = np.asarray(old_temperature, dtype=float)

    if old_temperature.shape != cv.shape:
        raise ValueError(
            f"old_temperature must have shape {cv.shape}; "
            f"got {old_temperature.shape}."
        )

    if not np.all(np.isfinite(old_temperature)):
        raise ValueError("old_temperature must contain finite values.")

    return coefficient * old_temperature


def steady_conduction_diagonal(
    cv,
    internal_conductances=None,
    boundary_conductances=None,
    boundary_temperatures=None,
    periodic_conductances=None,
):
    """Diagonal of the steady conduction operator, without assembling it.

    The diagonal entry of a cell is the sum of the conductances of every
    face attached to it (internal faces once per adjacent cell, Dirichlet
    and Robin boundary faces, periodic seam connections).  This is exactly
    ``assemble_steady_conduction_system(...)[0].diagonal()`` for the same
    inputs, including the same input validation, but it costs one pass over
    the conductance arrays instead of a full sparse assembly.

    Returns
    -------
    ndarray
        Flattened diagonal of the conduction operator, one entry per cell.
    """
    diagonal = np.zeros(int(np.prod(cv.shape)), dtype=float)
    cell_ids = cv.cell_ids

    if internal_conductances is not None:
        for axis, conductances in internal_conductances.items():
            p, n, face = cv.internal_face_slices(axis)

            g = np.asarray(conductances, dtype=float)
            expected_shape = cv.face_areas[axis][face].shape

            if g.shape != expected_shape:
                raise ValueError(
                    f"Conductances for axis {axis} must have shape {expected_shape}."
                )

            if not np.all(np.isfinite(g)):
                raise ValueError("Conductances must be finite.")

            if np.any(g < 0.0):
                raise ValueError("Conductances must be non-negative.")

            np.add.at(diagonal, cell_ids[p].ravel(), g.ravel())
            np.add.at(diagonal, cell_ids[n].ravel(), g.ravel())

    if (boundary_conductances is None) != (boundary_temperatures is None):
        raise ValueError(
            "Boundary conductances and temperatures must be provided together."
        )

    if boundary_conductances is not None:
        if set(boundary_conductances) != set(boundary_temperatures):
            raise ValueError("Conductance and temperature boundary keys must match.")

        for key, conductances in boundary_conductances.items():
            axis, side = key
            cell, face = cv.boundary_face_slices(axis, side)

            expected_shape = cv.face_areas[axis][face].shape

            try:
                g = _face_group(
                    conductances, expected_shape, f"Boundary conductances for {key}"
                )
                tb = _face_group(
                    boundary_temperatures[key],
                    expected_shape,
                    f"Boundary temperatures for {key}",
                )
            except ValueError:
                raise ValueError(
                    f"Boundary fields for {key} must have shape {expected_shape}."
                ) from None

            if not np.all(np.isfinite(g)) or np.any(g < 0.0):
                raise ValueError("Boundary conductances must be finite and non-negative.")

            if not np.all(np.isfinite(tb)):
                raise ValueError("Boundary temperatures must be finite.")

            np.add.at(diagonal, cell_ids[cell].ravel(), g.ravel())

    if periodic_conductances is not None:
        for axis, conductances in periodic_conductances.items():
            last, first, lower, upper = cv.periodic_face_slices(axis)

            expected_shape = cv.face_areas[axis][lower].shape

            g = _face_group(
                conductances, expected_shape, f"Periodic conductances for axis {axis}"
            )

            if not np.all(np.isfinite(g)) or np.any(g < 0.0):
                raise ValueError("Periodic conductances must be finite and non-negative.")

            np.add.at(diagonal, cell_ids[last].ravel(), g.ravel())
            np.add.at(diagonal, cell_ids[first].ravel(), g.ravel())

    return diagonal
