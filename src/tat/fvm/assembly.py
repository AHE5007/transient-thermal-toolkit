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

class _AssemblyPattern:
    """Cached CSR sparsity pattern and slot maps for one control volume.

    The sparsity structure of every conduction assembly is fixed by the
    mesh alone (internal faces, periodic seams, boundary-adjacent
    diagonals), so it is built once per ``ControlVolume`` - the same
    caching idea as ``cell_ids`` - and only the data values change
    between calls.  The ``*_slots`` arrays map each COO entry, in the
    order the legacy assemblers emitted it (face-ravel order, grouped
    ``(p, p), (n, n), (p, n), (n, p)`` per axis), to its position in
    the CSR data vector.  Assembly then accumulates values directly
    into CSR storage - no per-call concatenation, COO-to-CSR sort, or
    sparse addition - while iterating contributions in the same order
    as before, so floating-point sums are unchanged.
    """

    __slots__ = (
        "shape",
        "nnz",
        "indices",
        "indptr",
        "internal_slots",
        "periodic_slots",
        "diagonal_cells",
        "diagonal_slots",
    )

    def __init__(self, shape, indices, indptr, internal_slots,
                 periodic_slots, diagonal_cells, diagonal_slots):
        self.shape = shape
        self.indices = indices
        self.indptr = indptr
        self.nnz = int(indices.size)
        self.internal_slots = internal_slots
        self.periodic_slots = periodic_slots
        # Cells carrying a standalone diagonal entry and their CSR
        # slots (aligned arrays); empty when the pattern has no
        # diagonal segment.
        self.diagonal_cells = diagonal_cells
        self.diagonal_slots = diagonal_slots

    def matrix(self, data):
        """Wrap fresh ``data`` in a CSR matrix sharing this pattern."""

        return csr_matrix(
            (data, self.indices.copy(), self.indptr.copy()), shape=self.shape
        )


def _build_assembly_pattern(cv, kind, internal_axes=(), periodic_axes=(),
                            diagonal=None):
    """Build the CSR pattern for one assembly configuration.

    ``kind`` is "internal", "periodic", or "full".  For "full", the
    pattern contains exactly the entries the legacy sparse-addition
    chain would have stored: internal face pairs for ``internal_axes``,
    periodic seam pairs for ``periodic_axes``, and - when ``diagonal``
    is "boundary" - one diagonal entry per boundary-adjacent cell, or
    when ``diagonal`` is "all" one diagonal entry per cell (the flux
    Jacobian appends a full diagonal).  It is produced by emitting
    those COO entries, converting once to CSR, and recording where
    each emitted entry landed.
    """

    cell_ids = cv.cell_ids
    n_cells = cell_ids.size

    rows_parts = []
    cols_parts = []
    segments = {}
    offset = 0

    def emit(name, rows, cols):
        nonlocal offset
        rows = np.asarray(rows).ravel()
        cols = np.asarray(cols).ravel()
        segments[name] = (offset, offset + rows.size)
        offset += rows.size
        rows_parts.append(rows)
        cols_parts.append(cols)

    if kind in ("internal", "full"):
        for axis in internal_axes:
            p, n, _face = cv.internal_face_slices(axis)
            p_ids = cell_ids[p].ravel()
            n_ids = cell_ids[n].ravel()
            emit(f"internal:{axis}:pp", p_ids, p_ids)
            emit(f"internal:{axis}:nn", n_ids, n_ids)
            emit(f"internal:{axis}:pn", p_ids, n_ids)
            emit(f"internal:{axis}:np", n_ids, p_ids)

    if kind in ("periodic", "full"):
        for axis in periodic_axes:
            last, first, _lower, _upper = cv.periodic_face_slices(axis)
            last_ids = cell_ids[last].ravel()
            first_ids = cell_ids[first].ravel()
            emit(f"periodic:{axis}:ll", last_ids, last_ids)
            emit(f"periodic:{axis}:ff", first_ids, first_ids)
            emit(f"periodic:{axis}:lf", last_ids, first_ids)
            emit(f"periodic:{axis}:fl", first_ids, last_ids)

    diagonal_cells = np.empty(0, dtype=int)
    if kind == "full" and diagonal == "all":
        diagonal_cells = np.arange(n_cells)
        emit("diagonal", diagonal_cells, diagonal_cells)
    elif kind == "full" and diagonal == "boundary":
        touched = []
        for axis in range(cv.ndim):
            for side in ("lower", "upper"):
                cell, _face = cv.boundary_face_slices(axis, side)
                touched.append(cell_ids[cell].ravel())
        diagonal_cells = np.unique(np.concatenate(touched)) if touched \
            else np.empty(0, dtype=int)
        emit("diagonal", diagonal_cells, diagonal_cells)

    if rows_parts:
        rows = np.concatenate(rows_parts)
        cols = np.concatenate(cols_parts)
        pattern_coo = coo_matrix(
            (np.ones(rows.size), (rows, cols)), shape=(n_cells, n_cells)
        )
    else:
        rows = cols = np.empty(0, dtype=int)
        pattern_coo = coo_matrix((n_cells, n_cells), dtype=float)

    csr = pattern_coo.tocsr()

    # CSR keys (row * N + col) are sorted because CSR indices are
    # sorted within each row, so one searchsorted maps every emitted
    # COO entry to its CSR slot.
    row_index = np.repeat(
        np.arange(n_cells, dtype=np.int64), np.diff(csr.indptr)
    )
    sorted_keys = row_index * n_cells + csr.indices.astype(np.int64)
    coo_keys = rows.astype(np.int64) * n_cells + cols.astype(np.int64)
    all_slots = np.searchsorted(sorted_keys, coo_keys)

    def segment_slots(name):
        start, stop = segments[name]
        return all_slots[start:stop]

    internal_slots = {}
    if kind in ("internal", "full"):
        for axis in internal_axes:
            internal_slots[axis] = (
                segment_slots(f"internal:{axis}:pp"),
                segment_slots(f"internal:{axis}:nn"),
                segment_slots(f"internal:{axis}:pn"),
                segment_slots(f"internal:{axis}:np"),
            )

    periodic_slots = {}
    if kind in ("periodic", "full"):
        for axis in periodic_axes:
            periodic_slots[axis] = (
                    segment_slots(f"periodic:{axis}:ll"),
                    segment_slots(f"periodic:{axis}:ff"),
                    segment_slots(f"periodic:{axis}:lf"),
                    segment_slots(f"periodic:{axis}:fl"),
                )

    diagonal_slots = (
        segment_slots("diagonal") if kind == "full" and diagonal else None
    )

    return _AssemblyPattern(
        shape=(n_cells, n_cells),
        indices=csr.indices,
        indptr=csr.indptr,
        internal_slots=internal_slots,
        periodic_slots=periodic_slots,
        diagonal_cells=diagonal_cells,
        diagonal_slots=diagonal_slots,
    )


def _get_assembly_pattern(cv, kind, internal_axes=(), periodic_axes=(),
                          diagonal=None):
    """Return the cached pattern for this configuration, building it once."""

    key = (kind, tuple(internal_axes), tuple(periodic_axes), diagonal)

    cache = getattr(cv, "_assembly_patterns", None)
    if cache is None:
        try:
            cache = {}
            cv._assembly_patterns = cache
        except (AttributeError, TypeError):
            return _build_assembly_pattern(
                cv, kind, internal_axes, periodic_axes, diagonal
            )

    pattern = cache.get(key)
    if pattern is None:
        pattern = _build_assembly_pattern(
            cv, kind, internal_axes, periodic_axes, diagonal
        )
        cache[key] = pattern
    return pattern


def _accumulate_internal(cv, pattern, data, internal_conductances):
    """Validate internal conductances and add them into ``data``."""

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

        g = conductances.ravel()
        pp, nn, pn, np_ = pattern.internal_slots[axis]
        data[pp] += g
        data[nn] += g
        data[pn] -= g
        data[np_] -= g


def _accumulate_periodic(cv, pattern, data, periodic_conductances):
    """Validate periodic conductances and add them into ``data``."""

    for axis, conductances in periodic_conductances.items():
        last, first, lower, upper = cv.periodic_face_slices(axis)

        expected_shape = cv.face_areas[axis][lower].shape

        g = _face_group(
            conductances, expected_shape, f"Periodic conductances for axis {axis}"
        )

        if not np.all(np.isfinite(g)) or np.any(g < 0.0):
            raise ValueError("Periodic conductances must be finite and non-negative.")

        g = g.ravel()
        ll, ff, lf, fl = pattern.periodic_slots[axis]
        data[ll] += g
        data[ff] += g
        data[lf] -= g
        data[fl] -= g


def _temperature_boundary_terms(cv, boundary_conductances, boundary_temperatures):
    """Validate temperature boundaries; return ``(terms, rhs)``.

    Each term is ``(key, ids, g, tb)`` with the face-group values
    ravelled in face order; ``rhs`` accumulates ``g * tb`` per cell.
    """

    cell_ids = cv.cell_ids
    rhs = np.zeros(cell_ids.size, dtype=float)
    terms = []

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

        terms.append((key, ids, g, tb))
        np.add.at(rhs, ids, g * tb)

    return terms, rhs


def assemble_internal_conduction(cv, internal_conductances):
    """Assemble internal conductive-face contributions into a CSR matrix."""

    pattern = _get_assembly_pattern(
        cv, "internal", internal_axes=tuple(internal_conductances)
    )
    data = np.zeros(pattern.nnz, dtype=float)
    _accumulate_internal(cv, pattern, data, internal_conductances)
    return pattern.matrix(data)


def assemble_temperature_boundaries(cv, boundary_conductances, boundary_temperatures):
    """Assemble prescribed-temperature boundary contributions."""

    terms, rhs = _temperature_boundary_terms(
        cv, boundary_conductances, boundary_temperatures
    )

    n_cells = cv.cell_ids.size
    diagonal = np.zeros(n_cells, dtype=float)
    for _key, ids, g, _tb in terms:
        np.add.at(diagonal, ids, g)

    # Only boundary-adjacent cells carry a stored diagonal entry, as
    # after the legacy COO-to-CSR conversion.
    touched = np.unique(np.concatenate([ids for _k, ids, _g, _t in terms])) \
        if terms else np.empty(0, dtype=int)
    indptr = np.searchsorted(touched, np.arange(n_cells + 1))
    matrix = csr_matrix(
        (diagonal[touched], touched, indptr), shape=(n_cells, n_cells)
    )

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

    pattern = _get_assembly_pattern(
        cv, "periodic", periodic_axes=tuple(periodic_conductances)
    )
    data = np.zeros(pattern.nnz, dtype=float)
    _accumulate_periodic(cv, pattern, data, periodic_conductances)
    return pattern.matrix(data)


def _accumulate_conduction(
    cv,
    pattern,
    data,
    internal_conductances=None,
    boundary_conductances=None,
    boundary_temperatures=None,
    inward_heat_fluxes=None,
    periodic_conductances=None,
    volumetric_heat_generation=None,
):
    """Add every conduction contribution into ``data``; return the RHS.

    Contributions are validated and accumulated in the legacy order
    (internal, boundary, heat flux, periodic, generation) so both
    floating-point sums and error precedence are unchanged.
    """

    n_cells = int(np.prod(cv.shape))
    rhs = np.zeros(n_cells, dtype=float)

    if internal_conductances is not None:
        _accumulate_internal(cv, pattern, data, internal_conductances)

    if (boundary_conductances is None) != (boundary_temperatures is None):
        raise ValueError(
            "Boundary conductances and temperatures must be provided together."
        )

    if boundary_conductances is not None:
        terms, boundary_rhs = _temperature_boundary_terms(
            cv, boundary_conductances, boundary_temperatures
        )
        rhs += boundary_rhs
        if terms:
            # Sum the boundary diagonal separately, then add it,
            # mirroring the legacy sparse-addition order bit for bit.
            boundary_diagonal = np.zeros(n_cells, dtype=float)
            for _key, ids, g, _tb in terms:
                np.add.at(boundary_diagonal, ids, g)
            data[pattern.diagonal_slots] += boundary_diagonal[
                pattern.diagonal_cells
            ]

    if inward_heat_fluxes is not None:
        rhs += assemble_heat_flux_boundaries(cv, inward_heat_fluxes)

    if periodic_conductances is not None:
        _accumulate_periodic(cv, pattern, data, periodic_conductances)

    if volumetric_heat_generation is not None:
        rhs += assemble_heat_generation(cv, volumetric_heat_generation)

    return rhs


def _conduction_pattern(cv, internal_conductances, periodic_conductances,
                        diagonal):
    """Cached full pattern for the supplied contribution groups."""

    return _get_assembly_pattern(
        cv,
        "full",
        internal_axes=tuple(internal_conductances or ()),
        periodic_axes=tuple(periodic_conductances or ()),
        diagonal=diagonal,
    )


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

    if not internal_conductances and not boundary_conductances \
            and not periodic_conductances:
        # No matrix contributions: the legacy empty-system path, which
        # only needs cv.shape (and cell_volumes for heat generation),
        # so duck-typed control volumes keep working.
        if (boundary_conductances is None) != (boundary_temperatures is None):
            raise ValueError(
                "Boundary conductances and temperatures must be provided together."
            )
        n_cells = int(np.prod(cv.shape))
        rhs = np.zeros(n_cells, dtype=float)
        if inward_heat_fluxes is not None:
            rhs += assemble_heat_flux_boundaries(cv, inward_heat_fluxes)
        if volumetric_heat_generation is not None:
            rhs += assemble_heat_generation(cv, volumetric_heat_generation)
        return csr_matrix((n_cells, n_cells), dtype=float), rhs

    pattern = _conduction_pattern(
        cv,
        internal_conductances,
        periodic_conductances,
        diagonal="boundary" if boundary_conductances else None,
    )
    data = np.zeros(pattern.nnz, dtype=float)
    rhs = _accumulate_conduction(
        cv,
        pattern,
        data,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
    )

    return pattern.matrix(data), rhs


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

    if not internal_conductances and not boundary_conductances \
            and not periodic_conductances:
        # Storage-only system: the legacy path, which only needs
        # cv.shape and cv.cell_volumes from the control volume.  The
        # conduction terms below are all empty, so theta-scaling and
        # the theta < 1 operator term contribute nothing.
        source = np.zeros(int(np.prod(cv.shape)), dtype=float)
        if inward_heat_fluxes is not None:
            source += assemble_heat_flux_boundaries(cv, inward_heat_fluxes)
        if volumetric_heat_generation is not None:
            source += assemble_heat_generation(cv, volumetric_heat_generation)

        storage = cell_transient_coefficient(cv, density, specific_heat, dt)
        rhs = storage.ravel() * old_temperature.ravel() + source
        return diags(storage.ravel(), format="csr").tocsr(), rhs

    # Assemble the conduction operator straight into a pattern whose
    # diagonal covers every cell, so the storage term folds into the
    # same data vector instead of a separate diags() + sparse addition
    # (identical per-entry arithmetic: theta * K, then + storage).
    pattern = _conduction_pattern(
        cv,
        internal_conductances,
        periodic_conductances,
        diagonal="all",
    )
    data = np.zeros(pattern.nnz, dtype=float)
    source = _accumulate_conduction(
        cv,
        pattern,
        data,
        internal_conductances=internal_conductances,
        boundary_conductances=boundary_conductances,
        boundary_temperatures=boundary_temperatures,
        inward_heat_fluxes=inward_heat_fluxes,
        periodic_conductances=periodic_conductances,
        volumetric_heat_generation=volumetric_heat_generation,
    )

    storage = cell_transient_coefficient(cv, density, specific_heat, dt)

    rhs = storage.ravel() * old_temperature.ravel()

    if theta < 1.0:
        # The conduction operator is weighted between the old and new
        # temperature; the source is constant over the step and carries
        # a total weight of one.
        conduction = pattern.matrix(data)
        rhs = rhs - (1.0 - theta) * (conduction @ old_temperature.ravel())
        data = theta * data

    data[pattern.diagonal_slots] += storage.ravel()

    rhs = rhs + source

    return pattern.matrix(data), rhs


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
