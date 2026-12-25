import numpy as np

from tat.mesh.structured import AxisymmetricMesh, CylindricalMesh, SphericalMesh


def _validate_cell_field(values, shape, name, positive=False):
    """Validate a scalar or cell-centered numerical field."""

    values = np.asarray(values, dtype=float)

    if values.ndim == 0:
        if not np.isfinite(values):
            raise ValueError(f"{name} must be finite.")

        if positive and values <= 0.0:
            raise ValueError(f"{name} must be positive.")

        return values

    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    if positive and np.any(values <= 0.0):
        raise ValueError(f"{name} must be positive.")

    return values


def _validate_face_field(values, shape, name):
    """Validate a scalar or internal-face-shaped non-negative field."""
    values = np.asarray(values, dtype=float)

    if values.ndim == 0:
        if not np.isfinite(values):
            raise ValueError(f"{name} must be finite.")
        if values < 0.0:
            raise ValueError(f"{name} must be non-negative.")
        return values

    if values.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    if np.any(values < 0.0):
        raise ValueError(f"{name} must be non-negative.")

    return values


def internal_face_conductance(cv, conductivity, axis, *, contact_resistance=None):
    """Calculate conductive conductance at internal faces.

    Conductivity may be a positive scalar or a cell-centered array.
    ``contact_resistance`` is an optional area-specific thermal contact
    resistance [m^2 K/W] on every internal face of this axis: a scalar
    applies to all faces, an array has the shape of the internal faces.

    Radial conduction uses coordinate-integrated resistance for
    cylindrical, axisymmetric and spherical meshes. Other directions use the
    two-point resistance with the exact face-to-centre distances on each side
    (equal halves only on a uniformly spaced mesh).
    """

    p, n, face = cv.internal_face_slices(axis)

    k = _validate_cell_field(
        conductivity,
        cv.shape,
        "Conductivity",
        positive=True,
    )

    k_p = k if k.ndim == 0 else k[p]
    k_n = k if k.ndim == 0 else k[n]

    area = cv.face_areas[axis][face]

    # Exact coordinate-integrated resistance in the radial direction.
    if axis == 0 and isinstance(
        cv.mesh, (CylindricalMesh, SphericalMesh, AxisymmetricMesh)
    ):
        r_faces = cv.face_coordinates[0][1:-1]
        r_centers = cv.mesh.cell_centers[0]

        r_p = r_centers[:-1]
        r_n = r_centers[1:]

        radial_shape = (-1,) + (1,) * (cv.ndim - 1)
        r_faces = r_faces.reshape(radial_shape)
        r_p = r_p.reshape(radial_shape)
        r_n = r_n.reshape(radial_shape)

        if isinstance(cv.mesh, SphericalMesh):
            # A_f = r_f**2 * delta_solid_angle
            resistance_p = r_faces**2 * (1.0 / r_p - 1.0 / r_faces) / (k_p * area)
            resistance_n = r_faces**2 * (1.0 / r_faces - 1.0 / r_n) / (k_n * area)

        else:
            # A_f = r_f * delta_theta * delta_z (the axisymmetric mesh is
            # per radian, delta_theta = 1).
            resistance_p = r_faces * np.log(r_faces / r_p) / (k_p * area)
            resistance_n = r_faces * np.log(r_n / r_faces) / (k_n * area)

        resistance = resistance_p + resistance_n

    else:
        # Two-point resistance with the exact face-to-centre distances on
        # each side; the two halves are equal only on a uniformly spaced
        # mesh.  The stored face distance carries any geometric stretch
        # factor (arc lengths in curved directions), so the coordinate
        # fractions are applied to it.
        distance = cv.face_distances[axis][face]
        face_coordinates = cv.face_coordinates[axis]
        cell_centers = cv.mesh.cell_centers[axis]
        broadcast_shape = [1] * cv.ndim
        broadcast_shape[axis] = -1

        xi_f = face_coordinates[1:-1].reshape(broadcast_shape)
        xi_p = cell_centers[:-1].reshape(broadcast_shape)
        xi_n = cell_centers[1:].reshape(broadcast_shape)

        span = xi_n - xi_p
        d_pf = distance * (xi_f - xi_p) / span
        d_fn = distance * (xi_n - xi_f) / span

        resistance = d_pf / (k_p * area) + d_fn / (k_n * area)

    if contact_resistance is not None:
        contact = _validate_face_field(
            contact_resistance, area.shape, "contact_resistance"
        )
        resistance = resistance + contact / area

    return 1.0 / resistance


def internal_face_heat_rate(cv, temperature, conductivity, axis):
    """Calculate heat transfer from lower-index to higher-index cells.

    Positive heat rate means heat flows from P to N.
    """

    temperature = _validate_cell_field(
        temperature,
        cv.shape,
        "Temperature",
    )

    if temperature.ndim == 0:
        raise ValueError("Temperature must be a cell-centered array.")

    p, n, _ = cv.internal_face_slices(axis)

    conductance = internal_face_conductance(
        cv,
        conductivity,
        axis,
    )

    return conductance * (temperature[p] - temperature[n])


def _validate_boundary_field(values, shape, name):
    values = np.asarray(values, dtype=float)

    if values.ndim == 0:
        if not np.isfinite(values):
            raise ValueError(f"{name} must be finite.")
        return values

    if values.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    return values


def boundary_face_conductance(cv, conductivity, axis, side):
    """Return conductance between a boundary face and its adjacent cell."""
    cell, face = cv.boundary_face_slices(axis, side)

    k = _validate_cell_field(conductivity, cv.shape, "Conductivity", positive=True)
    k_p = k if k.ndim == 0 else k[cell]

    area = cv.face_areas[axis][face]
    distance = cv.face_distances[axis][face]

    # Coordinate-integrated resistance for radial boundaries.
    if axis == 0 and isinstance(
        cv.mesh, (CylindricalMesh, SphericalMesh, AxisymmetricMesh)
    ):
        r_faces = cv.face_coordinates[0]
        r_face = r_faces[0] if side == "lower" else r_faces[-1]

        r_centers = cv.mesh.cell_centers[0]
        r_center = r_centers[0] if side == "lower" else r_centers[-1]

        conductance = np.zeros_like(area, dtype=float)

        if r_face == 0.0:
            return conductance

        if isinstance(cv.mesh, SphericalMesh):
            resistance_numerator = r_face**2 * abs(1.0 / r_center - 1.0 / r_face)
        else:
            # Cylindrical and axisymmetric (per radian) share the
            # logarithmic radial resistance.
            resistance_numerator = r_face * abs(np.log(r_face / r_center))

        np.divide(
            k_p * area,
            resistance_numerator,
            out=conductance,
            where=area > 0.0,
        )
        return conductance

    resistance = np.zeros_like(area, dtype=float)
    np.divide(
        distance,
        k_p * area,
        out=resistance,
        where=area > 0.0,
    )

    conductance = np.zeros_like(area, dtype=float)
    np.divide(
        1.0,
        resistance,
        out=conductance,
        where=resistance > 0.0,
    )
    return conductance


def boundary_face_heat_rate(
    cv, temperature, boundary_temperature, conductivity, axis, side
):
    """Return positive-inward heat rate for a prescribed boundary temperature."""
    temperature = _validate_cell_field(temperature, cv.shape, "Temperature")
    if temperature.ndim == 0:
        raise ValueError("Temperature must be a cell-centered array.")

    cell, face = cv.boundary_face_slices(axis, side)
    area = cv.face_areas[axis][face]

    boundary_temperature = _validate_boundary_field(
        boundary_temperature, area.shape, "Boundary temperature"
    )

    conductance = boundary_face_conductance(cv, conductivity, axis, side)

    return conductance * (boundary_temperature - temperature[cell])


def boundary_heat_flux_rate(cv, inward_heat_flux, axis, side):
    """Return heat rate for a prescribed inward boundary heat flux."""
    _, face = cv.boundary_face_slices(axis, side)
    area = cv.face_areas[axis][face]

    inward_heat_flux = _validate_boundary_field(
        inward_heat_flux, area.shape, "Inward heat flux"
    )

    return inward_heat_flux * area


def periodic_face_conductance(cv, conductivity, axis):
    """Return conductance across the periodic connection of an axis."""
    last_cell, first_cell, lower_face, upper_face = cv.periodic_face_slices(axis)

    k = _validate_cell_field(conductivity, cv.shape, "Conductivity", positive=True)
    k_last = k if k.ndim == 0 else k[last_cell]
    k_first = k if k.ndim == 0 else k[first_cell]

    area_lower = cv.face_areas[axis][lower_face]
    area_upper = cv.face_areas[axis][upper_face]

    distance_lower = cv.face_distances[axis][lower_face]
    distance_upper = cv.face_distances[axis][upper_face]

    resistance = np.zeros_like(area_lower, dtype=float)

    np.divide(
        distance_upper,
        k_last * area_upper,
        out=resistance,
        where=area_upper > 0.0,
    )

    lower_resistance = np.zeros_like(area_lower, dtype=float)
    np.divide(
        distance_lower,
        k_first * area_lower,
        out=lower_resistance,
        where=area_lower > 0.0,
    )

    resistance += lower_resistance

    conductance = np.zeros_like(area_lower, dtype=float)
    np.divide(
        1.0,
        resistance,
        out=conductance,
        where=(area_lower > 0.0) & (area_upper > 0.0) & (resistance > 0.0),
    )

    return conductance


def _ratio_or_zero(numerator, denominator):
    """Elementwise ``numerator / denominator``, zero where denominator is 0."""
    shape = np.broadcast_shapes(np.shape(numerator), np.shape(denominator))
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(shape, dtype=float),
        where=np.asarray(denominator, dtype=float) > 0.0,
    )


def internal_face_resistance_coefficients(cv, axis):
    """Geometry coefficients of an internal face's two resistance halves.

    Returns ``(a_p, a_n)``, shaped like the internal faces of ``axis``, such
    that the face resistance is ``a_p / k_p + a_n / k_n`` (plus any contact
    resistance), following the same radial/non-radial split as
    :func:`internal_face_conductance`.  The coefficients depend only on the
    mesh, which is what differentiating the conductance with respect to the
    adjacent cell temperatures requires.
    """
    p, n, face = cv.internal_face_slices(axis)
    area = cv.face_areas[axis][face]

    if axis == 0 and isinstance(
        cv.mesh, (CylindricalMesh, SphericalMesh, AxisymmetricMesh)
    ):
        r_faces = cv.face_coordinates[0][1:-1]
        r_centers = cv.mesh.cell_centers[0]
        r_p = r_centers[:-1]
        r_n = r_centers[1:]

        radial_shape = (-1,) + (1,) * (cv.ndim - 1)
        r_faces = r_faces.reshape(radial_shape)
        r_p = r_p.reshape(radial_shape)
        r_n = r_n.reshape(radial_shape)

        if isinstance(cv.mesh, SphericalMesh):
            numerator_p = r_faces**2 * (1.0 / r_p - 1.0 / r_faces)
            numerator_n = r_faces**2 * (1.0 / r_faces - 1.0 / r_n)
        else:
            numerator_p = r_faces * np.log(r_faces / r_p)
            numerator_n = r_faces * np.log(r_n / r_faces)

        return (
            _ratio_or_zero(numerator_p, area),
            _ratio_or_zero(numerator_n, area),
        )

    distance = cv.face_distances[axis][face]
    face_coordinates = cv.face_coordinates[axis]
    cell_centers = cv.mesh.cell_centers[axis]
    broadcast_shape = [1] * cv.ndim
    broadcast_shape[axis] = -1

    xi_f = face_coordinates[1:-1].reshape(broadcast_shape)
    xi_p = cell_centers[:-1].reshape(broadcast_shape)
    xi_n = cell_centers[1:].reshape(broadcast_shape)

    span = xi_n - xi_p
    d_pf = distance * (xi_f - xi_p) / span
    d_fn = distance * (xi_n - xi_f) / span

    return _ratio_or_zero(d_pf, area), _ratio_or_zero(d_fn, area)


def boundary_face_resistance_coefficient(cv, axis, side):
    """Geometry coefficient of a boundary face's resistance half.

    Returns ``a_b`` such that the resistance between the boundary face and
    its adjacent cell is ``a_b / k_cell``, following the same
    radial/non-radial split as :func:`boundary_face_conductance`; zero where
    the face carries no area or sits on the axis of a solid body.
    """
    cell, face = cv.boundary_face_slices(axis, side)
    area = cv.face_areas[axis][face]

    if axis == 0 and isinstance(
        cv.mesh, (CylindricalMesh, SphericalMesh, AxisymmetricMesh)
    ):
        r_faces = cv.face_coordinates[0]
        r_face = r_faces[0] if side == "lower" else r_faces[-1]
        r_centers = cv.mesh.cell_centers[0]
        r_center = r_centers[0] if side == "lower" else r_centers[-1]

        if r_face == 0.0:
            return np.zeros_like(area, dtype=float)

        if isinstance(cv.mesh, SphericalMesh):
            numerator = r_face**2 * abs(1.0 / r_center - 1.0 / r_face)
        else:
            numerator = r_face * abs(np.log(r_face / r_center))

        return _ratio_or_zero(numerator, area)

    distance = cv.face_distances[axis][face]
    return _ratio_or_zero(distance, area)


def periodic_face_resistance_coefficients(cv, axis):
    """Geometry coefficients of a periodic seam's two resistance halves.

    Returns ``(a_last, a_first)`` such that the seam resistance is
    ``a_last / k_last + a_first / k_first``, following
    :func:`periodic_face_conductance`.
    """
    last_cell, first_cell, lower_face, upper_face = cv.periodic_face_slices(axis)

    area_lower = cv.face_areas[axis][lower_face]
    area_upper = cv.face_areas[axis][upper_face]
    distance_lower = cv.face_distances[axis][lower_face]
    distance_upper = cv.face_distances[axis][upper_face]

    return (
        _ratio_or_zero(distance_upper, area_upper),
        _ratio_or_zero(distance_lower, area_lower),
    )


def periodic_face_heat_rate(cv, temperature, conductivity, axis):
    """Return heat rate positive from the last cell to the first cell."""
    temperature = _validate_cell_field(temperature, cv.shape, "Temperature")
    if temperature.ndim == 0:
        raise ValueError("Temperature must be a cell-centered array.")

    last_cell, first_cell, _, _ = cv.periodic_face_slices(axis)

    conductance = periodic_face_conductance(cv, conductivity, axis)

    return conductance * (temperature[last_cell] - temperature[first_cell])


def _as_face_group(values, expected_shape, name):
    """Broadcast ``values`` to a face-group shape, or reject a bad shape.

    A 0-d value means the same value on every face of the group and is
    broadcast to ``expected_shape``; any other shape must match exactly, so a
    value can never be attached to the wrong face of a group.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 0 and np.isfinite(values):
        values = np.broadcast_to(values, expected_shape)
    if values.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")
    return values


def cell_heat_balance(
    cv,
    internal_heat_rates=None,
    boundary_heat_rates=None,
    periodic_heat_rates=None,
):
    """Accumulate face heat rates into a conservative cell heat balance.

    Parameters
    ----------
    cv : ControlVolume
    internal_heat_rates : dict, optional
        Maps axis to internal face heat-rate arrays.
    boundary_heat_rates : dict, optional
        Maps (axis, side) to boundary heat-rate arrays.
    periodic_heat_rates : dict, optional
        Maps periodic axis to heat-rate arrays. Positive rate
        represents heat transfer from the last cell to the first.

    Returns
    -------
    numpy.ndarray
        Net heat input to each cell.
    """
    balance = np.zeros(cv.shape, dtype=float)

    if internal_heat_rates is not None:
        for axis, rates in internal_heat_rates.items():
            p, n, face = cv.internal_face_slices(axis)
            expected_shape = cv.face_areas[axis][face].shape
            rates = _as_face_group(rates, expected_shape, f"Internal heat rates for axis {axis}")
            if not np.all(np.isfinite(rates)):
                raise ValueError("Internal heat rates must be finite.")

            balance[p] -= rates
            balance[n] += rates

    if boundary_heat_rates is not None:
        for (axis, side), rates in boundary_heat_rates.items():
            cell, face = cv.boundary_face_slices(axis, side)
            expected_shape = cv.face_areas[axis][face].shape
            rates = _as_face_group(
                rates, expected_shape, f"Boundary heat rates for axis {axis}, side {side}"
            )
            if not np.all(np.isfinite(rates)):
                raise ValueError("Boundary heat rates must be finite.")

            balance[cell] += rates

    if periodic_heat_rates is not None:
        for axis, rates in periodic_heat_rates.items():
            last, first, lower, upper = cv.periodic_face_slices(axis)

            expected_shape = cv.face_areas[axis][lower].shape
            rates = _as_face_group(
                rates, expected_shape, f"Periodic heat rates for axis {axis}"
            )
            if not np.all(np.isfinite(rates)):
                raise ValueError("Periodic heat rates must be finite.")

            balance[last] -= rates
            balance[first] += rates

    return balance
