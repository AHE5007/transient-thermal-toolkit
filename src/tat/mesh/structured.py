from abc import ABC, abstractmethod
from numbers import Real

import numpy as np


class StructuredMesh(ABC):
    """Base interface for structured orthogonal meshes.

    Cell centers use coordinate midpoints in every geometry.
    Face areas and face distances describe geometry only;
    thermal conductances belong to the numerical layer.
    """

    @property
    @abstractmethod
    def ndim(self):
        pass

    @property
    @abstractmethod
    def shape(self):
        pass

    @property
    @abstractmethod
    def cell_centers(self):
        pass

    @property
    @abstractmethod
    def cell_volumes(self):
        pass

    @property
    @abstractmethod
    def face_areas(self):
        pass

    @property
    @abstractmethod
    def face_distances(self):
        pass

    @property
    @abstractmethod
    def face_coordinates(self):
        """Coordinate values of faces along each mesh axis."""
        pass

    @property
    def periodic_axes(self):
        """Periodicity of coordinate directions."""
        return (False,) * self.ndim

    @property
    def degenerate_faces(self):
        """Boolean masks identifying zero-area faces."""
        return tuple(area == 0.0 for area in self.face_areas)


def _validate_mesh_input(bounds, cells, ndim, cell_type_error=TypeError):
    """Validate common structured-mesh input."""

    try:
        bounds = tuple(tuple(pair) for pair in bounds)
        cells = tuple(cells)
    except TypeError as exc:
        raise ValueError("Bounds and cells must be iterable.") from exc

    if len(bounds) != ndim or len(cells) != ndim:
        raise ValueError(f"Mesh requires exactly {ndim} dimensions.")

    validated_bounds = []

    for pair in bounds:
        if len(pair) != 2:
            raise ValueError("Each coordinate bound must contain two values.")

        lower, upper = pair

        if (
            isinstance(lower, bool)
            or isinstance(upper, bool)
            or not isinstance(lower, Real)
            or not isinstance(upper, Real)
        ):
            raise TypeError("Coordinate bounds must be real numbers.")

        lower = float(lower)
        upper = float(upper)

        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("Coordinate bounds must be finite.")

        if upper <= lower:
            raise ValueError("Each upper bound must exceed its lower bound.")

        validated_bounds.append((lower, upper))

    validated_cells = []

    for count in cells:
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise cell_type_error("Cell counts must be integers.")

        if count < 1:
            raise ValueError("Cell counts must be positive.")

        validated_cells.append(int(count))

    return tuple(validated_bounds), tuple(validated_cells)


def _validate_face_positions(bounds, cells, face_positions, ndim):
    """Validate an optional per-axis face-coordinate specification.

    ``face_positions`` is either ``None`` (uniform spacing, the default) or
    a sequence with one entry per axis.  Each entry is ``None`` for a
    uniform axis or an array of ``cells[a] + 1`` strictly increasing face
    coordinates whose first and last values equal the axis bounds.
    """

    if face_positions is None:
        return (None,) * ndim

    try:
        face_positions = tuple(face_positions)
    except TypeError as exc:
        raise ValueError("face_positions must be a sequence or None.") from exc

    if len(face_positions) != ndim:
        raise ValueError("face_positions must have one entry per axis.")

    validated = []

    for axis, (position, (lower, upper), count) in enumerate(
        zip(face_positions, bounds, cells)
    ):
        if position is None:
            validated.append(None)
            continue

        array = np.asarray(position, dtype=float)

        if array.ndim != 1:
            raise ValueError(
                f"face_positions[{axis}] must be a one-dimensional array."
            )
        if array.size != count + 1:
            raise ValueError(
                f"face_positions[{axis}] must contain cells + 1 = "
                f"{count + 1} values; got {array.size}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"face_positions[{axis}] must contain only finite values."
            )
        if np.any(np.diff(array) <= 0.0):
            raise ValueError(
                f"face_positions[{axis}] must be strictly increasing."
            )
        if not np.isclose(array[0], lower) or not np.isclose(array[-1], upper):
            raise ValueError(
                f"face_positions[{axis}] must start at {lower} and end at "
                f"{upper} to match the axis bounds."
            )

        validated.append(array)

    return tuple(validated)


def _axis_faces(lower, upper, count, positions):
    """Return face coordinates: the supplied positions or uniform spacing."""
    if positions is None:
        return np.linspace(lower, upper, count + 1, dtype=float)
    return np.array(positions, dtype=float, copy=True)


def _face_to_center_distances(faces, stretch=1.0):
    """Distance from every face to its adjacent cell centre.

    Interior faces sit between two cell centres and carry the full spacing
    between them.  Boundary faces carry half the adjacent cell width.
    For curved meshes the distances are multiplied by ``stretch`` (the
    radius at the face), which converts an angular spacing to an arc length.
    """
    centers = 0.5 * (faces[:-1] + faces[1:])
    distances = np.empty(faces.size, dtype=float)

    if faces.size > 1:
        distances[1:-1] = centers[1:] - centers[:-1]

    distances[0] = 0.5 * (faces[1] - faces[0]) if faces.size > 1 else 0.0
    distances[-1] = 0.5 * (faces[-1] - faces[-2]) if faces.size > 1 else 0.0

    return distances * stretch


def _cell_widths(faces):
    """Width of every cell along one axis: diff of the face positions."""
    return np.diff(faces)


class CartesianMesh(StructuredMesh):
    """Structured Cartesian mesh, uniform or graded per axis.

    ``face_positions`` optionally supplies explicit face coordinates for any
    axis (``None`` keeps that axis uniform).  Every downstream conductance
    is built from the face coordinates and cell centres, so graded cells
    are handled exactly: the two-point resistance of an internal face splits
    the cell-centre-to-cell-centre distance at the actual face position,
    which matters whenever the conductivity differs between the two cells.
    """

    def __init__(self, bounds, cells, periodic_axes=None, face_positions=None):

        try:
            cells = tuple(cells)
        except TypeError as exc:
            raise ValueError("Cells must be iterable.") from exc

        ndim = len(cells)

        if ndim not in (1, 2, 3):
            raise ValueError("Cartesian mesh supports 1D, 2D, and 3D.")

        if periodic_axes is None:
            periodic_axes = (False,) * ndim
        else:
            try:
                periodic_axes = tuple(periodic_axes)
            except TypeError as exc:
                raise ValueError("Periodic axes must be iterable.") from exc

            if len(periodic_axes) != ndim:
                raise ValueError("Periodic axes must match the mesh dimensions.")

            if any(not isinstance(value, (bool, np.bool_)) for value in periodic_axes):
                raise TypeError("Periodic axis values must be boolean.")

        bounds, cells = _validate_mesh_input(
            bounds,
            cells,
            ndim,
            cell_type_error=ValueError,
        )
        face_positions = _validate_face_positions(
            bounds, cells, face_positions, ndim
        )

        self._ndim = ndim
        self._shape = cells
        self._periodic_axes = tuple(bool(value) for value in periodic_axes)

        self._faces = tuple(
            _axis_faces(lower, upper, n, positions)
            for (lower, upper), n, positions in zip(bounds, cells, face_positions)
        )

        self._widths = tuple(_cell_widths(faces) for faces in self._faces)

        self._cell_centers = tuple(
            0.5 * (faces[:-1] + faces[1:]) for faces in self._faces
        )

        self._cell_volumes = self._build_cell_volumes()
        self._face_areas = self._build_face_areas()
        self._face_distances = self._build_face_distances()

    def _build_cell_volumes(self):

        return np.prod(np.meshgrid(*self._widths, indexing="ij"), axis=0)

    def _build_face_areas(self):

        areas = []

        for axis in range(self._ndim):
            face_shape = list(self._shape)
            face_shape[axis] += 1

            other_axes = [self._widths[i] for i in range(self._ndim) if i != axis]

            if other_axes:
                area = np.prod(
                    np.meshgrid(*other_axes, indexing="ij"),
                    axis=0,
                )
            else:
                area = np.array(1.0)

            shape = list(area.shape)
            shape.insert(axis, 1)

            areas.append(np.broadcast_to(area.reshape(shape), tuple(face_shape)).copy())

        return tuple(areas)

    def _build_face_distances(self):

        distances = []

        for axis in range(self._ndim):
            face_shape = list(self._shape)
            face_shape[axis] += 1

            distance = _face_to_center_distances(self._faces[axis])

            shape = [1] * self._ndim
            shape[axis] = face_shape[axis]

            distances.append(
                np.broadcast_to(distance.reshape(shape), tuple(face_shape)).copy()
            )

        return tuple(distances)

    @property
    def ndim(self):
        return self._ndim

    @property
    def shape(self):
        return self._shape

    @property
    def periodic_axes(self):
        return self._periodic_axes

    @property
    def cell_centers(self):
        return self._cell_centers

    @property
    def cell_volumes(self):
        return self._cell_volumes

    @property
    def face_areas(self):
        return self._face_areas

    @property
    def face_distances(self):
        return self._face_distances

    @property
    def face_coordinates(self):
        return self._faces


class CylindricalMesh(StructuredMesh):
    """Structured 3D cylindrical mesh in (r, theta, z), uniform or graded."""

    def __init__(self, bounds, cells, face_positions=None):

        bounds, cells = _validate_mesh_input(bounds, cells, 3)
        face_positions = _validate_face_positions(
            bounds, cells, face_positions, 3
        )

        (r_min, _r_max), (theta_min, theta_max), _ = bounds

        if r_min < 0:
            raise ValueError("The radial coordinate cannot be negative.")

        if theta_max - theta_min > 2.0 * np.pi + 1e-12:
            raise ValueError("Angular extent cannot exceed 2*pi.")

        r_bounds, theta_bounds, z_bounds = bounds
        nr, ntheta, nz = cells

        self._shape = cells

        r_positions, theta_positions, z_positions = face_positions
        self._r_faces = _axis_faces(*r_bounds, nr, r_positions)
        self._theta_faces = _axis_faces(*theta_bounds, ntheta, theta_positions)
        self._z_faces = _axis_faces(*z_bounds, nz, z_positions)

        self._r_centers = 0.5 * (self._r_faces[:-1] + self._r_faces[1:])
        self._theta_centers = 0.5 * (self._theta_faces[:-1] + self._theta_faces[1:])
        self._z_centers = 0.5 * (self._z_faces[:-1] + self._z_faces[1:])

        dr = np.diff(self._r_faces)
        dtheta = np.diff(self._theta_faces)
        dz = np.diff(self._z_faces)

        # Cell volumes: (Nr, Ntheta, Nz)
        self._cell_volumes = (
            0.5
            * (self._r_faces[1:] ** 2 - self._r_faces[:-1] ** 2)[:, None, None]
            * dtheta[None, :, None]
            * dz[None, None, :]
        )

        # Face areas: radial, angular, axial.
        radial_areas = (
            self._r_faces[:, None, None] * dtheta[None, :, None] * dz[None, None, :]
        )

        angular_areas = dr[:, None, None] * dz[None, None, :]
        angular_areas = np.broadcast_to(
            angular_areas,
            (nr, ntheta + 1, nz),
        ).copy()

        axial_areas = (
            0.5
            * (self._r_faces[1:] ** 2 - self._r_faces[:-1] ** 2)[:, None, None]
            * dtheta[None, :, None]
        )
        axial_areas = np.broadcast_to(
            axial_areas,
            (nr, ntheta, nz + 1),
        ).copy()

        self._face_areas = (
            radial_areas,
            angular_areas,
            axial_areas,
        )

        # Radial face-to-center distances.
        radial_distances = np.concatenate(
            (
                [0.5 * dr[0]],
                np.diff(self._r_centers) if nr > 1 else [],
                [0.5 * dr[-1]],
            )
        )
        radial_distances = np.broadcast_to(
            radial_distances[:, None, None],
            (nr + 1, ntheta, nz),
        ).copy()

        # Angular face-to-center distances.
        angular_spacing = (
            self._r_centers[:, None, None] * np.diff(self._theta_centers)[None, :, None]
            if ntheta > 1
            else np.empty((nr, 0, 1))
        )

        angular_boundary_spacing = (
            self._r_centers[:, None, None]
            * np.array(
                [
                    0.5 * dtheta[0],
                    0.5 * dtheta[-1],
                ]
            )[None, :, None]
        )

        angular_distances = np.concatenate(
            (
                angular_boundary_spacing[:, :1, :],
                angular_spacing,
                angular_boundary_spacing[:, 1:, :],
            ),
            axis=1,
        )

        angular_distances = np.broadcast_to(
            angular_distances,
            (nr, ntheta + 1, nz),
        ).copy()

        # Axial face-to-center distances.
        axial_distances = np.concatenate(
            (
                [0.5 * dz[0]],
                np.diff(self._z_centers) if nz > 1 else [],
                [0.5 * dz[-1]],
            )
        )
        axial_distances = np.broadcast_to(
            axial_distances[None, None, :],
            (nr, ntheta, nz + 1),
        ).copy()

        self._face_distances = (
            radial_distances,
            angular_distances,
            axial_distances,
        )

    @property
    def ndim(self):
        return 3

    @property
    def shape(self):
        return self._shape

    @property
    def cell_centers(self):
        return (
            self._r_centers,
            self._theta_centers,
            self._z_centers,
        )

    @property
    def cell_volumes(self):
        return self._cell_volumes

    @property
    def face_areas(self):
        return self._face_areas

    @property
    def face_coordinates(self):
        return (
            self._r_faces,
            self._theta_faces,
            self._z_faces,
        )

    @property
    def face_distances(self):
        return self._face_distances

    @property
    def periodic_axes(self):
        """Periodicity in (r, theta, z)."""

        angular_extent = self._theta_faces[-1] - self._theta_faces[0]

        return (
            False,
            bool(np.isclose(angular_extent, 2.0 * np.pi)),
            False,
        )


class SphericalMesh(StructuredMesh):
    """Structured 3D spherical mesh in (r, theta, phi), uniform or graded."""

    def __init__(self, bounds, cells, face_positions=None):

        bounds, cells = _validate_mesh_input(bounds, cells, 3)
        face_positions = _validate_face_positions(
            bounds, cells, face_positions, 3
        )

        (
            (r_min, _r_max),
            (theta_min, theta_max),
            (phi_min, phi_max),
        ) = bounds

        if r_min < 0:
            raise ValueError("The radial coordinate cannot be negative.")

        if theta_min < 0 or theta_max > np.pi:
            raise ValueError("Polar angle bounds must lie between 0 and pi.")

        if phi_max - phi_min > 2.0 * np.pi + 1e-12:
            raise ValueError("Azimuthal extent cannot exceed 2*pi.")

        r_bounds, theta_bounds, phi_bounds = bounds
        nr, ntheta, nphi = cells

        self._shape = cells

        r_positions, theta_positions, phi_positions = face_positions
        self._r_faces = _axis_faces(*r_bounds, nr, r_positions)
        self._theta_faces = _axis_faces(*theta_bounds, ntheta, theta_positions)
        self._phi_faces = _axis_faces(*phi_bounds, nphi, phi_positions)

        self._r_centers = 0.5 * (self._r_faces[:-1] + self._r_faces[1:])
        self._theta_centers = 0.5 * (self._theta_faces[:-1] + self._theta_faces[1:])
        self._phi_centers = 0.5 * (self._phi_faces[:-1] + self._phi_faces[1:])

        dr = np.diff(self._r_faces)
        dtheta = np.diff(self._theta_faces)
        dphi = np.diff(self._phi_faces)

        radial_integral = (self._r_faces[1:] ** 3 - self._r_faces[:-1] ** 3) / 3.0

        angular_integral = np.cos(self._theta_faces[:-1]) - np.cos(
            self._theta_faces[1:]
        )

        # Cell volumes: (Nr, Ntheta, Nphi)
        self._cell_volumes = (
            radial_integral[:, None, None]
            * angular_integral[None, :, None]
            * dphi[None, None, :]
        )

        # Radial face areas: (Nr+1, Ntheta, Nphi)
        radial_areas = (
            self._r_faces[:, None, None] ** 2
            * angular_integral[None, :, None]
            * dphi[None, None, :]
        )

        theta_sines = np.sin(self._theta_faces).copy()

        theta_sines[
            np.isclose(self._theta_faces, 0.0) | np.isclose(self._theta_faces, np.pi)
        ] = 0.0

        # Polar face areas: (Nr, Ntheta+1, Nphi)
        theta_areas = (
            0.5
            * (self._r_faces[1:] ** 2 - self._r_faces[:-1] ** 2)[:, None, None]
            * theta_sines[None, :, None]
            * dphi[None, None, :]
        )

        # Azimuthal face areas: (Nr, Ntheta, Nphi+1)
        phi_areas = (
            0.5
            * (self._r_faces[1:] ** 2 - self._r_faces[:-1] ** 2)[:, None, None]
            * dtheta[None, :, None]
        )
        phi_areas = np.broadcast_to(
            phi_areas,
            (nr, ntheta, nphi + 1),
        ).copy()

        self._face_areas = (
            radial_areas,
            theta_areas,
            phi_areas,
        )

        # Coordinate-center distances, including half-cell
        # boundary distances.
        radial_spacing = np.concatenate(
            (
                [0.5 * dr[0]],
                np.diff(self._r_centers),
                [0.5 * dr[-1]],
            )
        )

        theta_spacing = np.concatenate(
            (
                [0.5 * dtheta[0]],
                np.diff(self._theta_centers),
                [0.5 * dtheta[-1]],
            )
        )

        phi_spacing = np.concatenate(
            (
                [0.5 * dphi[0]],
                np.diff(self._phi_centers),
                [0.5 * dphi[-1]],
            )
        )

        # Radial distances: (Nr+1, Ntheta, Nphi)
        radial_distances = np.broadcast_to(
            radial_spacing[:, None, None],
            (nr + 1, ntheta, nphi),
        ).copy()

        # Polar distances: (Nr, Ntheta+1, Nphi)
        theta_distances = self._r_centers[:, None, None] * theta_spacing[None, :, None]
        theta_distances = np.broadcast_to(
            theta_distances,
            (nr, ntheta + 1, nphi),
        ).copy()

        # Azimuthal distances: (Nr, Ntheta, Nphi+1)
        phi_distances = (
            self._r_centers[:, None, None]
            * np.sin(self._theta_centers)[None, :, None]
            * phi_spacing[None, None, :]
        )
        phi_distances = np.broadcast_to(
            phi_distances,
            (nr, ntheta, nphi + 1),
        ).copy()

        self._face_distances = (
            radial_distances,
            theta_distances,
            phi_distances,
        )

    @property
    def ndim(self):
        return 3

    @property
    def shape(self):
        return self._shape

    @property
    def cell_centers(self):
        return (
            self._r_centers,
            self._theta_centers,
            self._phi_centers,
        )

    @property
    def face_coordinates(self):
        return (
            self._r_faces,
            self._theta_faces,
            self._phi_faces,
        )

    @property
    def cell_volumes(self):
        return self._cell_volumes

    @property
    def face_areas(self):
        return self._face_areas

    @property
    def face_distances(self):
        return self._face_distances

    @property
    def periodic_axes(self):
        """Periodicity in (r, theta, phi)."""

        angular_extent = self._phi_faces[-1] - self._phi_faces[0]

        return (
            False,
            False,
            bool(np.isclose(angular_extent, 2.0 * np.pi)),
        )


class AxisymmetricMesh(StructuredMesh):
    """Structured 2-D axisymmetric mesh in (r, z).

    A cylindrical (r, theta, z) problem whose solution is independent of
    theta reduces to a 2-D (r, z) field: the theta-faces have zero net heat
    flow and the per-radian geometry is integrated analytically.  This class
    exposes that reduced mesh directly, so a solver sees shape ``(nr, nz)``
    with r on axis 0 and z on axis 1.

    The angular faces of an axisymmetric cell carry no temperature gradient,
    so no conductance is needed in a fictitious theta direction: the mesh has
    exactly two axes.
    """

    def __init__(self, bounds, cells, face_positions=None):
        bounds, cells = _validate_mesh_input(bounds, cells, 2)
        face_positions = _validate_face_positions(
            bounds, cells, face_positions, 2
        )

        (r_min, _r_max), _ = bounds
        if r_min < 0:
            raise ValueError("The radial coordinate cannot be negative.")

        nr, nz = cells
        r_bounds, z_bounds = bounds

        self._shape = cells
        r_positions, z_positions = face_positions
        self._r_faces = _axis_faces(*r_bounds, nr, r_positions)
        self._z_faces = _axis_faces(*z_bounds, nz, z_positions)

        self._r_centers = 0.5 * (self._r_faces[:-1] + self._r_faces[1:])
        self._z_centers = 0.5 * (self._z_faces[:-1] + self._z_faces[1:])

        dr = np.diff(self._r_faces)
        dz = np.diff(self._z_faces)

        # Per-radian volumes and areas (a full 2*pi factor cancels in every
        # conductance and in the cell balance).  The area of a radial face
        # is r_f * dz per radian: it must carry the axial cell width, just
        # like the cell volume does.
        radial_integral = 0.5 * (self._r_faces[1:] ** 2 - self._r_faces[:-1] ** 2)
        self._cell_volumes = radial_integral[:, None] * dz[None, :]

        radial_areas = self._r_faces[:, None] * dz[None, :]
        axial_areas = np.broadcast_to(radial_integral[:, None], (nr, nz + 1)).copy()

        self._face_areas = (radial_areas, axial_areas)

        radial_distances = np.concatenate(
            (
                [0.5 * dr[0]],
                np.diff(self._r_centers) if nr > 1 else [],
                [0.5 * dr[-1]],
            )
        )
        radial_distances = np.broadcast_to(
            radial_distances[:, None], (nr + 1, nz)
        ).copy()

        axial_distances = np.concatenate(
            (
                [0.5 * dz[0]],
                np.diff(self._z_centers) if nz > 1 else [],
                [0.5 * dz[-1]],
            )
        )
        axial_distances = np.broadcast_to(
            axial_distances[None, :], (nr, nz + 1)
        ).copy()

        self._face_distances = (radial_distances, axial_distances)

    @property
    def ndim(self):
        return 2

    @property
    def shape(self):
        return self._shape

    @property
    def cell_centers(self):
        return (self._r_centers, self._z_centers)

    @property
    def cell_volumes(self):
        return self._cell_volumes

    @property
    def face_areas(self):
        return self._face_areas

    @property
    def face_distances(self):
        return self._face_distances

    @property
    def face_coordinates(self):
        return (self._r_faces, self._z_faces)

    @property
    def periodic_axes(self):
        return (False, False)
