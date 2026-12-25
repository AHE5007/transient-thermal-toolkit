from numbers import Integral

import numpy as np

from tat.mesh.structured import StructuredMesh


class ControlVolume:
    """Finite-volume view of a structured mesh.

    Provides access to mesh geometry and indexing helpers for
    internal faces, boundary faces, and periodic connections.
    """

    def __init__(self, mesh: StructuredMesh):
        if not isinstance(mesh, StructuredMesh):
            raise TypeError("mesh must be a StructuredMesh instance.")

        self._mesh = mesh
        # The flat cell indices depend only on the (immutable) mesh shape;
        # assembling them once here spares every assembly call a rebuild.
        self._cell_ids = np.arange(np.prod(mesh.shape)).reshape(mesh.shape)

    @property
    def mesh(self):
        return self._mesh

    @property
    def ndim(self):
        return self._mesh.ndim

    @property
    def shape(self):
        return self._mesh.shape

    @property
    def cell_volumes(self):
        return self._mesh.cell_volumes

    @property
    def cell_ids(self):
        """Flat cell indices ``0..N-1`` arranged in the mesh shape.

        The array is built once and shared; treat it as read-only.
        """
        return self._cell_ids

    @property
    def face_areas(self):
        return self._mesh.face_areas

    @property
    def face_distances(self):
        return self._mesh.face_distances

    @property
    def face_coordinates(self):
        return self._mesh.face_coordinates

    @property
    def periodic_axes(self):
        return self._mesh.periodic_axes

    @property
    def degenerate_faces(self):
        return self._mesh.degenerate_faces

    def _validate_axis(self, axis):
        if isinstance(axis, bool) or not isinstance(axis, Integral):
            raise TypeError("Axis must be an integer.")

        if not 0 <= axis < self.ndim:
            raise ValueError("Axis is outside the mesh dimensions.")

        return int(axis)

    def internal_face_slices(self, axis):
        """Return P-cell, N-cell, and face indexing tuples.

        P is the lower-index cell and N is the higher-index cell.
        """
        axis = self._validate_axis(axis)

        p = [slice(None)] * self.ndim
        n = [slice(None)] * self.ndim
        face = [slice(None)] * self.ndim

        p[axis] = slice(0, -1)
        n[axis] = slice(1, None)
        face[axis] = slice(1, -1)

        return tuple(p), tuple(n), tuple(face)

    def boundary_face_slices(self, axis, side):
        """Return adjacent-cell and boundary-face indexing tuples.

        Both tuples keep ``axis`` as a length-1 slice, so the selected
        cells and the selected faces have the shape of the mesh with ``1``
        on ``axis`` -- the same layout as ``face_areas[axis][face]`` and
        as every boundary array of :mod:`tat.fvm.face_flux`.
        """
        axis = self._validate_axis(axis)

        if side not in ("lower", "upper"):
            raise ValueError("Side must be 'lower' or 'upper'.")

        # ``:1`` selects the first entry and ``-1:`` the last; ``slice(-1, 0)``
        # would select nothing.
        along = slice(None, 1) if side == "lower" else slice(-1, None)

        cell = [slice(None)] * self.ndim
        face = [slice(None)] * self.ndim

        cell[axis] = along
        face[axis] = along

        return tuple(cell), tuple(face)

    def periodic_face_slices(self, axis):
        """Return last/first cells and the two periodic seam faces.

        Every tuple keeps ``axis`` as a length-1 slice (see
        :meth:`boundary_face_slices`).
        """
        axis = self._validate_axis(axis)

        if not self.periodic_axes[axis]:
            raise ValueError("The selected axis is not periodic.")

        last_cell = [slice(None)] * self.ndim
        first_cell = [slice(None)] * self.ndim
        lower_face = [slice(None)] * self.ndim
        upper_face = [slice(None)] * self.ndim

        last_cell[axis] = slice(-1, None)
        first_cell[axis] = slice(None, 1)
        lower_face[axis] = slice(None, 1)
        upper_face[axis] = slice(-1, None)

        return (
            tuple(last_cell),
            tuple(first_cell),
            tuple(lower_face),
            tuple(upper_face),
        )
