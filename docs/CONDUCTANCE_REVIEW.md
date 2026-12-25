# Review of the face-conductance formulations (curved meshes, face groups)

Scope: `tat/mesh/structured.py`, `tat/fvm/control_volume.py`, `tat/fvm/face_flux.py`,
`tat/fvm/assembly.py`, `tat/boundary_conditions.py`, `tat/models.py`, read line by line
on `main` at `37d35f2`, and checked with hand-derivable numbers (2 to 4 cells, values
computed on paper) rather than with a generic checker.

Every "measured" number below was produced by a small script against the unmodified
library before any change.

## 0. Result of the review

The **conductance values are right**.  For every mesh, axis and face that was checked
against a hand calculation, `internal_face_conductance`, `boundary_face_conductance`
and `periodic_face_conductance` return the number the documented formula gives
(agreement to 1e-15).  In particular the suspicion that the spherical polar-axis
conductances were "2.5x too large" was wrong: `k = 2.5` had been applied twice in the
independent checker.  Recomputed by hand for
`SphericalMesh((0.3, 1.0), (0.4, 2.7), (0.2, 5.9)), cells = (4, 3, 3), k = 2.5`:

| quantity (r-cell 0, phi-cell 0) | hand value | library |
|---|---|---|
| internal face at theta = 1.1667: `k A / (r_c dtheta)` | 0.996898 | 0.996898 |
| lower face at theta = 0.4: `k A / (r_c dtheta/2)` | 0.844445 | 0.844445 |
| upper face at theta = 2.7 | 0.926764 | 0.926764 |

`A = 1/2 (r2^2 - r1^2) sin(theta_f) dphi`, distance `r_c dtheta`: area already carries
`sin(theta_f)` and the distance already carries `r_c`; there is no missing or extra
factor.

The **root cause of the observed errors is not in the formulas.  It is in the layout
(face-group shape) convention**, and the code implements two different conventions at
once:

* `ControlVolume.boundary_face_slices(axis, side)` replaces the slice along `axis` by an
  integer, so numpy **removes** that dimension.  `face_areas[axis][face]` is therefore
  `(4, 3)` for a sphere of shape `(4, 3, 3)` on axis 1, and `()` for a 1-D mesh.
* `boundary_face_conductance` returns arrays with the dimension **kept** as length 1
  (`(4, 1, 3)`), because `np.divide(..., out=...)` broadcasts the index expression and a
  literal `1.0` to the full length-1 group shape.

On an ordinary Cartesian mesh of shape `(3, 4)` nothing notices, because
`broadcast_to` in the mesh constructor filled the length-1 dimension with copies, so
`a[0]` and `a[0:1, :]` hold the same numbers.  Wherever a dimension has size 1, or
where the two conventions meet, the code is wrong.

## 1. Findings

Severity: **A** = silently wrong numbers, **B** = correct use raises / invalid input is
accepted, **C** = formulation error visible in convergence.

### A. Wrong results

**A1. Boundary conductances are assigned to the wrong cells when a transverse axis has
one cell.**  `assemble_temperature_boundaries` requires the "removed" shape, so any
array that carries the geometry of the face itself (face areas) has to be written with
the axis kept as length 1.  That array is accepted and silently mapped to the wrong
cells.  Measured, solid sphere `((0, 1), (0, pi), (0, 2 pi))`, cells `(2, 1, 1)`, k = 15,
outer face held at 300 K, Dirichlet on theta "upper" at 400 K with conductance
`15 * A_pole / (r_c dtheta / 2)` where `A_pole = face_areas[1][1, -1, :] = (1.0,)`:

* expected `T[:, 0, 0] = [364.59, 311.80]`
* library returns `[362.11, 305.79]`

The 1.0 of `A_pole` landed in the last cell of the flattened `(2, 1, 1)` grid, i.e. in
the second **radial** cell, instead of "the first radial cell, theta face".  Same class
of error for periodic conductances and heat fluxes on such meshes.

**A2. `cell_heat_balance` drops boundary rates when a transverse axis has one cell.**
With the "removed" shapes the rates broadcast against a kept shape and the extra ones
are discarded:

* cylindrical mesh `(1, 3, 1)` (theta periodic, r and z have one cell): the lower radial
  boundary rates `[[1.], [2.], [3.]]` are accepted (expected shape `(3, 1)`) and the
  balance is `[[1.], [2.], [-3.]]` instead of `[[2.], [2.], [0.]]`.  4 W of a 6 W inflow
  disappear.
* Cartesian `(1, 3)`: lower-x rates `[1., 2., 3.]` (expected shape `(3,)`) give
  `[[1, 2, -3]]` instead of `[[2, 2, 0]]`.

**A3. A Dirichlet temperature prescribed on a zero-area face is silently ignored.**
On `SphericalMesh((0, 1), (0, pi), (0, 2 pi))` cells `(3, 2, 2)` with `T = 300` on the
inner face and `T = 400` on the outer face the answer is 400 K everywhere, whatever is
prescribed on the axis (`PrescribedTemperature(0, "lower", 300.)` -> 400, `350.` -> 400).
The assembly puts `g = 0` on the diagonal and `g T_b = 0` in the right-hand side.  The
same holds for the polar caps of a full sphere, the `r = 0` face of a solid cylinder
and of an axisymmetric mesh.  A zero conductance there is the correct value of the
conductance (it is what "zero-area face has zero conductance" means), but a boundary
condition that has no effect at all must not be accepted silently.

### B. Correct use fails, invalid input passes

**B1. The library's own boundary conductance cannot be fed back into its assembly.**

```
cv = ControlVolume(CartesianMesh(((0, 1), (0, 1)), (1, 1)))
assemble_temperature_boundaries(cv, {(0, "lower"): boundary_face_conductance(cv, 2.5, 0, "lower")},
                                   {(0, "lower"): np.array([300.])})
-> ValueError: Boundary fields for (0, 'lower') must have shape (1,).
```

The same happens for every cylindrical, spherical and axisymmetric mesh that has an
axis with one cell, and for `periodic_face_conductance`.  1-D Cartesian meshes work only
because the "kept" array is a 0-d array that happens to broadcast into shape `(1,)`.

**B2. Prescribed-temperature heat rate is wrong on 1-D meshes.**
`boundary_face_heat_rate(cv, T, 400., 15., 0, "lower")` on a 1-D slab of 40 cells
returns a 0-d array instead of a length-1 array; `cell_heat_balance` then raises
`ValueError: Boundary heat rates for axis 0, side lower must have shape (1,).`  The
worked example of the user guide §12 (`examples/diagnostics.py`) therefore only works
because Python float scalars are accepted as 0-d arrays, not because shapes agree.

**B3. `boundary_face_conductance` returns a different shape from the face group it
describes**, on every 3-D and 2-D curved mesh: `(3, 2)` for an axis-1 face group of shape
`(3, 1, 2)` etc.  Any comparison, indexing or reshape by the caller has to guess which
convention a given function follows.

**B4. Full-sphere meshes behave differently for even and odd polar cell counts.**
With Dirichlet data on both polar caps and on both radial faces
(`SphericalMesh((0.3, 1), (0, pi), (0, 2 pi))`, `cells = (1, nth, 1)`):

| nth | result |
|---|---|
| 4 | `RuntimeError: Factor is exactly singular` |
| 8, 16, 32 | `T = 0.0` everywhere, i.e. not the prescribed 300 / 400 K, no error |

`nth = 4` is singular because both pole rows have a zero diagonal and the internal
operator happens to complete a null space.  Nothing in the library tells the user that
the polar condition was never applied.

**B5. Prescribed values on zero-area faces are accepted everywhere** (Dirichlet,
`HeatFlux`, `Convection`, `Radiation`, `boundary_face_heat_rate`, `boundary_heat_flux_rate`):
a flux of 10 W/m^2 on the `r = 0` face of a solid sphere gives `T = 0` (no flux entered)
without any warning; a convection film at a pole likewise.

**B6. `boundary_face_conductance` at a pole.**  Where the polar face has zero area the
conductance is 0 (correct, see A3).  Away from the pole it is `k A / (r_c dtheta / 2)`
with `A` the area at the face, which is the documented two-point formula.

### C. Formulation errors visible in convergence

**C1. Azimuthal conductance of the spherical mesh, factor `1 / sin(theta_c)`.**
(The stored distance is right, the conductance formula is not.)  From `theory.md` §2 the
distance on the phi axis is `r_c sin(theta_c) dphi`; the cell-centre gradient is
`(T_n - T_p) / (r_c sin(theta_c) dphi)`, so the two-point conductance is

    G = k A_f / (r_c sin(theta_c) dphi) = k (r2^2 - r1^2) dtheta / (2 r_c sin(theta_c) dphi)

which is what the code returns (checked by hand, e.g. 1.659261 for
`((0.3, 1), (0.4, 2.7), (0.2, 3.0))`, cells `(1, 1, 1)`, theta-lower face).  This item is
listed only to record that it was checked and found correct.

**C2. Axisymmetric mesh, factor `1 / r` in the axial conductance.**
The mesh stores per-radian geometry: `A_axial = 1/2 (r2^2 - r1^2)` (no `r`), the distance
is `dz`.  For `T(r, z) = a + b z` (harmonic) the exact heat rate through an axial face
per radian is `-k A_axial b`; the discrete one is `G (T_p - T_n)` with
`G = k A_axial / dz`, which is also `-k A_axial b`.  Checked by hand for
`((0.3, 1.0), (0.0, 0.5))`, cells `(1, 1)`, k = 2.5: `G = 4.550000`.  Correct.

**C3. Cylindrical and spherical angular axes use the straight-line distance through a
curved block** (see §2).  Not a bookkeeping bug, an `O(1)` error of the two-point
formula itself on coarse graded meshes with large `k` contrasts; recorded as a
limitation, not fixed here.

## 2. What was checked and found correct

* Internal conductances on every axis of all four meshes equal the documented formulas:
  radial log (cylinder, axisymmetric) and inverse-radius (sphere) laws internally and at
  boundaries, two-point `k A / (d_Pf / k_P + d_Nf / k_N)` with the split at the actual
  face position, contact resistance `R_c / A`.
* Zero-area faces (`r = 0`, poles) have zero conductance in all three conductance
  functions.
* Conservation: the assembled conduction matrix is symmetric and has zero row sums on
  every mesh probed (max deviation 9e-16); uniform temperature gives zero heat rate
  through every internal, boundary and periodic face on every mesh probed.
* A linear azimuthal profile `T = phi` is reproduced to 2e-15 on a **graded** phi axis
  of a spherical mesh, and `T = theta` to 9e-16 on a graded theta axis of a cylindrical
  mesh.
* Solid-sphere transient (Heisler, Bi from 0.1 to infinity), cylinder log profile,
  axisymmetric log profile and the axisymmetric harmonic `r^2 - 2 z^2`: unchanged by
  the shape defects above because their transverse axes have more than one cell or their
  conditions are scalars.

## 3. What the fix actually changed

The review measured defects, and the fix resolves them in the logic of the
code — one place per concern — rather than by patching individual call sites:

1. **One layout convention for every face group**: the shape of the mesh
   with the group's own axis kept as a length-1 slice (internal groups:
   `n - 1`).  This is the layout the mesh already stores `face_areas` and
   `face_distances` in, and the one the "kept" conductance/heat-rate
   returns already used.
2. `ControlVolume.boundary_face_slices` and `periodic_face_slices` return
   slices of that form instead of dropping the axis.
3. The input validators of the assembly and of `cell_heat_balance` accept
   **only** the group shape; a 0-d value is still broadcast (a scalar is a
   statement "the same on every face"), anything else raises.
4. `cell_heat_balance` accumulates with explicit broadcasting, so a rate
   cannot be dropped on a single-cell transverse axis.
5. A boundary condition that prescribes a temperature or flux on a face of
   zero area raises `ValueError` naming the axis and side; it used to be
   accepted and had no effect.  `Insulated` on such a face remains valid.

Conductance **values are unchanged** — every formula in `docs/theory.md`
§2 is byte-for-byte the documented one (radial laws, two-point split,
contact resistance, pole behaviour).

The existing suite pinned the old layout in 25 tests (boundary face slices
and group-shaped fields, periodic seam shapes and per-cell distribution,
steady/transient driver inputs, radial boundary shapes and the
`cell_heat_balance` tests).  Those tests were updated to the 0-d-scalar or
kept-axis-group shape they now pass, deliberately, and the whole suite
passes (532 passed, 1 skipped, including 9 new hand-derivable tests in
`tests/fvm/test_face_conductance_layout.py`).

After the fix:

- A1 is resolved: boundary conductances and temperatures are validated and
  mapped per cell of the group — a per-theta temperature field on the
  cylindrical `(1, 3, 1)` mesh puts each value on the correct cell.
- A2 is resolved: `cell_heat_balance` accumulates rates with the kept-axis
  layout — `[[1.], [2.], [3.]]` in a `(1, 3, 1)` group lands as 1, 2, 3 W
  in the three angular cells.
- B1 is resolved: `boundary_face_conductance` output feeds `assembly`
  directly (a 0-d scalar or the exact group shape).
- B2 is resolved: 1-D `boundary_face_heat_rate` returns a length-1 array.
- B3 is resolved: every boundary conductance and heat-rate function returns
  exactly the geometry of its face group.
- B4 is resolved by decision 5: a Dirichlet on a polar cap of a full sphere
  now raises `ValueError` instead of giving a singular matrix or `T = 0`.
- B5 is resolved: Dirichlet, HeatFlux, Convection and Radiation on a
  zero-area face all raise `ValueError` at assembly time.
- B6 is unchanged (correct): a polar face with zero area has zero
  conductance.
