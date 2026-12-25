# Comparison with other codes for transient conduction

This document positions the Transient Thermal Analysis Toolkit (`tat`)
against five established alternatives — FiPy, OpenFOAM, FEniCSx, MOOSE
and COMSOL Multiphysics — for **transient heat conduction in solids**.
It summarises vendor/project documentation as of December 2026 (FiPy
4.0; COMSOL 6.3 documentation) and is written for users choosing a
tool and for readers of the associated manuscript: the point is not
that `tat` dominates these platforms (on most axes of generality it
does not), but to make the specialist trade-off explicit.

How to read the tables:

- **●** built in and usable without writing discretisation code;
- **◐** available, but requires a module, application-level code, or a
  user-written formulation/outer iteration in a general framework;
- **○** not available in the current release.

"Built in" is judged more strictly for the general frameworks: that a
Robin boundary is a routine variational integral in FEniCSx does not
make it a turnkey conduction feature. Conversely, the general
platforms are penalised precisely where `tat` is opinionated. All
entries describe conduction-relevant capability, not overall worth.

## Discretisation, meshes and physics

| Capability | tat | FiPy | OpenFOAM | FEniCSx | MOOSE | COMSOL |
|---|---|---|---|---|---|---|
| Method | Cell-centred FV, two-point flux | Cell-centred FV (term composition) | Collocated FV (laplacianFoam; chtMultiRegionFoam) | CG/DG FEM via UFL variational forms | FEM (libMesh), modular kernels/materials | FEM, heat-transfer interfaces |
| Meshes | Structured orthogonal 1D/2D/3D, graded axes (a) | Grids 1D/2D/3D + Gmsh polyhedral | blockMesh blocks, snappyHexMesh, general polyhedral | Built-in boxes + Gmsh import; unstructured | Generated + Exodus/Gmsh; unstructured, h-adaptive | Built-in automated mesher + CAD/mesh import |
| Native curvilinear grids (cyl./spherical/r–z) | ● coordinate-integrated conductances | ○ Cartesian only | ◐ wedge/cyclic patches; no r–z formulation | ◐ r-weighted axisymmetric forms by hand | ◐ specialty 1D/RZ in modules; mostly full 3D | ● 2D-axisymmetric native |
| Time integration | θ-scheme (BE/CN/FE); variable-step `advance()`; adaptive BE/CN heuristic control; Rannacher startup | ◐ implicit BE default; CN via explicit terms; Δt user-managed | ● Euler, CrankNicolson, BDF2; adjustable Δt control | ◐ any scheme formulated in UFL; PETSc TS available | ● BE/BDF2/CN; adaptive Δt controllers | ● adaptive variable-order BDF |
| Dirichlet BC | ● prescribed temperature, `f(t)` allowed | ● `constrain()` | ● fixedValue | ● essential BCs | ● Dirichlet/Function BCs | ● Temperature |
| Heat-flux BC | ● prescribed flux | ● fixed gradient / exterior flux | ● fixedGradient, externalWallHeatFlux | ● boundary integral | ● NeumannBC | ● Heat Flux |
| Convection (Robin) BC | ● `Convection(h, T_inf)`, `f(t)` allowed | ◐ custom flux/gradient terms | ● externalWallHeatFluxTemperature (+correlations) | ● Robin boundary integral (tutorial-standard) | ● convective-flux BCs in heat-transfer apps (b) | ● Convective Heat Flux (+correlations) |
| Radiation to ambient (single grey surface) | ● `eps·sigma·(T_inf^4 − T_s^4)` surface balance at the face temperature | ◐ user T⁴ source/BC terms | ● region radiation models (c) | ◐ T⁴ surface integral via SNES, by hand | ● radiative-flux BCs | ● Surface-to-Ambient Radiation |
| Enclosure (surface-to-surface) radiation | ○ | ○ | ● viewFactor model | ○ no built-in view-factor machinery | ● net-radiation method, view factors (d) | ● radiosity; diffuse/specular/semitransparent (d) |
| Participating-media radiation | ○ | ○ | ● P1 / fvDOM | ○ | ◐ P1 diffusion in FV module (Marshak BCs) | ● Rosseland / P1 / DOM |
| Insulated / symmetry / periodic | ● insulated; periodic axes | ● no-flux default; periodic grids | ● zeroGradient, symmetry, cyclic | ● natural; ◐ periodic spaces | ● natural; PeriodicBC | ● insulation, symmetry, periodic |
| Thermal contact resistance | ● `R_contact` on any internal face | ◐ via face-diffusivity fields, by hand | ◐ coupled patches = perfect contact; resistive baffles limited | ◐ interface/mortar formulations by hand | ● GapHeatTransfer; mortar gap conductance (e) | ● contact pairs / thin resistive layers (b) |
| Volumetric heat source | ● incl. time-dependent callables | ● source terms | ● fvOptions | ● linear-form source | ● HeatSource kernels | ● domain heat sources |
| Temperature-dependent k(T) | ● callable/tabulated, Newton+Picard | ◐ CellVariable updated in user sweep loop | ● solidThermo transport models | ● coefficient functions; automatic Jacobian | ● materials with ∂k/∂T (Newton-consistent) | ● material functions/tables of T |
| Temperature-dependent cp(T) / enthalpy form | ● enthalpy storage form (constant/tabulated/callable cp) | ◐ TransientTerm coefficient, user loop | ● Cp(T) thermo (enthalpy primary in CHT solids) | ● coefficient functions | ● material property functions | ● (apparent-cp infrastructure) |
| Phase change | ○ | ◐ phase-field solidification examples | ◐ meltingSolidification fvOption (fluid phase) | ◐ enthalpy/apparent-cp formulations by hand | ◐ application-level enthalpy models (f) | ● apparent-cp material + sharp Stefan interface |

## Solvers, scale and ecosystem

| Capability | tat | FiPy | OpenFOAM | FEniCSx | MOOSE | COMSOL |
|---|---|---|---|---|---|---|
| Nonlinear solve (conduction) | ● Picard-primed Newton, analytic Jacobian (k(T), cp(T), radiation); Picard fallback where unavailable | ◐ sweep+relaxation outer loop; coupled equations | ◐ segregated corrector loops | ● SNES Newton, UFL-automatic Jacobians | ● Newton–Krylov (PJFNK), AD Jacobians | ● full Newton, adaptive linearization |
| Direct sparse solver | ● SuperLU (default) | ● SciPy LU | ◐ UMFPACK option; iterative by design | ● PETSc LU (MUMPS/SUperLU_DIST) | ● PETSc direct (LU/MUMPS) | ● MUMPS/PARDISO |
| Krylov + preconditioning | ● CG/MINRES/GMRES/BiCGSTAB, Jacobi/ILU/AMG | ● CG/GMRES (SciPy/PETSc/Trilinos) | ● PCG/PBiCGStab, DILU/GAMG | ● PETSc Krylov suite | ● PETSc Krylov suite | ● iterative solvers + preconditioners |
| AMG / multigrid | ◐ PyAMG option (`tat[amg]`); smoothed aggregation V-cycle, mesh-independent iterations | ● PyAMG option | ● GAMG | ● Hypre via PETSc | ● Hypre via PETSc | ● multigrid/AMG preconditioners |
| Parallel execution | ○ single process (g) | ● MPI via PETSc/Trilinos (most meshes) | ● MPI-native | ● MPI-distributed | ● MPI-native, HPC-proven | ● MPI/cluster (HPC licences) |
| Flow / advection / multiphysics | ○ conduction only | ◐ advection–diffusion–reaction terms; flow user-built | ● full CFD + conjugate heat transfer | ● coupled variational multiphysics | ● flagship coupled applications | ● broadest multiphysics breadth |
| Moving / deforming mesh | ○ | ◐ level-set components (specialist) | ● dynamic mesh (ALE, overset) | ◐ ALE possible; adaptation partial | ◐ framework/application-level | ● moving mesh (ALE) |
| Interface | Python library; code-built meshes; no GUI | Pure-Python PDE library | C++ toolbox + case dictionaries | Python (dolfinx) + C++; weak-form DSL | C++ framework + input-file DSL, Python tooling | GUI model builder + Java API |
| Licence / cost | MIT | BSD (h) | GPL-3.0 (Foundation/ESI lineages) | LGPL-3.0 | LGPL-2.1 | Proprietary (base + module licences) |
| Typical role & scale | Teaching, verification, prototyping; 1D radial/2D/moderate 3D structured problems (g) | Materials-science PDE prototyping; moderate scale, PETSc/PyAMG path to large | Production CFD/CHT at HPC scale; conduction-only setup is heavyweight | HPC PDE research, large 3D; conduction is a user formulation | Reactor-scale coupled HPC programmes | Industrial engineering design, GUI-driven |

Notes:

- (a) Orthogonal structured grids only: no unstructured meshes, no CAD
  or mesh-file import; orthogonality keeps the two-point flux exact.
- (b) Application/module-dependent features of general frameworks.
- (c) Radiation models attach to regions (fluid in CHT; solid-region
  surface radiation uses the same models on solid patches).
- (d) MOOSE grey–diffuse net radiation over named sidesets with
  user/computed view factors; COMSOL radiosity with diffuse/specular/
  semitransparent, multi-band surfaces.
- (e) Node-on-face gap conductance with emissivities, and a mortar
  Lagrange-multiplier gap-conductance constraint.
- (f) Enthalpy-form kernels are described in INL design documents and
  used in applications; there is no turnkey Stefan feature in the base
  HeatConduction module.
- (g) Single process; independent cases parallelise trivially over
  processes. 3D direct solves are bounded by SuperLU fill-in (≈40³
  cells ≈ 1.2 GB / 75 s); the optional PyAMG path (`tat[amg]`)
  removes that limit with mesh-independent iteration counts, though
  at ≤40³ the transient storage diagonal still makes plain CG the
  fastest wall-clock option. One boundary condition per face is enforced
  by the assembly, so e.g. convection and radiation cannot be
  combined on the same face.
- (h) FiPy is developed at NIST and distributed under a BSD licence.

## Positioning

**`tat` (this toolkit)** is the specialist entry: a batteries-included
Python finite-volume solver for conduction on structured meshes —
including native cylindrical, spherical and axisymmetric (r–z) grids
that none of the general frameworks generate by default — with
curated conduction boundary conditions, time-dependent data, a
Rannacher startup for incompatible initial data, adaptive stepping,
and grid-convergence utilities. It deliberately excludes flow,
phase change, unstructured geometry and distributed-memory
parallelism. Its niche is small-to-medium structured conduction
studies (teaching, verification, prototyping, 1D-radial engineering
analysis) with a near-zero install footprint (NumPy/SciPy only) and
no meshing toolchain.

**FiPy** is the closest relative: a general-purpose Python
finite-volume PDE framework from NIST. It goes beyond conduction
(advection–diffusion–reaction, phase-field models, coupled systems)
and offers scalable PETSc/PyAMG/MPI solver backs, but conduction
boundary conditions, temperature-dependent coefficients and radiation
are composed by the user inside sweep loops, and grids are Cartesian
(Gmsh import aside).

**OpenFOAM** is a production CFD platform. Pure conduction is a
two-line case (`laplacianFoam`), and conjugate heat transfer with
solid regions, radiation models and HPC parallelism is its home
ground; a conduction-only user nevertheless pays the full CFD setup
cost (dictionaries, region coupling, polyhedral meshing), and there
is no native spherical/r–z finite-volume formulation.

**FEniCSx** is a general finite-element research framework: any
conduction variant — higher order, discontinuous Galerkin,
temperature-dependent properties, T⁴ radiation — can be formulated
in UFL with automatic Jacobians and PETSc/Hypre scalability,
including MPI. The price is writing the weak form and the time loop:
there is no conduction module to "switch on".

**MOOSE** is Idaho National Laboratory's HPC multiphysics framework.
Its heat-conduction module (with contact/gap conductance, enclosure
radiation, Newton–Krylov solves and adaptivity) sits inside coupled
application codes for reactor engineering. The capability is deep,
but adopting it means C++/input-file development within a large
framework optimised for coupled programmes, not standalone conduction
studies.

**COMSOL Multiphysics** (Heat Transfer Module) has the deepest
turnkey conduction feature set in this table — surface-to-surface
and participating-media radiation, apparent-heat-capacity and sharp
interface phase change, contact resistance, automated meshing and
adaptive BDF stepping behind a mature GUI. The costs are licence
fees (base plus module, plus HPC options) and proprietary lock-in.

## Sources

- `tat`: `README.md` ("What is implemented"), `docs/theory.md`,
  `VERIFICATION.md`.
- FiPy: project documentation, NIST — meshes, terms, solver suites
  and parallel limitations (https://pages.nist.gov/fipy/en/stable/;
  current release 4.0.3 on PyPI).
- OpenFOAM: solver and user documentation for `laplacianFoam`,
  `chtMultiRegionFoam`, radiation models and mesh utilities
  (https://www.openfoam.com; https://doc.cfd.direct).
- FEniCSx: DOLFINx/UFL documentation and tutorials — variational
  formulation, Gmsh import, PETSc/Hypre solvers, MPI
  (https://fenicsproject.org; tutorial collection at
  https://jsdokken.com/fenics22-tutorial).
- MOOSE: Heat Transfer module and kernel/BC documentation —
  `HeatConduction`, `HeatConductionMaterial`, `GapHeatTransfer`,
  `ConstantViewFactorSurfaceRadiation`, `GrayLambertNeumannBC`
  (https://mooseframework.inl.gov).
- COMSOL: Heat Transfer Module product and reference documentation —
  surface-to-surface/participating radiation, phase-change material
  (apparent heat capacity) and phase-change interface
  (https://www.comsol.com/heat-transfer-module;
  https://doc.comsol.com/6.3).
