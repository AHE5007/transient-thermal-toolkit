# Publication paths for this project

> **Status (2026-12-26).** The P0 additions identified since this note
> was written are implemented in v0.3.4 (VERIFICATION.md sections
> 6.11-6.13) plus the interface benchmark (6.14). What remains is
> account-side: the Zenodo DOI (a draft v0.3.4 release is prepared)
> and the manuscript itself. The venue analysis below is unchanged.


Assessment of where this toolkit can be published, written in
December 2026 against the current state of the code (v0.3.2 plus the
unreleased P1/P2 work). Item 6 of the journal-readiness evaluation —
the *International Journal of Heat and Mass Transfer* (IJHMT) route —
gets the detailed treatment; the software journals are the
alternatives it must be weighed against.

## The IJHMT path

IJHMT's aims and scope describe the journal as "the vehicle for the
exchange of basic ideas in heat and mass transfer", covering
theoretical, computational and experimental research "with an
emphasis on contributions which increase the basic understanding of
**transfer processes** and their application to engineering problems"
(Elsevier ScienceDirect, aims and scope, accessed December 2026).

That emphasis is the whole ballgame. IJHMT does publish computational
papers, but a submission whose contribution is "we built a code and
verified it" is liable to desk rejection or a transfer suggestion —
the same publisher runs *SoftwareX* precisely for that article type.
An IJHMT-viable framing exists for this project, but it must be a
**numerical-methods paper with physical results**, not a software
announcement. The candidate technical contributions, all already
quantified in `VERIFICATION.md` / `docs/theory.md`, are:

1. **Coordinate-integrated curvilinear conductances.** Steady radial
   profiles are exact to machine precision on cylindrical/spherical/
   axisymmetric grids (logarithmic resistance), and the axisymmetric
   area bug class (missing axial width, `1/dz` errors) is documented
   with regression tests (VERIFICATION.md §8).
2. **Face-position flux splitting on graded meshes.** The split at
   the actual face position (not half-way) restores second order with
   `k_p != k_n`, including every `k(T)` problem on a graded mesh —
   a first-order defect quantified before the fix.
3. **Picard-primed Newton with an analytic Jacobian**, including the
   implicit radiation surface balance: solving for the face
   temperature first makes the fixed point satisfy the exact
   Stefan-Boltzmann balance instead of the first-order-accurate
   cell-centre linearisation.
4. **The BE-CN adaptive indicator analysis** (§6.9): the cheaper
   backward-Euler error estimate is conservative for the accepted
   Crank-Nicolson value on resolved spectra and empirically
   proportional in `rtol` — a usable, honest characterisation of a
   cheap step-size controller.
5. **Verification breadth as a result in itself**: manufactured
   solutions across Cartesian (2-D and 3-D), graded, axisymmetric,
   cylindrical and spherical geometries; NAFEMS T3/T4; an
   experimental mortar-sphere validation; AMG scalability to 40^3
   with mesh-independent iteration counts (§6.6).

### IJHMT requirements mapped to current assets

| Requirement (Guide for Authors) | Status |
|---|---|
| Novelty vs literature | `docs/COMPARISON.md` (FiPy/OpenFOAM/FEniCSx/MOOSE/COMSOL) is the raw material; needs compressing into an introduction + one table |
| Verification & validation | Strong: MMS suite, NAFEMS, mortar experiment, GCI studies, §6.10 3-D cube |
| Physical results / discussion | **Thinnest point.** The cold-plate case (§6.8) is the only application study and reads as a worked example. IJHMT reviewers will likely ask for a flagship application problem with physical insight, not only convergence tables |
| Experimental comparison | Mortar spheres only, with the air-side history identified rather than measured jointly — honest but single-dataset |
| Highlights (3-5), graphical abstract, keywords | Not yet drafted; cheap to produce from the contributions above |
| CRediT authorship, competing interests, funding | Author-side declarations; no content exists yet |
| Research data & code availability | GitHub + Zenodo DOI **pending** (see README "Archiving releases on Zenodo"). Elsevier expects a code/data availability statement with a DOI |
| Generative-AI declaration | Elsevier requires declaring AI-assisted technologies used in manuscript preparation. This codebase and its docs were developed with AI assistance and that must be disclosed in any submission; the journal then decides admissibility |
| Length/format | Regular IJHMT articles run ~12-15 journal pages; VERIFICATION.md + theory.md + guide material must compress by roughly an order of magnitude, tables selected over completeness |

### Risks specific to IJHMT

- **Desk rejection / transfer.** A "code + verification" framing is
  SoftwareX/JOSS material in the editors' eyes. The transfer path
  inside Elsevier's submission system softens this: an IJHMT
  submission can be redirected to SoftwareX without restarting.
- **Novelty bar.** Contributions 1-3 above are discretisation-
  correctness results (important, quantified, but incremental in a
  mature field). The paper stands or falls on presenting them as
  transferable understanding ("why two-point fluxes on curvilinear
  and graded meshes must be integrated/split this way, with the
  error costs of the common alternatives") plus a substantive
  application result.
- **Timeline.** IJHMT review is measured in months (often two
  rounds). The software journals are faster and their review
  criteria match what already exists.

## The alternatives

- **Journal of Open Source Software (JOSS).** The natural fit.
  Review criteria are exactly the assets already built: open repo
  (MIT), documentation, a test suite (660 tests, CI across
  Python 3.10-3.13 and three OSes), statement of need, target
  audience. Outstanding: the Zenodo DOI (JOSS papers cite the
  archived version), and a short `paper.md` (the COMPARISON.md
  positioning largely writes it). Review is open and comparatively
  fast.
- **SoftwareX (Elsevier).** The same publisher's software journal:
  structured article type (problem, solution, architecture,
  functionality), code DOI expected. Good fallback if an IJHMT
  submission is transferred, and a perfectly respectable home on
  its own.
- **IJHMT (this item).** Highest field prestige of the three, and
  the only one that wants a research contribution rather than a
  software contribution. Viable only with the methods framing
  above plus a strengthened application study.

## Numerical Heat Transfer and Heat Transfer Engineering

A fresh fit-check for Taylor & Francis's *Numerical Heat Transfer* Parts A/B
and *Heat Transfer Engineering* is in `docs/JOURNAL_REVIEW.md`. Headline:
NHT-A (Applications) is the most reachable journal home for this asset mix
after JOSS — its scope accepts moderate extensions of existing methods with
experimental support — provided the application study is strengthened and a
predictive (independent-property) validation is added. NHT-B needs a theory
upgrade first; HTE only as an engineering case-study spin-off.

## Recommended sequence

1. **Mint the DOI first** (Zenodo webhook + GitHub release; see
   README). Every path needs it.
2. **JOSS submission** — banks the software paper and the citation
   quickly, and the open review doubles as external QA.
3. **IJHMT methods + application paper** only if the application
   side is strengthened (a flagship transient problem with
   physical discussion, ideally a second experimental or
   literature dataset beyond the mortar spheres). The JOSS paper
   is then cited as the software reference; the IJHMT paper must
   add substantive new results, not re-announce the code.

Attempting IJHMT *instead of* the software journals, with the
current asset mix, is the highest-risk ordering: the verification
suite is already oversized for JOSS/SoftwareX review and merely
necessary — not sufficient — for IJHMT.
