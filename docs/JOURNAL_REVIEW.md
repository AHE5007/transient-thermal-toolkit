# Journal-fit review: *Numerical Heat Transfer* A/B and *Heat Transfer Engineering*

Fresh review, 2026-12-26, against project v0.3.3 (`main` @ `81cbfda`).
Companion to `docs/PUBLICATION.md` (IJHMT / JOSS / SoftwareX paths and the
recommended DOI → JOSS → journal sequence, which this review extends).
Journal criteria below are taken from the publishers' own pages, accessed
2026-12-26 (URLs in §7). Effort scale: **S** ≤ ~1 week, **M** ~2–4 weeks,
**L** ~1–3 months, assuming one author working part-time alongside normal
duties.

## 1. Verdict in one page

| Journal | Fit today | Fit after the P0 work in §5 | Decisive condition |
|---|---|---|---|
| *Numerical Heat Transfer, Part A: Applications* | Moderate | **Good — recommended primary journal target** | A flagship application study with engineering conclusions, a *predictive* experimental validation, and a measured head-to-head against an established code (FiPy). |
| *Numerical Heat Transfer, Part B: Fundamentals* | Low–moderate | Moderate, conditional | A methodological contribution that is *analysed*, not just implemented: order/consistency argument for the non-uniform-grid face-conductance scheme, interface (mortar) treatment, and evidence/analysis for the adaptive-stepping indicator. |
| *Heat Transfer Engineering* | Low | Low–moderate, only as a case study | Reframed as an engineering case study / technology-development paper with worked examples and design guidance. The software itself is not the subject HTE's readership buys. |

Recommended sequence (revises `PUBLICATION.md` only by adding the journal
choice): **Zenodo DOI → JOSS software paper → NHT-A applications paper**
(with NHT-B substituted only if the §5 P1 theory work is done, and HTE
considered later as a practice-oriented spin-off of the application study,
not as the main event). IJHMT remains the highest-prestige/highest-bar
alternative assessed in `PUBLICATION.md`; on the current asset mix NHT-A is
the more reachable journal home because its stated scope explicitly
welcomes "adaptations of moderate extensions of available methods" and
experimental results supporting the numerics — i.e. it does not demand a
new discretisation, but it does demand results.

> **Implementation status (2026-12-26).** The P0 additions A1-A3 are
> implemented: second experimental validation (VERIFICATION.md 6.11),
> measured FiPy head-to-head (6.12), parametric cold-plate study
> (6.13) — each with guard tests (suite now 675 passed, 1 skipped).
> A4 (Zenodo DOI) is prepared and awaiting the account-side webhook
> plus release publication; see the A4 note in section 5.1.
> This branch is released as v0.3.4 (the earlier v0.3.3 draft
> release was superseded before publication).
> External assessment of the v0.3.4 archive (2026-12-26) triaged:
> done -- public `tat.gci` exposure, CONTRIBUTING/issue templates,
> review-document consolidation, interface+contact benchmark
> (6.14), cold-plate uncertainty budget (6.13 table). Deferred --
> a further independent-property dataset (search exhausted; 6.11
> already avoids fitting), the 2-D FiPy extension, an NHT-B theory
> section, and an adaptive-indicator effectivity study against
> step doubling.

## 2. What each journal actually wants (publisher-stated)

### 2.1 *Numerical Heat Transfer, Part A: Applications* (Taylor & Francis)

- Scope: "numerically-based, results-oriented papers highlighting problems
  in heat transfer, mass transfer, and fluid flow. Underlying numerical
  solutions may be based either on available methodologies or on adaptations
  of moderate extensions of available methods. Experimental results which
  support the numerical solutions are also acceptable."
- Article types: Research Article; **Methods** (2,500–4,000 words, structured
  200-word abstract, 3–6 keywords, author-contributions statement, and
  "adequate and appropriate validation" explicitly required); Review
  (invited/approved in advance); Rapid Communication.
- Research Articles: unstructured 200-word abstract; format-free initial
  submission (any scholarly layout; journal reference style applied
  post-acceptance); single-anonymous review by two referees.
- Reported metrics (2025, publisher page): Impact Factor 3.8, JCR Q2,
  CiteScore 5.8; 24 issues/year; average submission-to-first-decision
  **399 days** — plan timelines on the order of a year-plus, and confirm
  the submission portal is accepting manuscripts at the time you submit
  (cached pages have shown a temporary-closure notice; the live
  instructions page currently shows open submissions).

### 2.2 *Numerical Heat Transfer, Part B: Fundamentals* (Taylor & Francis)

- Scope: "all aspects of numerical methodology for the solution of problems
  in heat and mass transfer, fluid flow, and related transport phenomena…
  welcomes contributions that develop, analyze, validate or apply numerical
  methods, algorithms and computational frameworks", including modelling of
  complex phenomena and experimental results that support methodological
  development. On paper this is the most software-friendly scope of the
  three — but "develop or analyze" is the operative phrase: a framework
  paper must still articulate what is methodologically new.
- Article types: Research Article; Methods; Review; **Brief Report**
  (short communication — a possible low-risk entry route).
- The guidelines carry an explicit **Data Sharing Policy** section:
  expect a data/code availability statement backed by a repository record
  (the pending Zenodo DOI matters here first-hand).
- Reported metrics (2025): Impact Factor 3.7, JCR Q2, CiteScore 5.5;
  monthly (12 issues/year); average submission-to-first-decision 73 days.

### 2.3 *Heat Transfer Engineering* (Taylor & Francis)

- Scope: "key advances in the field of heat transfer for the practicing
  engineer"; publishes analytical, numerical and experimental articles "of
  lasting interest", including engineering case studies, equipment/practice
  developments and reviews of fundamentals. Readership is practising
  engineers first. A code announcement has no natural home here; a solved
  engineering problem does.
- House style is unusually prescriptive and still listed verbatim:
  title of 10–12 words, no abbreviations; abstract 100–200 words, one
  paragraph, **no equations, symbols, abbreviations or reference numbers**;
  descriptive *unnumbered* headings; a separate **Nomenclature** section
  after the Conclusions (alphabetical, Greek after Latin, subscripts/
  superscripts last, metric or dual units); worked examples encouraged;
  Conclusions must address significance, limitations, advantages,
  applications and further work; IEEE-style numbered references; manuscript
  in Word, double-spaced, numbered pages.
- Reported metrics (2025): Impact Factor 1.9, CiteScore 3.5; 22 issues/year;
  average submission-to-first-decision **2 days** (publisher-reported),
  i.e. editorial-board triage is fast and decisive — scope fit must be
  obvious from the title page, abstract and cover letter, or the paper
  dies before review.

Common to all three (Taylor & Francis): format-free first submission;
CRediT author contributions and declaration-of-interest statements;
image alt-text descriptions are now generated for published figures
(authors may supply their own); hybrid journal — subscription route has no
APC, Open Select OA is optional for a fee.

## 3. Current assets (fresh inventory, v0.3.3)

- Code: `src/tat` ≈ 6,900 lines; tests ≈ 12,500 lines, **670 collected
  (669 passed, 1 skipped)**; 17 example scripts ≈ 5,500 lines. Ruff-clean,
  no TODO/FIXME markers. CI: Ubuntu ×4 Python versions + Windows (+ macOS
  leg) on every push.
- Discretisation/solver stack: structured-grid finite volumes (Cartesian,
  cylindrical/spherical radial), face-conductance fluxes on non-uniform
  grids, θ-family time integration with Rannacher startup, Picard and
  Picard-primed Newton with analytic Jacobian for k(T)/cp(T)/radiation,
  mortar interfaces, CG/GMRES/BiCGSTAB with optional PyAMG, adaptive
  BE–CN step-size control, built-in GCI utilities.
- Verification (VERIFICATION.md): manufactured solutions with measured
  orders incl. a 3-D Cartesian block (§6.10); NAFEMS T3/T4 with a
  three-grid GCI study (§6.1–6.3, §6.7); Heisler/Fourier analytical cases;
  adaptive-estimator analysis (§6.9); 2-D/3-D iterative scalability with
  AMG (§6.6).
- Validation: one experimental case (§6.4, mortar-sphere cooling vs
  Sammaritano et al., *J. Phys.: Conf. Ser.* 3302, 012012 (2026)):
  RMSE 0.10/0.47 °C vs a ±1.5 °C sensor tolerance. Honest caveats already
  documented: conductivities come from the original authors' inverse fit
  of the *same* experiment, and (h, T∞, t_off) were identified by least
  squares — so today this validates the *implementation* against
  measurement, not the model predictively.
- Application: one flagship-style study, the liquid-cooled electronics
  cold plate (§6.8) with sensitivity outputs — currently a verification
  subsection, not yet a paper-grade parametric/design study.
- Documented gaps (VERIFICATION §7): no Jacobian-free Newton–Krylov for
  duck-typed BCs, no enclosure radiation, no published benchmark for
  contact-resistance/graded-mesh cases, no ρ(T) (by design), structured
  grids only, and the adaptive indicator is a heuristic controller with
  no proven error bound.

## 4. Gap analysis — what editors and referees will hit

- **G1 Novelty articulation.** The discretisation and solvers are standard
  finite-volume practice (this is a strength for correctness, a question
  for novelty). `docs/COMPARISON.md` positions capabilities against FiPy
  etc., but nothing *measures* accuracy/efficiency against them on common
  problems. Both NHT editors will ask "what can this do that FiPy/OpenFOAM
  cannot, and at what cost?" — currently unanswered with data.
- **G2 Predictive validation missing.** §6.4 is real experimental
  comparison but with fitted boundary quantities and same-experiment
  properties (acknowledged in §6.4). NHT-A accepts experimental support —
  but referees will distinguish implementation checks from predictive
  validation, and HTE will want the latter almost by definition.
- **G3 Application thinness.** The cold-plate study (§6.8) is a single
  configuration family with synthetic boundary conditions and no
  experimental anchor. For NHT-A ("results-oriented") and HTE (practising
  engineers) the application *is* the paper; today it is one subsection
  of a verification document.
- **G4 Theory depth (NHT-B-specific).** Convergence evidence is empirical
  (MMS) and strong, but there is no consistency/order argument for the
  non-uniform face-conductance scheme, no stability/maximum-principle
  discussion, and the adaptive indicator's lack of a proven bound is on
  record (§7). A Fundamentals referee will ask for at least the first two.
- **G5 No end-to-end uncertainty budget for the application.** Grid GCI
  exists for NAFEMS T4; the application case has no combined
  grid + time-step + iterative-tolerance + property-uncertainty budget.
  Heat-transfer referees increasingly expect exactly this table.
- **G6 Geometry/physics realism limits.** Structured grids only; one BC
  per face (the mortar fit's effective h absorbs radiation, §6.4); no
  enclosure radiation. Acceptable if scoped honestly — fatal if the
  application paper overclaims.
- **G7 Submission mechanics.** CITATION.cff still carries the placeholder
  Zenodo DOI; NHT-B's data policy and both NHTs' reproducibility
  expectations need the minted DOI first. Also note NHT-A's reported
  399-day mean first decision — a scheduling fact, not a quality signal.

## 5. Recommendations

### 5.1 Add

| # | Item | Pri | Effort | For |
|---|---|---|---|---|
| A1 | **Second experimental validation with independently measured properties** (no fitted boundary quantities, or only the sensor tolerance as slack). Ideal: a transient case with published k, ρ, cₚ measured independently of the temperature histories used for comparison. | P0 | L | A, B, HTE |
| A2 | **Flagship application study**: upgrade §6.8 into a parametric cold-plate transient study — duty-cycle transients, correlation-based h (e.g. Gnielinski/Dittus–Boelter) instead of a fitted constant, property-uncertainty ± bands, and explicit design conclusions (what to size, what dominates, what to ignore). Ship as one script regenerating every paper figure/table, smoke-tested like the other examples. | P0 | L | A (HTE spin-off) |
| A3 | **Measured head-to-head vs FiPy** on 2–3 shared problems (linear transient; k(T) + radiation nonlinear): error vs DOF and wall-time, same hardware, scripts in-repo. This converts `COMPARISON.md` from a capability table into evidence and directly answers G1. | P0 | M | A, B |
| A4 | **Zenodo DOI + v0.3.3 release** (user action, already sequenced): mint first, paste concept DOI into CITATION.cff/README. Blocks clean data-availability statements everywhere. | P0 | S | all |
| A5 | **Theory subsection** (only on the NHT-B track): truncation/consistency argument for face conductances on non-uniform grids incl. variable-k face evaluation; mortar-interface conservation/order statement; discrete maximum principle behaviour of the θ scheme; honest status of the adaptive indicator. | P1 | M–L | B |
| A6 | **Uncertainty budget table** for the application case: grid GCI + time GCI + solver tolerance + property sensitivity, Celik/Roache style, using the existing `gci` utilities. | P1 | M | A, HTE |
| A7 | **Paper-grade performance figure**: 2-D/3-D strong-scaling (data exist, §6.6) distilled to one figure + cost-per-solve table. | P1 | S–M | A, B |
| A8 | Graphical abstract + author-supplied alt text for figures. | P2 | S | all |

### 5.2 Improve

- **§6.4 presentation** (S–M): plot residual histories with the ±1.5 °C
  sensor band and digitisation-rounding band shaded — the table of RMSEs
  undersells a good agreement and hides the "unstructured residuals"
  argument the text already makes.
- **Cold-plate boundary realism** (M): correlation-based convection
  (Robin BC already exists in `boundary_conditions.py`) with a stated
  correlation validity range, replacing any fitted/effective h in the
  application narrative; keep the fitted-h mortar case clearly labelled
  as implementation validation.
- **Novelty wording** (S): decide, in one paragraph, what the "moderate
  extension" is (candidate claims: robust transient handling of
  temperature-dependent properties + radiation with an analytic Jacobian;
  conservative mortar coupling in transient mode; adaptive stepping with
  an empirically proportional BE–CN indicator) — and never sell the
  cached-assembly speed-up as a numerical-method contribution; it is
  software performance, relevant to JOSS, not to NHT novelty.
- **Cover letters** (S): one paragraph each, mirroring the journal's own
  scope verbs ("results-oriented… experimental support" for A;
  "methods, algorithms and computational frameworks… validate" for B;
  "case study… worked examples… design guidance" for HTE).

### 5.3 Modify

- **Paper architecture**: two papers, not one — JOSS for the software
  (cite it in the journal paper), journal article for new results
  (A2/A1/A3). Trying to make one manuscript be both is the desk-rejection
  pattern `PUBLICATION.md` already warned about for IJHMT.
- **Expose `tat.gci` publicly** (S): the GCI utilities are currently not
  re-exported from `tat/__init__.py`; the journal Methods section will
  cite the procedure — make it importable (`from tat import gci`-style
  access is enough) or document why it is internal.
- **Supplementary packaging** (S): curate a versioned supplementary
  archive (paper scripts + input data + pinned environment) instead of
  pointing referees at the whole development repo with its generated
  `results/` churn.
- **PUBLICATION.md sequence** (S): insert NHT-A as the primary journal
  track after JOSS, with NHT-B conditional on A5 and HTE as spin-off.

### 5.4 Remove / avoid

- **Do not submit a software announcement to any of the three journals.**
  At HTE it will not survive the 2-day triage; at NHT-A/B it invites
  "this is a JOSS paper" reviews. The code paper and the results paper
  are separate submissions with separate claims.
- **Repo-root planning PDFs** (`journal_readiness_evaluation_full.pdf`,
  `paper_outline_6_sections.pdf`): fold anything still wanted into this
  review/`PUBLICATION.md`, then move them under `docs/` or remove them —
  root clutter undermines the "polished project" first impression.
  (`REVIEW.md` stays: it self-documents as a historical record.)
- Nothing in the code should be removed for journal reasons. In
  particular, **do not shrink the test/verification suite** to make the
  project look leaner — its depth is the differentiator referees will
  notice, and JOSS review rewards it explicitly.

## 6. Suggested NHT-A paper architecture (primary track)

1. Introduction — transient conduction with temperature-dependent
   properties, stiff boundary transients and material interfaces; why
   production codes are awkward for small parametric studies.
2. Numerical method — face-conductance FV on non-uniform structured
   grids; θ-integration with Rannacher startup; Picard-primed Newton with
   analytic Jacobian; mortar interfaces; Krylov + AMG solvers; adaptive
   BE–CN stepping. (Software cited to the JOSS paper; this section is
   about the *method*, not the API.)
3. Verification — MMS order table (incl. 3-D), NAFEMS T4 GCI.
4. Validation — mortar spheres with uncertainty bands (implementation
   validation, labelled as such) + new independent-property dataset (A1).
5. Application — cold-plate transient parametric study with design
   conclusions (A2) and uncertainty budget (A6).
6. Performance & comparison — scaling figure (A7) + FiPy head-to-head (A3).
7. Limitations — §7 items, scoped honestly (structured grids, one BC per
   face, heuristic adaptivity, no enclosure radiation, no ρ(T)).
8. Conclusions — engineering takeaways first, code second.

Figure/table budget: ~8–10 figures (residual-with-bands, order plots,
application transients ×2, sensitivity, scaling, head-to-head), 4–6 tables
(properties, uncertainty budget, fits vs measurements, timings).
Format-free submission means this can be drafted in the group's normal
format and restyled after acceptance if invited to revise.

## 7. Sources (accessed 2026-12-26)

- NHT-A journal page and metrics:
  https://www.tandfonline.com/journals/unht20 ,
  https://www.tandfonline.com/journals/unht20/about-this-journal
- NHT-A instructions for authors:
  https://www.tandfonline.com/action/authorSubmission?journalCode=unht20&show=instructionsForAuthors
- NHT-B journal page and metrics:
  https://www.tandfonline.com/journals/unhb20 ,
  https://www.tandfonline.com/journals/unhb20/about-this-journal
- NHT-B instructions for authors:
  https://www.tandfonline.com/action/authorSubmission?journalCode=unhb20&show=instructionsForAuthors
- HTE journal page and metrics:
  https://www.tandfonline.com/journals/uhte20 ,
  https://www.tandfonline.com/journals/uhte20/about-this-journal
- HTE instructions for authors:
  https://www.tandfonline.com/action/authorSubmission?journalCode=uhte20&show=instructionsForAuthors
