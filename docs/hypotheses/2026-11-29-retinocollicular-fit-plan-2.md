# Fitting plan 2: measured retinal ephrin-A, reverse signalling and the knock-in dose (written 2026-11-29, before any run)

Approved by the maintainer on 2026-11-29 ("Ok") before this note was committed. It follows the dose check
({doc}`2026-11-29-retinocollicular-dose`), which found that the ki/+ collapse point is set mainly by the uncertain
EphA3 knock-in level, while the over-separation of the two maps in nasal retina is not explained by the dose.

## What changes from fitting plan 1 ({doc}`2026-11-29-retinocollicular-fit-plan`)
- **Retinal ephrin-A** (reverse signalling) now has the **measured shape** of each gene: qPCR in WT RGCs at nasal,
  central and temporal positions, mean over animals (eLife 2020;9:e59754, Figure 1 source data; manifest
  `examples/datasets/elife2020-59754-fig1.json`):
  - ephrin-A2: 1 : 0.91 : 0.77;
  - ephrin-A3: 1 : 1.08 : 0.99;
  - ephrin-A5: 1 : 0.72 : 0.50.

  The previous file had A2 flat and A5 falling about 7-fold. Assumptions: the samples sit at equal thirds of the
  retina (1/6, 1/2, 5/6). Each gene keeps the amplitude of the previous file at the nasal sample, because qPCR fold
  changes give no levels between genes.
- **The EphA3 knock-in dose** D_R (fraction of the WT EphA span; published 0.37 in Willshaw 2023, 0.41 in the
  Hjorth et al. file) becomes a fitted value, within a window of plausible error around the published values. The
  knock-in stays in 40 % of RGCs (the file's value); ki/ki has twice the ki/+ dose.
- Everything else as in fitting plan 1: the stochastic wiring model with the published parameters, the adult
  collicular outline, about 2000 RGCs and 2000 collicular cells, 10 000 steps per collicular cell.

## Fit
- **Fit set: WT and ki/ki only.** ki/+ is not run during fitting. (The dose check already looked at ki/+ results; see
  the caveat below.)
- Candidates: reverse strength alpha_R ∈ {45, 90, 180, 360} × dose D_R ∈ {0.30, 0.37, 0.45, 0.55}. The WT runs depend
  only on alpha_R. No other value is run.
- Seeds 0–1 per candidate.
- Constraint: no ki/ki pair merged (our measure, threshold 0.10) in either fitting seed, as in the data. Candidates
  that violate it are excluded. If every candidate violates it, the constraint is dropped, and that is reported.
- Objective: the mean of the WT RMSE and the ki/ki RMSE (mean over seeds); the lowest wins. Ties within 0.002 go to the
  smaller alpha_R, then to the dose closest to 0.39.

## Test
- The chosen candidate and the published-parameter model run on **new seeds 20–29**, WT, ki/ki and ki/+.
- Reported for ki/+: the collapse point (data 0.76; our measure and the two-cluster measure), the nasal gap (mean over
  injections x < 0.3; data 0.18), and the RMSE. Also reported: WT and ki/ki RMSE and ki/ki merging on the new seeds.
- **Caveat stated in advance:** the dose check showed that D_R ≈ 0.45 gives the measured collapse point with the
  published model, and the ki/ki constraint pushes the dose towards that value. A matching collapse point is
  therefore weak evidence. **The nasal gap is the real test:** nothing fitted or looked at so far brings it near the
  data together with the collapse point.
- Whatever the outcome, it is reported.
