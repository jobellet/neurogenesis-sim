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

## Outcome (appended 2026-11-30, after the runs)
Plan committed in `8aa5b93`; runs on `8aa5b93`. Per-seed values: `../use-cases/retinocollicular-knockin-fit2-results.json`.

**Fit** (WT and ki/ki, seeds 0–1; ki/+ not run). ki/ki RMSE for D_R 0.30 / 0.37 / 0.45 / 0.55, and the number of
fitting seeds in which a ki/ki pair merged:

| alpha_R | WT RMSE | ki/ki RMSE | ki/ki seeds merged (of 2) |
|---:|---:|---|---|
| 45 | 0.078 | 0.113 / 0.101 / 0.100 / 0.109 | 2 / 2 / 2 / 2 |
| 90 | 0.053 | 0.105 / 0.092 / 0.085 / 0.091 | 2 / 2 / 2 / 2 |
| 180 | 0.042 | 0.091 / 0.075 / 0.061 / 0.058 | 2 / 2 / 2 / 2 |
| 360 | 0.168 | 0.155 / 0.139 / 0.123 / 0.107 | 1 / 0 / 0 / 0 |

- Only alpha_R 360 with D_R 0.37, 0.45 or 0.55 meets the constraint, so the constraint was kept. **Chosen: alpha_R
  360, D_R 0.55** (objective 0.137). Both values are at the edge of the grid; per the plan, no larger value was run.
- The constraint costs most of the fit: the best unconstrained candidate (alpha_R 180, D_R 0.55, objective 0.050) is
  excluded because its ki/ki pair at the most temporal injection (0.92) merges in both seeds. At alpha_R 360 the WT
  map is worse than with the published parameters (0.168 against 0.103).

**Test** (new seeds 20–29, all phenotypes):

| | WT RMSE | ki/ki RMSE | ki/ki pairs merged (data: none) | ki/+ RMSE | ki/+ collapse point, our measure (data 0.76) | ki/+ nasal gap (data 0.18) |
|---|---:|---:|---|---:|---|---:|
| published parameters | 0.103 ± 0.001 | 0.135 ± 0.005 | at 0.92 in 4 of 10 seeds | 0.146 ± 0.003 | 0.71 (10 of 10) | 0.45 ± 0.01 |
| chosen | 0.166 ± 0.002 | 0.111 ± 0.003 | none | 0.187 ± 0.002 | 0.90 (9 of 10; median 0.90, range 0.81–0.96) | **0.20 ± 0.01** |

- **The nasal gap, the test named in advance, matches the data** (0.20 against 0.18), for the first time in this
  series. It does so together with ki/ki maps that never merge.
- **But the collapse point comes too late** (0.90 against 0.76), the ki/+ RMSE is the worst of the series (0.187), and
  the WT map is worse than with the published parameters. The chosen model fits the knock-in gaps by distorting the
  whole map; it is not a better model of the mouse.
- The two-cluster measure of Hjorth et al. gives no usable collapse point for the chosen model: its per-strip flags
  alternate between one and two maps from about 0.45 to the temporal edge, and its first single-map strip falls
  anywhere from 0.01 to 0.71 between seeds. That measure assumes bell-shaped TZs, which the distorted map does not
  have. For the published model it gives 0.71–0.73 in 9 of 10 seeds, as before.
- Reading: no setting of reverse strength and knock-in dose in this grid gets the WT map, the ki/ki separation, the
  ki/+ collapse point and the nasal gap right together. The trade-off sits at the anterior colliculus, as in fitting
  plan 1: keeping ki/ki apart there needs a reverse term so strong that it bends the WT map. This supports the
  interpretation that a process is missing, not a value. This is an interpretation, not tested.
