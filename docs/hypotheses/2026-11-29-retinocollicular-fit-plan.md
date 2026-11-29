# Fitting plan: stochastic wiring with reverse signalling and the collicular outline (written 2026-11-29, before any run)

This plan fixes, before any run, which data are used to choose the model and which are kept for the prediction. It
follows the direction given by the maintainer: put every known process into one model, fit only what has no measured
value, and keep a phenotype the model never saw as the test.

## Starting point
The stochastic wiring model (`stochastic_wiring`, Tsigankov & Koulakov 2006) with the published parameters of Hjorth et
al. (2015), seeds 0–9: WT RMSE 0.103, ki/ki 0.138, ki/+ 0.146, ki/+ collapse point 0.71 (data 0.76)
({doc}`../use-cases/retinocollicular-knockin`). That run used a square colliculus and no reverse signalling.

## What is added (known processes)
- **The adult collicular outline** used by the reference (`images/SCadultmouse.png` of RetinalMap), normalised as
  there. A known geometry, not a parameter.
- **Reverse signalling**: retinal ephrin-A (A2 + A3 + A5, measured, Pfeiffenberger et al. 2006) repelled by collicular
  EphA (A3 + A4 + A7, measured, Rashid et al. 2005), energy term `alpha_R · ephrinA_retina · EphA_colliculus`. The
  gradients are measured; the strength `alpha_R` is not.

Everything else stays as published (forward 90, EphB 135, activity 0.05 / 8, b 0.11, a 0.03, competition, 10 000 steps
per collicular cell, about 2000 RGCs and 2000 collicular cells).

## Fit
- **Fit set: WT and Isl2-EphA3 ki/ki only.** The ki/+ phenotype is not run at all during fitting.
- Candidates: outline off with alpha_R 0 (the starting point, seeds 0–2 of the existing run), and outline on with
  alpha_R ∈ {0, 10, 20, 45, 90}. No other value is run.
- Seeds 0–2 per candidate.
- Objective: the mean of the WT RMSE and the ki/ki RMSE (mean over seeds). The candidate with the lowest objective is
  chosen. Ties within 0.002 go to the smaller alpha_R.

## Test
- The chosen candidate runs on **new seeds 10–19** for WT, ki/ki and **ki/+**. The starting point (published
  parameters, square, no reverse) also runs on seeds 10–19, as the comparison.
- Reported for ki/+, the prediction: the collapse point (data 0.76) and the RMSE. Also reported, against the data: the
  WT and ki/ki RMSE on the new seeds, whether any ki/ki pair merges, and the nasal gaps.
- Whatever the outcome, it is reported. If the ki/+ prediction is worse than the starting point, that is the result.

## Outcome (appended 2026-11-29, after the runs)
Plan committed in `835d360`; runs on `1914ce4`. Per-seed values: `../use-cases/retinocollicular-knockin-fit-results.json`.

**Fit** (WT and ki/ki, seeds 0–2; ki/+ not run):

| Candidate | WT RMSE | ki/ki RMSE | Objective |
|---|---:|---:|---:|
| starting point (square, alpha_R 0) | 0.103 | 0.137 | 0.120 |
| outline, alpha_R 0 | 0.098 | 0.123 | 0.111 |
| outline, alpha_R 10 | 0.094 | 0.112 | 0.103 |
| outline, alpha_R 20 | 0.089 | 0.106 | 0.098 |
| outline, alpha_R 45 | 0.077 | 0.096 | 0.087 |
| **outline, alpha_R 90 (chosen)** | **0.052** | **0.087** | **0.070** |

The chosen value is the largest of the grid. Per the plan, no larger value was run, so the best alpha_R may lie
above 90. In all 3 fitting seeds, the ki/ki pair at the most temporal injection (0.92) merges; the objective did not
include this.

**Test** (new seeds 10–19, all phenotypes):

| | WT RMSE | ki/ki RMSE | ki/ki pairs merged (data: none) | ki/+ RMSE | ki/+ collapse point (data 0.76) | ki/+ nasal gap (data 0.18) |
|---|---:|---:|---|---:|---|---:|
| starting point | 0.103 ± 0.001 | 0.137 ± 0.004 | at 0.92 in 2 of 10 seeds | 0.147 ± 0.002 | 0.71 (10 of 10) | 0.46 |
| chosen | 0.052 ± 0.001 | 0.087 ± 0.004 | at 0.92 in 10 of 10 seeds | **0.102 ± 0.003** | **0.60 (10 of 10)** | 0.33 |

- The fit carries over to new seeds: WT and ki/ki errors on seeds 10–19 equal those of the fit.
- **On the held-out ki/+ phenotype, the error falls** from 0.147 to 0.102, and the nasal gap comes closer to the data
  (0.46 → 0.33; data 0.18).
- **But the predicted collapse point moves away from the data:** 0.60 instead of 0.71 (data 0.76). By the planned
  measure, the ki/+ prediction of the collapse point is worse than the starting point's.
- The ki/ki maps now merge at the most temporal injection in every seed (data: never).
- Both discrepancies lie in temporal retina, at the anterior colliculus. There, in ki/ki, the measured Isl2− TZ stays
  at 0.40 while the model's falls to 0.10: the Isl2+ axons that occupy the anterior colliculus do not push the Isl2−
  axons back as they do in the mouse. Reverse signalling and the outline narrow the knock-in gaps everywhere, which
  brings the merge earlier; something that keeps the two populations apart at the anterior edge is still missing.
  This is an interpretation, not tested.
