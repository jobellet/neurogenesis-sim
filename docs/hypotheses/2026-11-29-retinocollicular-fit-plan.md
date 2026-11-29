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
