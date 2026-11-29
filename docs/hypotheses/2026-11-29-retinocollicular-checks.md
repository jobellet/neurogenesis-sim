# Check plan: measurement method and sensitivity to measured values (written 2026-11-29, before the runs)

Exploratory checks, asked for by the maintainer after the fitted model predicted the ki/+ collapse point too early
({doc}`2026-11-29-retinocollicular-fit-plan`). They ask whether the mismatch comes from how the collapse point is
measured, or from uncertainty in the measured gradients. **No parameter is chosen from these runs**, and the ki/+
results seen here cannot be used for a later fit.

## Check 1: how the collapse point is measured
- Our measure: the mean collicular target of Isl2+ and Isl2− RGCs in a strip around each measured injection position,
  two TZs counted as one when closer than 0.10 of the colliculus.
  1. Threshold sensitivity, on the results already computed (no new runs): thresholds 0.05, 0.10, 0.15, 0.20.
  2. The method of Hjorth et al. (2015, `locateCollapsePoint`): 50 strips across the retina, two clusters of
     collicular targets per strip, regardless of the Isl2 labels; two maps when the means differ by more than
     1.5 × (SD1 + SD2) and the smaller cluster holds over 5 % of the larger. Implemented as `two_maps_collapse`, with
     an exact deterministic two-means split instead of random k-means.
- Runs: the published-parameter model and the fitted model (outline, reverse 90), seeds 10–12, WT, ki/ki, ki/+.
- Note: the measured collapse point (0.76) comes from injections, i.e. labels and TZs as in our measure, not from the
  method of Hjorth et al.; comparing that method's value with 0.76 is therefore approximate.

## Check 2: sensitivity to uncertain measured values
On the **published-parameter model** (no fitted parameter), seeds 10–11, each value changed alone:
- EphA3 knock-in level × 0.7 and × 1.3 (ki/ki, ki/+);
- steepness (decay rate C2) of the retinal EphA gradients × 0.8 and × 1.2 (WT, ki/ki, ki/+);
- steepness of the collicular ephrin-A gradients × 0.8 and × 1.2 (WT, ki/ki, ki/+).

These ranges are a judgement of plausible error for values that are mRNA levels, partly read from drawings; they
are not measured error bars. Reported: the collapse point (both measures), ki/ki merging, nasal gaps and RMSE for each
variant.

Reading: if a change within these ranges moves the collapse point by more than the gap between model and data (about
0.05–0.15), the data are not precise enough to decide between models on the collapse point alone.

## Outcome (appended 2026-11-29, after the runs)
Runs on `dbe5c48`; per-seed values in `../use-cases/retinocollicular-knockin-checks-results.json`.

**Check 1a, threshold** (existing results, seeds 10–19): the published model's ki/+ collapse point is 0.71 at every
threshold from 0.05 to 0.20: its maps join abruptly, as in the data. The fitted model's moves from 0.69 (0.05) to
0.54 (0.20): its maps narrow gradually. In the data, pairs still counted as two TZs are as close as 0.14–0.17, so
thresholds of 0.15 or more would contradict the data's own classification.

**Check 1b, the label-free measure of Hjorth et al.** (seeds 10–12):

| Model | ki/+ collapse, our measure | ki/+ collapse, two-cluster measure | ki/ki, two-cluster measure |
|---|---|---|---|
| published parameters | 0.71 (3 of 3) | 0.71–0.73 | two maps up to 0.95–0.97 |
| fitted (outline, reverse 90) | 0.60 (3 of 3) | 0.57–0.63 | two maps up to 0.83–0.85 |

The two measures agree within about 0.03. The mismatch with the data is not an artefact of our measure.

**Check 2, sensitivity of the published model** (seeds 10–11):

| Change | ki/+ collapse (our / two-cluster) | ki/ki pairs merged (data: none) | WT RMSE |
|---|---|---|---|
| none | 0.71 / 0.71–0.73 | at 0.92 in 2 of 3 seeds | 0.103 |
| EphA3 knock-in × 0.7 | 0.60 / 0.59 | at 0.92 in 2 of 2 | – |
| EphA3 knock-in × 1.3 | **0.78 / 0.81–0.83** | **none** | – |
| retinal EphA steepness × 0.8 | 0.71 / 0.71 | none | 0.111 |
| retinal EphA steepness × 1.2 | 0.71 / 0.73 | at 0.92 in 2 of 2 | 0.098 |
| collicular ephrin-A steepness × 0.8 | 0.71 / 0.75–0.77 | none | 0.115 |
| collicular ephrin-A steepness × 1.2 | 0.71 / 0.69 | at 0.92 in 2 of 2 | 0.093 |

- **The EphA3 knock-in level dominates.** A ±30 % change moves the ki/+ collapse point from 0.60 to 0.78 and
  decides whether ki/ki merges at its last injection. At × 1.3 the published model matches both knock-in features
  (collapse 0.78, ki/ki never merged). This is an exploratory check, not a fit.
- ±20 % in the steepness of either gradient moves the collapse point by at most about 0.06 on the two-cluster measure
  and not at all on ours, but it does decide the ki/ki merge at 0.92, which is therefore fragile.
- Reading, as planned: a plausible error in one measured value (the knock-in level, from mRNA in situ hybridisation)
  moves the collapse point by more than the model–data gap. The collapse point alone cannot decide between models
  unless that level is known more precisely. Willshaw (2023, eNeuro) argues independently that the level varies
  between animals.
