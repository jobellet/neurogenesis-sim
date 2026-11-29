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
