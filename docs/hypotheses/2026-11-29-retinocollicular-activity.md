# Hypothesis note: activity-dependent refinement in the retinocollicular knock-in comparison (written 2026-11-29, before any knock-in run)

This note is written before the refinement is run on any knock-in phenotype, and before the broad-projection baseline
is run on any phenotype with seeds 0–9. Its predictions are hypotheses about **this simulation**, not claims about
biology. The outcome is appended below, dated, after the runs.

## Question
With measured gradients, relative matching and reverse signalling (w = 1), the Isl2-EphA3 ki/+ maps still merge only
at the last injection (0.96; data 0.76): {doc}`2026-11-29-retinocollicular-reverse`. In the knock-in retina, Isl2+
and Isl2− RGCs are intermingled, so neighbours of both kinds fire together during retinal waves. If their axons'
arbors overlap in the colliculus, correlation-based refinement can pull their terminals together where the chemical
separation is small (Koulakov & Tsigankov 2004, BMC Neurosci; the one model of Hjorth et al. 2015 that accounted for
the collapse point combines chemical and activity terms). Does the toolbox's activity refinement do this?

## Pilot (WT only, seeds 100–102; not reported as results)
Settings were chosen so that refinement keeps the WT map and narrows arbors, looking at WT only. Every configuration
tried, all with an initial projection σ 0.08, p0 0.12, then scaling (target 1500) and pruning (threshold 150):
1. 8 global waves, speed 0.01 per tick, 150 ticks: arbor SD 0.070 → 0.065, WT RMSE 0.030–0.034 → 0.033–0.035.
2. 8 global waves, speed 0.003, 400 ticks: SD → 0.062–0.063.
3. 16 global waves, speed 0.003, 400 ticks: SD → 0.059–0.061, WT RMSE up to 0.042.
4. 16 global waves, speed 0.0015, 750 ticks: SD → 0.065.
5. Local wave domains (new `waves.radius`, Feller et al. 1997, Neuron): radius 0.15 or 0.25, 40 or 80 waves:
   SD → 0.066–0.068, WT RMSE 0.028–0.033.
6. As 5 (radius 0.15, 40 waves, speed 0.003, 80 ticks) plus `competitive_elimination` after each wave (fraction
   0.5, delta 100 weight units; a first try with delta 0.3 was truncated to 0 and was a no-op): SD → 0.058–0.059,
   WT RMSE 0.030–0.034 → 0.028–0.032. **Chosen** (`REFINE` in `examples/retinocollicular_knockin.py`).
Also found: `refine_by_activity` changes the tissue in place; `competitive_elimination`'s `delta` is in weight units
(docs clarified). The cells get a refractory period of 5 ticks (one spike per passing front).

## Variant
`python examples/retinocollicular_knockin.py --data <dir> --seeds 10 --reverse-weight 1 --refine activity`: grow with
σ 0.08, p0 0.12 (relative matching, reverse w = 1), then 40 local waves with STDP and competitive elimination,
scaling and pruning; TZs weighted by |weight|. Baseline: the same with `--refine baseline` (the broad projection, no
refinement, same weighted measure). Same seeds 0–9, strip, MERGE (0.10) and metrics as before.

Reasoning: refinement can only pull together terminals whose arbors overlap. After the broad growth an arbor has SD
about 0.07, so two populations' arbors overlap substantially when their centres are closer than about 0.15. In the
narrow (σ 0.03) runs at w = 1, the ki/+ gap is 0.27–0.30 for x ≤ 0.76, 0.24–0.25 at 0.80–0.81, 0.15 at 0.90 and 0.09
at 0.96; the ki/ki gaps are 0.40–0.54 everywhere.

## Predictions (hypotheses, in this simulation)
- A1 (WT kept): the refined WT RMSE is within 0.01 of the baseline WT RMSE in the mean, and the WT arbor SD is lower
  than the baseline's in every seed.
- A2 (ki/ki stays duplicated): no ki/ki injection has a merged pair in the mean over seeds, and the mean ki/ki nasal
  gap (x < 0.3) changes by less than 0.05 against the baseline.
- A3 (temporal ki/+ pull): the mean ki/+ gap over injections x ≥ 0.76 is smaller after refinement than in the
  baseline, in at least 8 of 10 seeds.
- A4 (collapse point moves, not far enough): the ki/+ collapse point (mean over the seeds that have one) is earlier
  than 0.96 and later than 0.80, i.e. it moves towards the data (0.76) without reaching it.

## Seeds and reporting
Seeds 0–9, baseline and refined, on one commit; mean ± SD per phenotype, paired differences per seed. Each prediction is
reported as held / not held, whatever the outcome. The pilot seeds 100–102 are not used.

## Outcome (appended 2026-11-29, after the runs)
Commit `911be09` (code and this note together, committed before any knock-in or seed 0–9 run); seeds 0–9, reverse
w = 1, baseline (`--refine baseline`) and refined (`--refine activity`); table in
{doc}`../use-cases/retinocollicular-knockin`. Gap = model Isl2− TZ minus Isl2+ TZ.
- A1: **held.** WT RMSE 0.029 ± 0.003 refined against 0.032 ± 0.001 baseline (−0.003); arbor SD 0.058 against 0.070,
  lower in 10 of 10 seeds.
- A2: **held.** No ki/ki injection has a merged pair; the nasal gap changes by +0.020 (0.470 → 0.490).
- A3: **not held.** The ki/+ gap over x ≥ 0.76 is 0.173 ± 0.008 refined against 0.174 ± 0.006 baseline, smaller in only
  6 of 10 seeds.
- A4: **held only formally.** The mean collapse point is 0.954 (between 0.80 and 0.96), but only because one seed
  merges from 0.90; the other 9 merge only at 0.96, as in the baseline. Read in substance, the collapse point does not
  move.
- Not predicted: refinement widens the ki/ki gap slightly (+0.02 nasally) and lowers the ki/+ RMSE in 9 of 10 seeds
  (0.090 → 0.087), through the nasal gap, not the temporal one.

In this simulation, correlated activity of neighbouring RGCs, with these refinement settings, sharpens each axon's
arbor around its own chemical target but does not pull Isl2+ and Isl2− terminals of the same retinal position
together. The temporal baseline gap (about 0.17) is 2–3 arbor SDs, and competitive elimination keeps the inputs that
are most coactive with each target, which are the axon's own neighbours in the same population.
