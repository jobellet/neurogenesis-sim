# Hypothesis note: reverse signalling in the retinocollicular knock-in comparison (written 2026-11-29, before any run)

This note is written before the variant is implemented in the example or run on the measured data (no pilot run). Its
predictions are hypotheses about **this simulation**, not claims about biology. The outcome is appended below, dated,
after the runs.

## Question
In {doc}`../use-cases/retinocollicular-knockin`, relative matching of retinal EphA to collicular ephrin-A (competition
c = 1) reproduces the WT map, but the two Isl2-EphA3 maps are too far apart (ki/ki gap 0.40–0.54 against 0.34–0.42
measured; ki/+ nasal gap about 0.40 against 0.14–0.27) and the ki/+ collapse point comes at 0.96 instead of 0.76.
Retinal axons also carry ephrin-A (ephrin-A5 high in nasal retina; Pfeiffenberger et al. 2006, Nat Neurosci), which is
repelled by collicular EphA (high anterior; Rashid et al. 2005, Neuron): reverse signalling. Does adding it reduce
these errors?

## Variant (differences from the c = 1 runs, everything else unchanged: seeds 0–9, sheets, σ, strip, MERGE, metrics)
- The retinal cells also express the measured retinal ephrin-A (A2 + A3 + A5 from the curated gradient file, WT values
  in every phenotype), in the `ephrinA` column.
- `ligand_matching` gets a reverse term: in relative matching, axons are ranked by the score `R − w·A`, where R is the
  forward receptor (EphA + EphA3) and A the axon's ephrin-A. The target side is unchanged: the rank is mapped to the
  collicular ephrin-A distribution. Collicular EphA does not enter: in relative matching only the order of target
  positions matters, and collicular EphA falls where ephrin-A rises, so it gives the same order.
- The reverse term is defined only for relative matching (c = 1); c < 1 with a reverse term raises an error.
- Primary weight **w = 1**: the curated file gives receptor and ligand levels in the same relative units, and there is
  no measured basis for another value. Scan: w ∈ {0, 0.5, 1, 2, 4}, all reported; no other value is run.

Reasoning: R(x) rises from nasal to temporal and A(x) falls, so `R − w·A` rises with x for every w ≥ 0; the order of
wild-type axons is unchanged. Ephrin-A5 is steep in nasal retina (0.63 exp(−2x)), so it stretches the score range
there, while the knock-in adds a fixed amount (1.86 or 0.93): nasally the knock-in becomes small relative to the
spread of scores. Temporally, ephrin-A5 is near 0 and EphA dominates.

## Predictions (hypotheses, in this simulation)
- R1 (WT unchanged): for every w and seed, the WT termination zones and synapses are identical to w = 0.
- R2 (knock-in gaps shrink): at w = 1, the mean nasal gap (injections x < 0.3; model Isl2− TZ minus Isl2+ TZ) is
  smaller than at w = 0 in ki/ki and in ki/+, in every seed; the ki/ki and ki/+ RMSE are lower than at w = 0.
- R3 (collapse point not reached): at w = 1, the ki/+ collapse point stays at 0.85 or later (data 0.76): the
  temporal gap is set by EphA, which the reverse term barely changes there.
- R4 (dose): from w = 0 to 4 the mean nasal gap decreases monotonically in both knock-ins; at w = 4 the ki/ki nasal gap
  falls below the measured one (mean of the data at x < 0.3, 0.41), i.e. the reverse term can over-correct.

## Seeds and reporting
Seeds 0–9, `python examples/retinocollicular_knockin.py --data <dataset dir> --seeds 10 --reverse-weight w` for each w
of the scan, on one commit. Mean ± SD per phenotype; paired differences against w = 0 per seed. Each prediction is
reported as held / not held, whatever the outcome.
