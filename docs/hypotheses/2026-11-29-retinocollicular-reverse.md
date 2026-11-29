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

## Outcome (appended 2026-11-29, after the runs)
Code commit `a695cd0` (the note was committed before it, in `c6b57c4`); seeds 0–9, c = 1, w ∈ {0, 0.5, 1, 2, 4},
table and figure in {doc}`../use-cases/retinocollicular-knockin`. Nasal gap = mean over injections x < 0.3 of the model
Isl2− TZ minus the Isl2+ TZ (measured: ki/ki 0.408, ki/+ 0.178).
- R1: **not held as stated.** The WT synapses are identical to w = 0 in 9 of 10 seeds. In the other seed two RGCs have
  the same EphA level to floating-point precision; at w = 0 they share a mid-rank, and the reverse term orders them,
  which moves TZs by at most 0.003 (WT RMSE 0.02652 at every w > 0 against 0.02652 at w = 0, differing in the sixth
  decimal). The prediction should have said "identical up to ties in the receptor level".
- R2: **held.** At w = 1 the nasal gap is smaller than at w = 0 in 10 of 10 seeds in both knock-ins (ki/ki 0.488 ±
  0.010 against 0.533 ± 0.011; ki/+ 0.334 ± 0.010 against 0.398 ± 0.010), and the RMSE is lower in 10 of 10 seeds
  (ki/ki 0.072 against 0.079; ki/+ 0.087 against 0.119).
- R3: **held.** The ki/+ collapse point stays at 0.96 (9 of 10 seeds merge there; one never merges) at w = 1, and at
  every w of the scan.
- R4: **held.** The nasal gap falls monotonically with w in both knock-ins (ki/ki 0.533, 0.510, 0.488, 0.442, 0.348;
  ki/+ 0.398, 0.365, 0.334, 0.273, 0.190), and at w = 4 the ki/ki gap (0.348) is below the measured 0.408.
- Not predicted: the ki/ki RMSE is lowest at w = 2 (0.069) and rises again at w = 4 (0.084), while the ki/+ RMSE keeps
  falling (0.042 at w = 4). No single w is best for both knock-ins. At w = 4 the ki/+ gap is nearly flat across the
  retina (0.16–0.24 up to x = 0.81, 0.13 at 0.90), whereas the measured pairs merge from 0.76: the reverse term
  shrinks the separation everywhere but does not make it vanish temporally.
