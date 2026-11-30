# Retina → colliculus: measured gradients and the Isl2-EphA3 knock-in

```{raw} html
<div class="ng-question-box">
  <p><strong>Guiding Question:</strong> <em>With the measured Eph / ephrin gradients of the mouse, does matching receptor
  to ligand with competition between axons reproduce the wild-type retinocollicular map and the Isl2-EphA3 knock-in
  phenotypes, including the collapse point of the heterozygote?</em></p>
</div>
```

This is the first comparison of a toolbox rule with **measured** phenotypes, following the framework of Hjorth et al.
(2015, Dev Neurobiol), which tested four published models against curated mouse data. It uses the `ligand_matching`
target rule (`docs/EXTENDING.md`) through the `grow_axons` stage, with no parameter fitted to the phenotypes. The
results describe **this simulation**. The analysis was chosen after the toy runs of the
{doc}`retinothalamic example <retinothalamic>`, not pre-registered, so it is exploratory.

```{toctree}
:hidden:

../hypotheses/2026-11-29-retinocollicular-reverse
../hypotheses/2026-11-29-retinocollicular-activity
../hypotheses/2026-11-29-retinocollicular-fit-plan
../hypotheses/2026-11-29-retinocollicular-checks
../hypotheses/2026-11-29-retinocollicular-dose
../hypotheses/2026-11-29-retinocollicular-fit-plan-2
```

## Data
The data come from RetinalMap (Hjorth et al. 2015; ModelDB 183251; GPL-2.0). They are not copied into this
repository: a manifest names the archive and its checksum.

    python -m neurogenesis data fetch examples/datasets/hjorth2015-retinalmap.json --yes
    python examples/retinocollicular_knockin.py --data ~/.cache/neurogenesis/data/hjorth2015-retinalmap --seeds 10

- **Gradients** (`gradients/Eph-ephrins-both-axis-JH.csv`), each `max(0, C0 + C1 exp(−C2 |x − C3|))`:
  - retinal EphA along nasal → temporal: EphA4 (flat), EphA5 and EphA6 (exponential, rising temporally), from
    Reber et al. 2004 (Nature). Summed, they rise from about 1.3 to 3.5.
  - collicular ephrin-A along anterior → posterior: ephrin-A2, A3, A5 (Frisén et al. 1998, Neuron; Rashid et al.
    2005, Neuron; Pfeiffenberger et al. 2006, Nat Neurosci).
  - Isl2-EphA3 knock-in: EphA3 at 1.86 (ki/ki) or 0.93 (ki/+) in a random 40% of the RGCs (Brown et al. 2000, Cell).
  - The dorsal–ventral EphB / ephrin-B profiles are the framework's placeholders.
- **Termination zones** (`LemkeIsl2Injections/`): after focal retinal injections in WT, ki/ki and ki/+ mice, the
  collicular position of the Isl2+ and Isl2− termination zones (TZ), or of one merged TZ. In ki/+ mice the two TZs
  merge from about 76 % temporal: the **collapse point** (Brown et al. 2000; Reber et al. 2004).

## Model
- A retinal sheet (40 × 40 cells) and a collicular sheet (60 × 60), jittered grids. Retinal cells express EphA
  (endogenous), EphA3 (knock-in) and EphB. Collicular cells express ephrin-A and ephrin-B.
- `grow_axons` with the `ligand_matching` target rule:
  - EphA + EphA3 are repelled by ephrin-A along anterior–posterior.
  - EphB is attracted by ephrin-B along medial–lateral.
  - The ligand is read from the collicular cells' expression.
  - `competition` c: 1 means relative matching (axons share the collicular cells in order of receptor level); 0 means
    each axon balances `R·L` against a set point fixed at the mid-retina WT level.
  - Synapses form around each target (σ 0.03, sparse cell-list path).
- **Model TZ:** the mean collicular position of the synapses of RGCs in a strip around each measured injection
  position (|x − x_inj| < 0.02, |y − ½| < ¼), separately for Isl2+ and Isl2− cells. Two TZs closer than 0.10 of the
  colliculus count as merged. The collapse point is the first injection from which every pair is merged.
- **Error:** RMSE over every measured TZ, in fractions of the colliculus. Where the data have one merged TZ, it is
  compared with the mean of the model pair.
- Seeds 0–9 (the knock-in mask, the grid jitter and synapse formation change with the seed). The whole run takes
  about 2 s per competition value on a laptop CPU.

## Results (10 seeds, mean ± SD)

![Termination zones of the model (lines, c = 1) and the data (symbols) in WT, ki/ki and ki/+](../_static/media/retinocollicular_knockin_tz.png)

*Model TZs at c = 1 (lines, mean of 10 seeds) against the measured TZs (symbols; Brown et al. 2000; Reber et al. 2004,
as curated by Hjorth et al. 2015). Made by `examples/retinocollicular_knockin.py`.*

| Competition c | WT RMSE | ki/ki RMSE | ki/+ RMSE | ki/+ collapse point (data 0.76) |
|---|---:|---:|---:|---|
| 0 (absolute) | 0.202 ± 0.001 | 0.154 ± 0.001 | 0.228 ± 0.001 | 0.66 (10 of 10 seeds) |
| 0.25 | 0.153 ± 0.001 | 0.112 ± 0.001 | 0.188 ± 0.000 | 0.90 (10 of 10) |
| 0.5 | 0.104 ± 0.001 | 0.076 ± 0.002 | 0.153 ± 0.001 | 0.96 (10 of 10) |
| 0.75 | 0.058 ± 0.001 | 0.062 ± 0.002 | 0.128 ± 0.001 | 0.96 (8 of 10) |
| 1 (relative) | 0.027 ± 0.001 | 0.079 ± 0.003 | 0.119 ± 0.001 | 0.96 (8 of 10) |

No ki/ki pair merges at any c, as in the data. Per-seed values: `retinocollicular-knockin-results.json` next to this
page (model outputs only).

What this shows, in this simulation:
- **Wild type:** with competition (c = 1), the measured gradients alone give the measured map (RMSE 0.027 of the
  colliculus). Without competition the map is compressed (RMSE 0.20): with these gradients, an absolute rule does not
  spread the axons over the whole colliculus.
- **ki/ki:** the map duplicates over the whole retina, as measured. But the two maps are too far apart: the model gap
  is 0.40–0.54 of the colliculus, the measured gap 0.34–0.42. Isl2+ TZs are too anterior.
- **ki/+:** the model gap does shrink towards temporal retina (0.41 nasally, 0.16 at x = 0.90, 0.09 at 0.96), but the
  two maps merge only at the last injection (0.96), not at 0.76. In the data the gap is already smaller nasally
  (0.14–0.27). Absolute matching merges earlier (0.66), but with poor maps.
- **No value of c reproduces all three phenotypes.** Pure rank matching (c = 1) separates the two populations too
  much, because the 40 % Isl2+ axons with higher EphA take a whole block of the colliculus. Hjorth et al. (2015)
  likewise found that only one of four published models accounted for the collapse point in the ki/+ mouse (they did
  not test a pure rank model).

(retinocollicular-reverse)=
## Reverse signalling (pre-registered, 2026-11-29)
Retinal axons also carry ephrin-A (ephrin-A5 high nasally; Pfeiffenberger et al. 2006), repelled by collicular EphA
(high anteriorly; Rashid et al. 2005). The `reverse` term of `ligand_matching` ranks the axons by `EphA + EphA3 − w ·
ephrin-A` (relative matching only); the retinal ephrin-A profile is the measured one. Predictions, primary weight
w = 1 and the scan w ∈ {0, 0.5, 1, 2, 4} were committed before any run: {doc}`../hypotheses/2026-11-29-retinocollicular-reverse`.

    python examples/retinocollicular_knockin.py --data <dataset dir> --seeds 10 --reverse-weight 1

| w | WT RMSE | ki/ki RMSE | ki/+ RMSE | ki/ki nasal gap (data 0.408) | ki/+ nasal gap (data 0.178) | ki/+ collapse (data 0.76) |
|---|---:|---:|---:|---:|---:|---|
| 0 | 0.027 | 0.079 ± 0.003 | 0.119 ± 0.001 | 0.533 ± 0.011 | 0.398 ± 0.010 | 0.96 (8 of 10) |
| 0.5 | 0.027 | 0.074 ± 0.003 | 0.103 ± 0.001 | 0.510 ± 0.010 | 0.365 ± 0.010 | 0.96 (9 of 10) |
| **1** | 0.027 | 0.072 ± 0.003 | 0.087 ± 0.001 | 0.488 ± 0.010 | 0.334 ± 0.010 | 0.96 (9 of 10) |
| 2 | 0.027 | 0.069 ± 0.003 | 0.062 ± 0.002 | 0.442 ± 0.010 | 0.273 ± 0.010 | 0.96 (10 of 10) |
| 4 | 0.027 | 0.084 ± 0.003 | 0.042 ± 0.002 | 0.348 ± 0.011 | 0.190 ± 0.005 | 0.96 (10 of 10) |

Nasal gap: mean over injections at x < 0.3 of the Isl2− minus the Isl2+ TZ. Per-seed values:
`retinocollicular-knockin-reverse-results.json` next to this page (model outputs only).

![Termination zones with reverse signalling, w = 1](../_static/media/retinocollicular_knockin_tz_reverse_w1.png)

*As the first figure, with reverse signalling at w = 1.*

Outcome of the predictions, in this simulation:
- The WT map does not change (identical synapses in 9 of 10 seeds; in one seed a tie between two RGCs' EphA levels is
  broken, moving TZs by ≤ 0.003). The pre-registered wording ("identical") therefore did not hold strictly.
- Reverse signalling brings the two knock-in maps closer, in every seed, and lowers both knock-in errors at w = 1.
  The effect grows with w, and at w = 4 the ki/ki maps come closer than measured.
- It does **not** produce the collapse point: at every w the ki/+ pairs merge only at the last injection (0.96).
  At w = 4 the ki/+ gap is nearly flat across the retina (0.16–0.24) instead of vanishing from 0.76.
- No single w is best for both knock-ins (ki/ki best at w = 2, ki/+ at w = 4).

So, in this model, reverse signalling corrects most of the over-separation but not the collapse. Something must
bring knock-in and wild-type axons from the same temporal position together. Correlated activity of neighbouring
RGCs, which are intermingled Isl2+ and Isl2− cells, is the candidate: it is part of the model of Koulakov and
Tsigankov (2004, BMC Neurosci), the one model in Hjorth et al. (2015) that accounted for the collapse point.

(retinocollicular-activity)=
## Activity-dependent refinement (pre-registered, 2026-11-29)
Isl2+ and Isl2− RGCs are intermingled, so neighbours of both kinds fire together in retinal waves. Can correlation-based
refinement pull their terminals together where the chemical gap is small (Koulakov & Tsigankov 2004)? The axons first
grow broadly (σ 0.08) around their chemical targets (relative matching, reverse w = 1). Then come 40 local retinal
waves (domains of radius 0.15 of the retina, `waves.radius`; Feller et al. 1997), each followed by STDP and
competitive elimination, then scaling and pruning. TZs are weighted by synaptic weight. The settings were chosen on
WT pilot seeds 100–102 only. The pilot, every configuration tried and the predictions were committed before any
knock-in run: {doc}`../hypotheses/2026-11-29-retinocollicular-activity`.

    python examples/retinocollicular_knockin.py --data <dataset dir> --seeds 10 --reverse-weight 1 --refine activity
    python examples/retinocollicular_knockin.py --data <dataset dir> --seeds 10 --reverse-weight 1 --refine baseline

| | WT RMSE | WT arbor SD | ki/ki RMSE | ki/ki nasal gap | ki/+ RMSE | ki/+ gap, x ≥ 0.76 | ki/+ collapse (data 0.76) |
|---|---:|---:|---:|---:|---:|---:|---|
| broad, no refinement | 0.032 ± 0.001 | 0.070 | 0.068 ± 0.003 | 0.470 | 0.090 ± 0.002 | 0.174 ± 0.006 | 0.96 (10 of 10) |
| broad + activity refinement | 0.029 ± 0.003 | 0.058 | 0.074 ± 0.003 | 0.490 | 0.087 ± 0.003 | 0.173 ± 0.008 | 0.96 in 9 seeds, 0.90 in 1 |

![Termination zones after activity refinement](../_static/media/retinocollicular_knockin_tz_activity.png)

*As the first figure, after activity refinement (reverse w = 1).*

Outcome, in this simulation:
- Refinement keeps the WT map and sharpens it a little (A1 held). Arbors narrow by about 17 % in every seed.
- The ki/ki map stays duplicated (A2 held).
- **It does not pull the ki/+ maps together temporally** (A3 not held: the gap is unchanged, smaller in only 6 of 10
  seeds). The collapse point moves in one seed only (A4 held only formally).
- So correlation-based refinement, as implemented with these stages and settings, sharpens each axon's arbor around
  its own chemical target. It does not produce the collapse point. The temporal chemical gap (about 0.17) is 2–3
  arbor SDs, and competitive elimination keeps each target's most coactive inputs, which are neighbours of the same
  population.
- Per-seed values: `retinocollicular-knockin-activity-results.json` next to this page (model outputs only).

This does not rule out activity as the explanation. Koulakov and Tsigankov's model moves terminals by stochastic
energy minimisation, with an activity term that acts over the whole arbor and target. This one only reweights
synapses that already exist.

(retinocollicular-energy)=
## One model with every known process: stochastic wiring (2026-11-29)
The tests above added one mechanism at a time to a rule that places each axon in one step. Here the known processes
act together in one model, the stochastic wiring model of Tsigankov & Koulakov (2006, J Comput Neurosci), the model
that Hjorth et al. (2015) found to account for the ki/+ collapse point. It is implemented as the toolbox stage
`stochastic_wiring` (`docs/STAGES.md`). Synapses are added and removed at random, and each change is kept with a
probability set by:
- chemistry from the measured gradients: EphA (+ EphA3) × ephrin-A repulsion, EphB × ephrin-B attraction;
- competition: a limited number of synapses per axon and per collicular cell;
- correlated activity: synapses from retinal cells that fire together (correlation exp(−d / 0.11), the length fitted to
  measured retinal waves, Stafford et al. 2009, Neuron) are favoured on neighbouring collicular cells.

**All parameters are the published ones** used by Hjorth et al. (2015) for this model: forward strength 90, EphB
strength 135, activity 0.05 / 8, collicular kernel 0.03, competition −500, 1, 1, 0 with exponents 0.5, 2, 2, 0.5,
EphA normalised by 3.54, 10 000 proposal steps per collicular cell. The geometry follows theirs where possible: about
2000 RGCs on a disc and 2025 collicular cells (a square here; they used the outline of the adult colliculus). Nothing
was tuned on the knock-in data.

    python examples/retinocollicular_knockin.py --data <dataset dir> --model energy --seeds 10 --jobs 4

![Termination zones of the stochastic wiring model with the published parameters](../_static/media/retinocollicular_knockin_tz_energy.png)

*Model TZs (lines, mean of 10 seeds) against the measured TZs (symbols). Made by
`examples/retinocollicular_knockin.py --model energy`.*

| | WT RMSE | ki/ki RMSE | ki/+ RMSE | ki/+ collapse point (data 0.76) | ki/ki pairs merged |
|---|---:|---:|---:|---|---|
| published model, 10 seeds | 0.103 ± 0.001 | 0.138 ± 0.003 | 0.146 ± 0.002 | **0.71 in 10 of 10 seeds** | at 0.92 in 6 of 10 seeds (data: never) |

What this shows, in this simulation:
- **The collapse point appears.** It is the first model on this page that produces it. The ki/+ maps are separate
  nasally and merge from 0.71 in every seed (data: from 0.76, so one injection early). The merged TZs (0.17 → 0.04)
  lie on the measured ones (0.18 → 0.02).
- **Three discrepancies remain:**
  - the nasal gaps are too wide (ki/ki 0.64 against 0.42 measured; ki/+ 0.50 against 0.17);
  - the ki/ki maps merge at the most temporal injection in 6 of 10 seeds, while the data stay split;
  - the WT map is shifted anterior by about 0.08 in mid-retina (RMSE 0.103, against 0.027 for relative matching).
- Next, still with known processes: reverse signalling (retinal ephrin-A × collicular EphA, measured gradients in the
  data file but off in this parameter set), which narrowed the nasal gaps in the earlier test, and the real outline of
  the colliculus. Any parameter without a measured value will be fitted on WT and ki/ki only, so that ki/+ stays a
  prediction.

Per-seed values: `retinocollicular-knockin-energy-results.json` next to this page (model outputs only).

(retinocollicular-fit)=
## Adding reverse signalling and the collicular outline, fitted on WT and ki/ki (2026-11-29)
Two known elements were added to the stochastic wiring model:
- the adult collicular outline used by the reference;
- reverse signalling: measured retinal ephrin-A repelled by measured collicular EphA, with an unmeasured strength
  alpha_R.

The strength was fitted on **WT and ki/ki only**, and ki/+ was kept as the test, following a plan committed before
any run: {doc}`../hypotheses/2026-11-29-retinocollicular-fit-plan`. The fit chose alpha_R = 90, the largest value of
the planned grid.

    python examples/retinocollicular_knockin.py --data <dataset dir> --model energy --sc-outline --reverse-strength 90 \
        --seed-start 10 --seeds 10 --jobs 4

![Termination zones of the fitted model on new seeds](../_static/media/retinocollicular_knockin_tz_fitted.png)

*Fitted model (outline, alpha_R 90), new seeds 10–19, against the data.*

| Seeds 10–19 | WT RMSE | ki/ki RMSE | ki/ki pairs merged (data: none) | ki/+ RMSE (held out) | ki/+ collapse point (data 0.76) |
|---|---:|---:|---|---:|---|
| published parameters | 0.103 | 0.137 | at 0.92 in 2 of 10 seeds | 0.147 | 0.71 |
| + outline + reverse (fitted) | **0.052** | **0.087** | at 0.92 in 10 of 10 seeds | **0.102** | 0.60 |

In this simulation:
- The fitted model matches the WT map and most of both knock-ins much better than the published parameter set,
  including the held-out ki/+ phenotype (error 0.147 → 0.102).
- **It predicts the collapse point too early:** 0.60, against 0.76 measured and 0.71 without the additions. The planned
  test of the collapse point therefore fails.
- Both remaining errors are in temporal retina, at the anterior colliculus. In ki/ki the measured Isl2− TZ stays at
  0.40, while the model's falls to 0.10. Something that keeps the two populations apart at the anterior edge is still
  missing (an interpretation, not tested).

Per-seed values: `retinocollicular-knockin-fit-results.json` next to this page (model outputs only).

(retinocollicular-checks)=
## Checks: how the collapse point is measured, and how sensitive it is (exploratory, 2026-11-29)
Plan and full tables: {doc}`../hypotheses/2026-11-29-retinocollicular-checks`.
- **Measurement.** Our measure agrees within about 0.03 with the label-free two-cluster measure of Hjorth et al.
  (2015) (`two_maps_collapse`). The published model's maps join abruptly, as in the data, so its collapse point
  (0.71) does not depend on the threshold. The fitted model's maps narrow gradually, so its value (0.60) does.
- **Sensitivity.** The EphA3 knock-in level dominates. Changing it by ±30 % moves the collapse point of the published
  model from 0.60 to 0.78 (data 0.76); at × 1.3 the ki/ki maps also stay split, as in the data. ±20 % in the
  steepness of the EphA or ephrin-A gradients barely moves the collapse point.
- **Reading:** the remaining mismatch is within what a plausible error in one measured value explains. The knock-in
  level is an mRNA measure, and Willshaw (2023, eNeuro) argues that it varies between animals. The collapse point
  alone cannot rank models until that level is known better.

(retinocollicular-dose)=
## The knock-in dose (exploratory, 2026-11-29)
On the scale of Willshaw (2023, eNeuro), the extra EphA3 is D_R = 0.37 (ki/+) of the WT EphA span, or 0.41 in the file
used here. The collapse point of the published model rises smoothly with D_R, from 0.52 at 0.20 to 0.90 at 0.74
({doc}`../hypotheses/2026-11-29-retinocollicular-dose`). **A single dose, D_R ≈ 0.45 (10–20 % above the published
estimates), gives both the measured ki/+ collapse point and ki/ki maps that never merge.** The over-separation of the
two maps in nasal retina is not explained by the dose: it grows with it. So the evidence points to two separate issues:
the collapse point is set by an uncertain measured value, while the nasal over-separation needs a mechanism, and
reverse signalling is the one that narrowed it.

## Fitting plan 2: measured retinal ephrin-A and the knock-in dose (pre-registered, 2026-11-30)
Plan and full tables: {doc}`../hypotheses/2026-11-29-retinocollicular-fit-plan-2`. Retinal ephrin-A now has the
shape measured by qPCR (eLife 2020;9:e59754, `--elife`), and the reverse strength alpha_R and the knock-in dose D_R are
fitted on WT and ki/ki, with the constraint that no ki/ki pair merges. Only alpha_R 360 meets it; the rule chose
alpha_R 360, D_R 0.55. On new seeds 20–29:
- **The ki/+ nasal gap matches the data** (0.20; data 0.18; published parameters 0.45), and the ki/ki maps never
  merge.
- **But the WT map is worse** (RMSE 0.166 against 0.103), the ki/+ collapse point comes too late (0.90; data 0.76),
  and the ki/+ RMSE is the worst of the series (0.187).
- Reading: in this model, keeping the two ki/ki maps apart at the anterior colliculus needs a reverse term so strong
  that it bends the WT map. No tested setting gets all four features right together, which points to a missing
  process rather than a wrong value (an interpretation, not tested).

## Limits and next steps
- Reverse signalling (above) reduces the over-separation, and at strength 360 removes it, but never together with the
  collapse point and the WT map. Neither does
  activity-dependent refinement as implemented (reweighting of existing synapses after a broad projection). A
  mechanism that moves terminals, for example an energy-based placement with a correlation term, is the next
  candidate.
- The merge threshold (0.10), the strip width and σ are choices made before looking at the knock-in results, but
  not pre-registered. With σ = 0.03 a model TZ has a width of about 0.07.
- The EphB / ephrin-B axis uses placeholders, so only the anterior–posterior axis is compared.
- Not yet run: the other phenotypes of the framework (EphA4 ± on the knock-in background, ephrin-A knockouts, Math5,
  β2) and the framework's lattice analysis. Those are the remaining comparisons of Hjorth et al. (2015).
