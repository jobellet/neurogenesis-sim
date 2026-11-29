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

## Limits and next steps
- The model has no axon–axon interaction beyond sharing the target. Retinal ephrin-A (reverse signalling; in the data
  file but not used here) and activity-dependent refinement are absent. Both are candidate reasons for the
  over-separation; adding them is the next test.
- The merge threshold (0.10), the strip width and σ are choices made before looking at the knock-in results, but
  not pre-registered. With σ = 0.03 a model TZ has a width of about 0.07.
- The EphB / ephrin-B axis uses placeholders, so only the anterior–posterior axis is compared.
- Not yet run: the other phenotypes of the framework (EphA4 ± on the knock-in background, ephrin-A knockouts, Math5,
  β2) and the framework's lattice analysis. Those are the remaining comparisons of Hjorth et al. (2015).
