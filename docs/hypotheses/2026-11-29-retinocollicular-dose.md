# Check plan: the knock-in dose, on the scale of Willshaw (2023) (written 2026-11-29, before the runs)

Exploratory, following the sensitivity check ({doc}`2026-11-29-retinocollicular-checks`), where the EphA3 knock-in level
dominated the ki/+ collapse point. Willshaw (2023, eNeuro 10(11):ENEURO.0135-23.2023) expresses the extra EphA as a
fraction D_R of the WT EphA span (nasal to temporal) and gives D_R = 0.37 for ki/+ and 0.74 for ki/ki, from Reber et al.
(2004), with the knock-in in about 50 % of RGCs. He argues that D_R varies between animals, but gives no measured
distribution of it, so no distribution is assumed here. On his scale the Hjorth et al. file has D_R = 0.41 (40 % of
RGCs). The × 1.3 dose that matched the data in the sensitivity check is D_R = 0.53. **No parameter is chosen from these
runs.**

Runs, published-parameter model (square colliculus, no reverse signalling), `--scale isl2_fraction=0.5`:
1. Willshaw's values, D_R = 0.37 (ki/+) and 0.74 (ki/ki), WT, ki/ki and ki/+, seeds 10–12.
2. Dose curve: the ki/+ collapse point (both measures) for D_R ∈ {0.20, 0.30, 0.37, 0.45, 0.55, 0.65, 0.74, 0.90},
   seeds 10–11. Since ki/ki is modelled as twice the ki/+ dose, the curve at 2 D_R also shows where a ki/ki map would
   start to merge.

Reported: the collapse point as a function of D_R, the D_R range consistent with the measured ki/+ collapse (0.76) and
with ki/ki never merging, and whether that range includes the published 0.37–0.41.

## Outcome (appended 2026-11-29, after the runs)
Runs on `52d4471`; per-seed values in `../use-cases/retinocollicular-knockin-dose-results.json`. Published-parameter
model, 50 % knock-in RGCs.

**Willshaw's values** (D_R 0.37 / 0.74, seeds 10–12): WT RMSE 0.103, ki/ki 0.106 (0.137 with the file's values),
ki/+ 0.123 (0.147); ki/+ collapse point 0.71 (two-cluster 0.69); the ki/ki maps merge at the last injection (0.92) in
3 of 3 seeds (data: never).

**Dose curve** (ki/+, seeds 10–11; ki/ki at a dose D_R corresponds to the curve at 2 D_R):

| D_R | ki/+ collapse (our / two-cluster) | ki/+ nasal gap (data 0.18) | ki/+ RMSE |
|---:|---|---:|---:|
| 0.20 | 0.52 / 0.49–0.51 | 0.28 | 0.106 |
| 0.30 | 0.60 / 0.63–0.65 | 0.37 | 0.118 |
| 0.37 | 0.71 / 0.69 | 0.41 | 0.122 |
| 0.45 | 0.71–0.76 / 0.75–0.77 | 0.44 | 0.133 |
| 0.55 | 0.80 / 0.81–0.83 | 0.48 | 0.149 |
| 0.65 | 0.90 / 0.87–0.89 | 0.50 | 0.165 |
| 0.74 | 0.90 / 0.91–0.93 | 0.53 | 0.180 |
| 0.90 | never / never | 0.56 | 0.201 |

- The collapse point rises smoothly with the dose (no sharp transition), as Willshaw (2023) found for his maps.
- **One dose fits both knock-in phenotypes:** D_R ≈ 0.45 gives the measured ki/+ collapse point (0.76), and at twice
  that dose (0.90) the ki/ki maps never merge, as measured. The published estimates are 0.37 (Willshaw) and 0.41 (the
  Hjorth et al. file), so the dose that fits is 10–20 % above them: within the plausible error of an mRNA measure.
- **The dose does not fix the nasal gap.** The ki/+ gap in nasal retina grows with the dose (0.44 at D_R 0.45, data
  0.18), and the ki/+ RMSE grows too. The over-separation of the two maps in nasal retina is therefore a misfit that
  dose uncertainty cannot explain; reverse signalling narrowed exactly this gap
  ({doc}`2026-11-29-retinocollicular-fit-plan`).
