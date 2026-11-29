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
