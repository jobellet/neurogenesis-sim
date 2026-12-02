# Laminar MEG with real cortical currents: a ground-truth benchmark

**In one sentence:** when the currents measured across the depth of visual cortex are put into a human head, the depth
reported by laminar MEG follows the centre of the current inside the cortex when the column carries one dominant
dipole, is at chance for the layer receiving the strongest input, and, in the half of the response where the
currents of different layers cancel, falls on the deepest or the pial surface.

Code: `examples/laminar_meg_benchmark.py` (data by manifest: `examples/datasets/allen-visual-coding-neuropixels.json`;
head: fsaverage through MNE-Python). Results: `laminar-meg-benchmark-results.json`. Functions:
`neurogenesis.analysis.extracellular` (`axial_current`, `delta_icsd`, `depth_log_evidence`, `null_log_evidence`,
`csd_current_centre`, `mne_lead_field`).

## 1. The question
Laminar MEG (Bonaiuto et al. 2018, NeuroImage 167:372; Szul et al. 2026, Nat Commun 17:10128) compares source patches
on 11 depth surfaces of the cortex and reports the surface that fits best. Simulations testing it use synthetic
sources: one patch on one surface. Real cortex does not work like that: after a stimulus, several layers are active
at once, with sinks and sources that change every few milliseconds. What does the method report then?

No neuron model is needed to answer. A laminar recording that spans the cortex gives the current source density (CSD)
at every depth and millisecond; the CSD gives the current flowing inside the cortex along the column, which is what
MEG sees. Placing that measured current in a head and running the published depth comparison gives MEG data whose
true sources are known exactly.

## 2. What we did
1. **Measured currents.** Flash responses of mouse primary visual cortex (Allen Brain Observatory Visual Coding
   Neuropixels, Siegle et al. 2021, Nature 592:86; DANDI 000021): 23 sessions, LFP averaged over 150 flashes, one
   channel per 40 µm, layers of each channel from the mouse brain atlas (CCFv3). Of the 32 sessions, 2 could not be
   read, 6 have no atlas position and 1 has too few cortical channels.
2. **CSD, three ways.** The standard estimate (second difference along depth, 3-point smoothing), and the
   delta-source inverse CSD (`delta_icsd`; Pettersen et al. 2006, J Neurosci Methods 154:116) with disc radii of
   0.5 and 1 mm. The inverse CSD does not assume infinitely wide current sheets, which create false sources beside a
   sink, and keeps the edge channels. Only cortical channels are used.
3. **Current inside the column.** Current conservation gives the axial current density J(z) from the CSD
   (`axial_current`, dJ/dz = −CSD). J at every depth is projected through the lead field of that depth: there is no
   reduction to one dipole.
4. **Human head.** fsaverage, 3-layer BEM, 275 magnetometers over the whole head (`mne_lead_field`). Six columns of
   the left hemisphere, 2.7–3.1 mm thick, chosen at random among those of the outer half of the cortex in three
   orientation classes: crown (13° from the radial direction), bank (43–47°) and wall (77–84°). Each patch is a
   5 mm-wide Gaussian on the cortical surface. The mouse depth profile is mapped onto normalised depth (0 pia,
   1 white matter) and scaled so that the measured dipole moment per unit area is kept (it is similar across species:
   Murakami & Okada 2015, NeuroImage 111:49).
5. **Noise.** White sensor noise, or brain noise (1000 random cortical dipoles in both hemispheres), at one SNR per
   recording (signal power over 20–200 ms / noise power: 20, 10, 0 dB, and none). Early, weak parts of the response
   therefore keep their real, lower SNR. As on real data, the noise covariance is estimated from a separate
   noise-only recording and the data are pre-whitened.
6. **The published method.** In windows of 8 ms every 4 ms: one patch per surface (11 surfaces), log evidence of each
   (`depth_log_evidence`), and a detection test against noise alone (`null_log_evidence`, 3 nats). The candidate
   patches are at the true place, or displaced by 2 mm (co-registration error).
7. **Truth, per window:** the layer of the strongest sink, and the centre of the current (`csd_current_centre`). When
   the currents of different layers cancel, the dipole is small and the centre falls outside the cortex: these
   windows are counted as "cancelling".

## 3. Controls
| Control | Result |
|---|---|
| **False detections** on pure noise | 2–3 % of windows (sensor noise), 0 % (brain noise) |
| **Known answer** (spherical head, test suite) | one dipole: the surface nearest its centre; cancelling currents: an extreme surface; noise: < 10 % detected |
| **CSD method** | every result below holds for the standard CSD and both inverse CSDs |
| **Orientation** | every result holds for crown, bank and wall columns |
| **Noise type** | sensor and brain noise give the same pattern |
| **Chance level** | each agreement is compared with that expected if the chosen layer were unrelated to the true one |

## 4. Results
Ranges are over the three CSD methods and three orientations (sensor and brain noise, no co-registration error,
detected windows of 20–200 ms).

| Chosen layer = layer of... | no noise | 20 dB | 10 dB | 0 dB | 20 dB, 2 mm error |
|---|---|---|---|---|---|
| the current centre | 80–83 % | 67–81 % | 45–68 % | 18–44 % | 3–25 % |
| (chance) | 24–29 % | 15–29 % (all SNRs) | | | 10–18 % |
| the strongest sink | 12–16 % | 12–17 % | 11–17 % | 10–14 % | 4–19 % |
| (chance) | 11–16 % (all SNRs) | | | | 3–21 % |

```{figure} ../_static/media/laminar-meg-benchmark.png
:width: 100%

(a) One session: CSD over time and depth (red: sinks), the current centre (black), the strongest sink (crosses) and
the surface chosen by MEG without noise and with 20 dB brain noise. (b) Agreement of the chosen layer with the
layer of the current centre (solid: true place; dashed: 2 mm error) and of the strongest sink (dotted), against SNR;
grey: chance. (c) Surfaces chosen when the column carries one dipole (green) and when its currents cancel (orange).
(d) Fraction of sessions whose column currents cancel, over time (standard CSD).
```

**1. The depth follows the current centre, not the input.** Without noise, the chosen surface lies in the layer of
the current centre in 80–83 % of windows (chance 24–29 %), and in the layer of the strongest sink no more often than
chance. With realistic noise, the agreement with the centre falls with SNR; with a 2 mm co-registration error it
falls to chance.

**2. Cancelling currents give an extreme surface.** In 36–54 % of the response, the currents of different layers
cancel. Then the method chooses the deepest or the pial surface in 82–84 % of windows (no noise), against 3–5 % when
the column carries one dipole (figure c). A deep or superficial laminar MEG result can therefore mean that layers
cancel, not that the deepest or the most superficial layer is active. A 2 mm co-registration error has the same
effect even for a single dipole (crown and wall columns: 32–80 % extreme surfaces).

**3. The first input cancels.** In the window that starts at the first sink (35–38 ms, layer 4 or 2/3), the currents
cancel in 61–87 % of sessions (39–54 % of sessions on average over the whole response), and the method returns an extreme surface in
59–83 % of them.

**Physical scale.** The measured dipole moment density peaks at a median 0.034 nA·m/mm², 5–20 times below the values
of Murakami & Okada (2015) for other structures. For the 15–20 mm² patches used here, the peak field is 3–9 fT: a
real evoked response must involve several cm² to reach typical MEG amplitudes. Crown columns give fields up to 3 times smaller
than banks and walls (2.6–3.0 against 4.0–8.6 fT), so at a fixed noise level their SNR is up to 10 dB lower.

## 5. What this means
- Laminar MEG reports where the current flows inside the cortex. When one dipole dominates, it does so accurately at
  good SNR and with exact co-registration; this is the condition its simulations test.
- About half of a real response is not like that. When layers cancel, the reported depth is an extreme surface
  that corresponds to no active layer. Reporting the strength of evidence over time, and checking whether an extreme
  surface coincides with a weak dipole, would flag these windows.
- The depth of the strongest input is not recoverable from the MEG depth alone, at any SNR.

## 6. Limits
- The currents are from mouse V1 (0.9 mm cortex) and the timing is mouse timing; they are placed in human columns by
  normalised depth. Primate laminar recordings (macaque V1 or V4) are the next test.
- One stimulus (full-field flashes) and one area.
- The method is the exact log evidence of the published model family (one patch per surface), not the SPM software
  with its sparse priors (MSP, EBB), which may behave differently, notably at low SNR (Helbling 2025).
- The 1D CSD assumes a column wider than the probe sees; the inverse CSD with 0.5 and 1 mm radii bounds this.
- The patch is placed at the true cortical location (or 2 mm away); larger patches and other locations are not
  tested.

## 7. Related work
- Westerberg et al. (2022, eLife 11:e72139) computed current dipoles from macaque V4 laminar CSD and projected them
  to the scalp to explain an EEG component; this benchmark runs the laminar MEG depth comparison itself on such
  currents.
- Bonaiuto et al. (2021, NeuroImage 242:118479) combined laminar MEG with a biophysical model (HNN) of proximal and distal
  inputs onto pyramidal cells.
- The exploratory model study {doc}`meg-laminar-human-neurons` asked the same question with reconstructed human
  neurons.
