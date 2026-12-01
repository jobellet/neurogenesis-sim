# Expected MEG of circuits: laminar depth and folded sheets

**Status: tools, a V1 study with a laminar ground truth in a realistic head, and two simpler examples (2026-12-01).**
`neurogenesis.analysis.extracellular`, `examples/meg_v1_laminar.py`, `examples/meg_laminar_depth.py`,
`examples/meg_folded_sheet.py`. Parameters are stated in the examples; nothing is fitted to recordings yet.

## Why
MEG and EEG see the summed primary currents of many aligned neurons; invasive laminar recordings see the same currents
from inside the tissue. A model that grows the circuit (cells, dendrite orientations, synapse positions, activity) can
say what each recording should show, and so check claims made from MEG about where in the circuit a signal comes from.
Two such claims were published recently: that MEG can tell which cortical lamina an evoked response comes from, and
that on-scalp MEG records the human cerebellum.

## The papers
| Paper | Claim | Generative model used for the claim |
|---|---|---|
| Szul et al. 2026, Nat Commun 17:10128 | high-precision MEG (head casts) resolves depth across the cortical column in simulations at SNR ≥ −20 dB and co-registration error ≤ 2 mm; human V1 shows granular then supragranular evidence, M1 infragranular then supragranular | 5 mm patches of dipoles on one of 11 equidistant depth surfaces; dipoles along link vectors; Bayesian model comparison (MSP, free energy) between surfaces |
| Helbling 2025, Imaging Neurosci 3 | on-scalp OPM arrays tell deep from superficial sources with few sensors at moderate SNR | dipole patches on the pial or white surface; the same forward model for data and inversion ("inverse crime", acknowledged; one alternative generative model) |
| Roos, Hämäläinen & Iivanainen 2026, Hum Brain Mapp 47:e70514 | OPMs (triaxial, 102 sensors) see the cerebellar cortex 2–5 times better than SQUIDs and separate it better from the cortex | dipoles normal to a 4-million-vertex cerebellar surface (Sereno et al. 2020); 10 mm patches of 1 nA·m/mm²; three-layer BEM |
| Lin et al. 2025, Front Hum Neurosci 19:1638751 | air-puff responses over the cerebellum in 4 participants (11–14 OPMs) shrink during eyeblink conditioning, as climbing-fibre responses of Purkinje cells do in animals | beamformer on a 10 mm grid, single-shell head; interpretation by analogy with animal recordings |
| West et al. 2025, bioRxiv 2025.11.11.687835 | 4–10 Hz motor intermittencies are coherent with ipsilateral cerebellar lobule VIII (6 participants, about 49 OPM channels over the back of the head); the cerebellum acts as an oscillatory forward model | DICS beamformer on a 1 cm grid; sensors only over the posterior head |

## Blind spots
Common to all five: **the source is a dipole sheet, not a circuit.** Each study puts current dipoles on a surface
(a depth surface, or the cerebellar surface) with uniform patches, then infers physiology (a lamina, Purkinje-cell
climbing-fibre responses, an oscillator) from where the dipoles fit best. The step from cells to dipoles is not
modelled: where synaptic currents enter, where they flow back out, which cells have open or closed fields, and how
synchronous activity is shaped.

Laminar MEG (Szul et al.; Helbling):
1. **The depth MEG sees is the centre of the primary current, not the layer of the synapses or the cell bodies.** A
   synaptic current flows from the synapse along the dendrite to where it leaves the cell, mostly near the soma. An
   input to layer I on a layer 5 cell is a current loop from layer I to layer V; its dipole sits in between.
2. **Closed-field cells give no dipole.** Layer IV spiny stellate cells, the target of thalamic input, have
   dendrites around the soma in all directions (closed field, Lorente de Nó 1947). Thalamic input to layer IV reaches
   MEG only through pyramidal dendrites passing through layer IV, where part of the current flows back up the dendrite
   and cancels within the cell. Reading "granular evidence at 60 ms" as "thalamic input to lamina IV" assumes a
   generator that may be nearly silent.
3. **Data simulated with the inversion's own model.** Both papers generate data with dipoles on the depth surfaces
   they then compare. Helbling names this "inverse crime" and shows that an alternative generative model lowers
   accuracy; Szul et al. add a BEM-generated set. Neither generates data from currents distributed along cells, which
   is what the brain does.
4. **Several current loops at once.** Szul et al. show that two simultaneous sources at different depths give one
   intermediate peak. In a column, almost every input drives several loops at once (several cell types, distal and
   proximal synapses), so this is the usual case, not an exception.
5. **Depth and extent are confounded** (stated by Szul et al. and Helbling): a larger patch looks deeper.

Cerebellar MEG (Roos et al.; Lin et al.; West et al.):
1. **Uniform patches, not circuit-shaped activity.** Cancellation in a folded sheet depends on the shape of the active
   region relative to the folds. Parallel-fibre beams run along a folium; climbing-fibre microzones are narrow
   strips across folia. Uniform 10 mm patches of 1 nA·m/mm² (Murakami & Okada 2015, measured in slices) set neither.
2. **Which cells make the field.** Purkinje dendrites are open fields along the surface normal; granule cells are small
   and nearly closed; parallel fibres carry axial currents along the folium, tangential to the surface; the deep
   cerebellar nuclei are multipolar (closed). Lin et al. propose nuclear neurons as a possible source of a
   conditioned-response-locked component; a closed-field nucleus would be nearly invisible.
3. **Spikes versus synaptic currents.** Lin et al. relate an early component to Purkinje simple spikes. MEG is
   dominated by synaptic and dendritic currents; a change in simple-spike rate is seen only through the synaptic
   currents that cause it (for example molecular-layer inhibition onto Purkinje dendrites), whose sign and size a
   circuit model can predict. The 40–115 ms latencies against about 25 ms for climbing-fibre responses in animals
   are noted by the authors as unexplained.
4. **Leakage from the cortex.** Roos et al. find high lead-field correlations between the cerebellum and posterior
   cortex, highest for occipital cortex. West et al. had no frontal sensors and a 1 cm grid, and cortico-kinematic
   coherence is classically strongest in sensorimotor cortex; Lin et al. note that sensors concentrated over the
   posterior head may bias localisation towards nearby structures. Small samples (4 and 6 participants).

## What the toolbox does now
`neurogenesis.analysis.extracellular` (pure NumPy, tested against known answers in `tests/test_extracellular.py`):
- `cable_dipole`: dipole moment and centre of the primary current for a synaptic current at any distance along a
  passive ball-and-stick dendrite (Rall 1959), steady state or at one frequency.
- `synaptic_dipoles`: per-cell dipoles over time from spikes, synapse weights, delays and positions on the dendrite.
- `sphere_lead_field`, `sphere_meg`: the MEG field in a spherical head (Sarvas 1987), each cell's dipole at the
  centre of its primary current.
- `cancellation_index` (Ahlfors et al. 2010) and `cap_sensors` (radial or triaxial magnetometer caps).
- `cable_currents`: the primary current of every dendritic segment (MEG sources, no dipole approximation) and the
  transmembrane current of every node (LFP sources) of a ball-and-stick cell with an optional basal dendrite;
  `point_source_potential` and `standard_csd`: what a laminar probe records from the same currents.
- `mne_lead_field`: the MEG field in a realistic head through MNE-Python (optional extra `meg`); it agrees with
  `sphere_lead_field` to 1e-15 on a spherical model (`tests/test_extracellular.py`).
- `depth_log_evidence`: the depth comparison of Bonaiuto et al. (2018) and Szul et al. (2026), one patch per depth
  surface, compared by the exact log evidence of the linear Gaussian model.

## V1 laminar study with a known ground truth
`examples/meg_v1_laminar.py`, results in `meg-v1-laminar-results.json`, figures below.

**Set-up.** A canonical V1 laminar sequence (thalamus to layer IV from 35–40 ms, layer IV to layers II/III, layers II/III
to layer 5, layer 6, feedback to layer I from 70 ms, perisomatic inhibition) drives four cell classes (layer 2/3, 5 and
6 pyramidal cells with apical and basal dendrites; layer IV stellate cells, closed field), each spread over 5 soma
depths in its layer, in V1 columns of the fsaverage brain along the white-to-pial link vectors. Currents are scaled so
the patch peaks at 0.5 nA·m/mm², the middle of the values measured in human neocortex (0.16–0.77; Murakami & Okada
2015, NeuroImage 111:49): 10 nA·m in a 5 mm patch, as in the simulations of Szul et al. The MEG field (275 point
magnetometers 20 mm above the scalp, fsaverage 3-layer BEM through MNE-Python) is computed from every dendritic
segment; a laminar probe through the column gives the LFP (400–640 µV) and CSD. The depth comparison uses 11 surfaces,
the true patch extent, the true orientation and the same head model, conditions favourable to the method. Five V1
columns chosen by the anatomical suitability score of Szul et al. (thickness, deep–superficial lead-field difference,
alignment, distance). SNR is that of the averaged response (the threshold of Szul et al., −20 dB per trial with about
500 trials, corresponds to about +7 dB).

**Results** (laminar family chosen when it beats the next family by more than 3 in mean log evidence per lamina):

| | true synaptic input | MEG, no noise and 20 dB (5 of 5 columns) | MEG, 10 dB |
|---|---|---|---|
| base | granular from 35 ms, supragranular from 60 ms | infragranular 35–55 ms, **granular 55–70 ms**, supragranular from 65–90 ms | granular 60–75 ms, then supragranular (5 of 5 columns) |
| thalamic input also on layer 3B pyramidal cells | granular from 40 ms, supragranular from 60 ms | supragranular 40–55 ms, infragranular (4 of 5), **granular 55–70 ms**, supragranular from 65–85 ms | supragranular, granular 70–75 ms, supragranular (4 of 5) |

At 0 dB the comparison decides nothing in 4 of 5 columns. Without noise, the family chosen by MEG equals that of the
centre of the primary current in 79–93 % of windows, and that of the layer receiving most synaptic current in 64–85 %.

- **The MEG "granular" phase comes 20–30 ms after the layer IV input**, in every column and both variants. It is the
  current of layer II/III inputs onto the apical dendrites of layer 5 cells, whose centre lies in layer IV. At 10 dB
  the comparison shows exactly the sequence reported in human V1 (granular, then supragranular at the peak), but here
  the true layer IV input started 25–35 ms earlier.
- **The real layer IV input is read as infragranular or supragranular**, never granular, depending on which cells
  receive it (layer 6 apical dendrites or layer 3B basal dendrites): the stellate cells that receive most of it make
  no dipole.
- **Layer I input is mostly read as layer II/III**: after 95 ms, when layer I receives most synaptic current, the
  best lamina (no noise, decided windows) is II/III in 108 of 135 windows and I in 27.

So the laminar sequence reported by Szul et al. is what this circuit produces, but not for the reason given: it does
not show when thalamic input reaches layer IV. The method recovers the centre of the primary current well; the
step from that centre to a lamina of input needs a circuit model.

![V1, base](../_static/media/meg-v1-laminar-base.png)

*Base model, first column: CSD on a laminar probe (red: sinks), MEG depth evidence over time (no noise; white lines:
laminar boundaries), MEG RMS over sensors.*

![V1, thalamic input on layer 3B pyramidal cells](../_static/media/meg-v1-laminar-lgn-on-pyramids.png)

*Variant with thalamic input on the basal dendrites of the deepest layer 2/3 cells.*

**Limits of this study.** Passive ball-and-stick cells; current-based synapses; mean-field (trial-averaged) rates
instead of a simulated network; synapse sites, counts and timing chosen from the literature, not fitted; the model's
CSD lacks the strong early layer IVC sink of macaque V1 recordings (Schroeder et al. 1998), so thalamic input to
pyramidal dendrites is probably underestimated. The fsaverage brain is an average, smoother than a single brain.

## First results (exploratory)
**Laminar depth** (`examples/meg_laminar_depth.py`, results in `meg-laminar-depth-results.json`). A 5 mm column patch
in a sulcal wall, 70 mm from the head centre, 102 radial sensors at 115 mm; layer 2/3 and layer 5 pyramidal cells
(ball-and-stick) and layer IV stellate cells (closed field). A volley on each input is fitted with a uniform patch on
each of 11 depth surfaces, as in the published comparison (least squares instead of free energy). Over 9 settings of
the two least certain cell values (soma conductance × 1, 3, 10; space constants × 0.5, 1, 2):

| Input (synapse laminae) | Net moment per synapse | Depth placed by the surface comparison |
|---|---|---|
| layer I, on apical tufts | −2.7 to −7.6 fA·m | lamina II/III (0.50–0.75 mm) in 9 of 9; never lamina I |
| layer II/III, on dendrites | −0.6 to −4.3 fA·m | lamina IV (1.00–1.25 mm) in 9 of 9 (current centre 0.99–1.34 mm, at or below the II/III–IV boundary) |
| layer IV, on stellates and passing dendrites | −1.4 to +0.2 fA·m (≤ 20 % of layer I input) | none: the currents cancel within the cells |
| within 0.1 mm of the somata | −0.1 to +1.1 fA·m | lamina IV in 2 of 9; otherwise none |

In this model, layer I input is placed in lamina II/III and layer II/III input in lamina IV, while layer IV input
itself is nearly silent. The granular-then-supragranular sequence reported in V1 is therefore also what inputs to
layers II/III and I would produce, with no contribution from layer IV.

**Folded sheet** (`examples/meg_folded_sheet.py`, results in `meg-folded-sheet-results.json`).
A sheet of aligned cells (dipoles along the local normal, as Purkinje cells) folded into parallel folds, its mean
normal tilted 45° from radial, 60 mm from the head centre; 102 radial sensors at 115 mm (SQUID-like) or 72 mm
(on-scalp). Field per active cell, relative to the same shape on a flat sheet (SQUID-like sensors; on-scalp within
0.02):

| Folds (wavelength, amplitude) | uniform disc, 10 mm radius | strip across the folds, 1 × 10 mm (microzone) | beam along a fold, 1 × 5 mm: mean [range over 8 positions] |
|---|---:|---:|---|
| 2 mm, 0.5 mm | 0.72 | 0.72 | 0.72 [0.08–1.37] |
| 2 mm, 1 mm | 0.51 | 0.51 | 0.59 [0.01–1.32] |
| 2 mm, 2 mm | 0.33 | 0.33 | 0.56 [0.14–1.24] |
| 4 mm, 0.5 mm | 0.87 | 0.80 | 0.89 [0.24–1.42] |
| 4 mm, 1 mm | 0.70 | 0.59 | 0.78 [0.03–1.43] |
| 4 mm, 2 mm | 0.49 | 0.35 | 0.83 [0.30–1.37] |

- A strip across the folds, the shape of a climbing-fibre microzone, loses as much as a uniform disc or more.
- A beam along a fold gives anything from almost nothing to 1.4 times the flat-sheet field, depending on which part of
  the fold it lies on. Uniform patches hide this range, which is wider than the 2–5-fold gain of on-scalp sensors.
- The losses do not depend on the sensor distance, as Roos et al. found for their conservation factor.

## What these results do not show
- They use passive ball-and-stick cells without basal or oblique dendrites, current-based synapses, a spherical head,
  illustrative laminar boundaries and fold sizes, and a least-squares stand-in for the published inversions.
- They show that the published inferences depend on assumptions the circuit can break, not that the published
  conclusions are wrong.

## Next steps
1. **Fit the column to laminar recordings.** Choose synapse sites and timing so that the model's CSD matches measured
   laminar CSD of macaque V1 (the early layer IVC sink, then supragranular and infragranular sinks); then predict the
   MEG depth evidence of that fitted column, and run the published inversion (laMEG) on it.
2. **Grown morphologies.** Dipoles from grown arbors (N-phase) instead of ball-and-stick cells.
3. **Cerebellar circuit to OPM amplitude.** Microzone climbing-fibre volleys, parallel-fibre beams and changes of
   simple-spike rate (through their synaptic causes) on a folded sheet, with realistic numbers of cells, to predict
   the amplitude and timing that 11–49 posterior OPM channels can see, and how much cortical leakage the published
   sensor layouts allow (realistic head models through MNE-Python as an optional extra).
