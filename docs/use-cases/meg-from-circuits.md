# Expected MEG of circuits: laminar depth and folded sheets

**Status (2026-12-01):** tools, the human-neuron study {doc}`meg-laminar-human-neurons`, and three simpler examples
(`examples/meg_v1_laminar.py`, `examples/meg_laminar_depth.py`, `examples/meg_folded_sheet.py`). Nothing is fitted to
recordings yet.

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

## Laminar MEG with real human neurons
The main study is {doc}`meg-laminar-human-neurons`: 156 reconstructed human neurons, a realistic head and four
controls. It shows that laminar MEG reports the centre of the current inside neurons, not the layer receiving input.
(An earlier version with ball-and-stick cells and macaque timing, `examples/meg_v1_laminar.py`, is kept as an example
of the tools; its timing should not be compared with human data.)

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
