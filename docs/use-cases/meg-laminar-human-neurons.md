# What does laminar MEG measure? A test with real human neurons

**In one sentence:** the depth that laminar MEG reports is the centre of the current inside neurons (median 70 µm
away), not the depth where the input arrives (median 170 µm, up to 400 µm away). Reading laminar MEG as "which
layer received input" therefore needs a model of the neurons, and this toolbox provides one.

Code: `examples/meg_human_neurons.py` (data by manifest: `examples/datasets/allen-human-morphologies.json`).
Results: `meg-human-neurons-results.json`. Functions: `neurogenesis.analysis.extracellular`.

## 1. The question
Laminar MEG (Bonaiuto et al. 2018, NeuroImage 167:372; Szul et al. 2026, Nat Commun 17:10128) compares source models
placed at different depths of the cortex and reports the depth that fits best. Results are read as "which layer was
active", for example "granular, then supragranular" in visual cortex.

MEG does not see synapses. It sees the electric current **inside** neurons: a synaptic current enters at the synapse
and flows along the dendrite to where it leaves through the membrane, mostly near the cell body. So we ask:

- What depth does the method actually report?
- Is it the depth of the input?

## 2. What we did, and how the toolbox was used
1. **Real human neurons.** 156 neurons with fully traced dendrites from the Allen Cell Types Database (69 layer 2/3,
   13 layer 4, 20 layer 5 and 8 layer 6 pyramidal-type cells, and 46 interneurons), mostly from the human middle
   temporal gyrus. Read with `neurogenesis.arbors.read_swc`.
2. **One area throughout.** Each neuron sits at its own recorded depth, unscaled, in a column of the same area. The
   laminar boundaries come from the recorded soma depths: I 0–0.07, II/III 0.07–0.42, IV 0.42–0.54, V 0.54–0.71,
   VI 0.71–1 of the thickness.
3. **Input to one layer at a time.** Synapses are spread evenly over all dendritic membrane in that layer.
4. **Current physics.** The passive cable equations are solved on each traced tree (`tree_currents`), with membrane
   values measured in human neurons (Eyal et al. 2016, eLife). This gives the current in every dendritic piece.
5. **Realistic head.** The currents are placed in a 3.1 mm thick patch of the middle temporal gyrus of the fsaverage
   brain, with a 3-layer head model and 275 MEG sensors (MNE-Python, `mne_lead_field`).
6. **The published method.** 11 depth surfaces, one source patch per surface, the best fit wins
   (`depth_log_evidence`).

```{figure} ../_static/media/meg-human-fig1_neuron.png
:width: 90%

A human layer 5 neuron at its recorded depth. Red: dendrites receiving the input. Blue bar: the centre of the
current. Input to layer II/III (left) is centred in layer IV, on its way to the cell body. Input near the cell body
(right) is centred higher than the input, because the current leaves through the long apical dendrite.
```

## 3. Controls: why the result cannot be blamed on the simulation
| Control | Question | Result |
|---|---|---|
| **A. The method works** | Data made exactly as the method assumes (a patch on one depth surface): is the right surface found? | Yes: 100 % without noise, 96 % at 20 dB, 47 % at 10 dB, 22 % at 0 dB (chance 9 %). |
| **B. The summary is accurate** | Is the field of every dendritic piece (averaged over orientations, as in a population) equal to that of one source at the current centre? | Yes: median error 0.2 %, worst 0.8 % (9 neuron–input pairs). |
| **C. Robust to uncertain cell properties** | Does the main rule survive changes in membrane resistance, internal resistance, spines and frequency (0, 20, 80 Hz)? | Yes: it holds in 92–100 % of neurons under every setting. |
| **D. Physics, not model** | Is the "current centre" a property of the model? | No. For any neuron it equals the second moment of the current source density divided by twice its first moment: an exact identity, tested on random trees, and measurable with a laminar probe (`csd_current_centre`). |

```{figure} ../_static/media/meg-human-fig2_positive_control.png
:width: 50%

Control A. Dashed line: chance.
```

## 4. Results
**MEG reports the centre of the current, not the depth of the input.** Over 331 neuron–input pairs at 20 dB:

| Distance from the depth chosen by MEG to... | median | 90 % of cases within |
|---|---|---|
| the centre of the current | 70 µm | 191 µm |
| the depth of the input | 170 µm | 419 µm |

MEG picks the lamina of the current centre in 82 % of cases and the lamina of the input in 45 %. The 11 surfaces are 308 µm apart, so
even a perfect method is off by up to 154 µm (median about 77 µm): the 70 µm distance to the centre is that rounding.

```{figure} ../_static/media/meg-human-fig3_physics_control.png
:width: 95%

Each dot is one human neuron with input to one layer. Left: depth chosen by MEG against the centre of its current.
Right: against the depth of its input.
```

**The rule.** For input onto the apical dendrite, more than 150 µm above the cell body, the current centre lies
between the input and the cell body in 91 % of 122 neuron–input pairs, a median 227 µm from the input (quartiles
152–302 µm). Input near the cell body moves the other way, about 200 µm towards the surface, because the current
leaves through the apical dendrite.

| Input | onto | Input depth | Current centre | Cell body | Centre between input and cell body |
|---|---|---|---|---|---|
| layer I | layer 2/3 cells | 0.04 | 0.10 | 0.17 | 57 of 57 |
| layer II/III | layer 4 cells | 0.37 | 0.42 | 0.51 | 13 of 13 |
| layer II/III | layer 5 cells | 0.36 | 0.45 | 0.56 | 15 of 15 |
| layer IV | layer 6 cells | 0.49 | 0.61 | 0.77 | 4 of 4 |
| layer V (near the cell body) | layer 5 cells | 0.59 | 0.53 | 0.58 | no: 185 µm towards the surface |
| layer II/III (near the cell body) | layer 2/3 cells | 0.17 | 0.10 | 0.18 | no: 216 µm towards the surface |

Depths are fractions of the 3.1 mm thickness, medians over neurons. In each class, apical inputs give 3–8 times
larger dipoles than inputs near the cell body (140–260 against 20–70 nA·m per mA of input).

```{figure} ../_static/media/meg-human-fig4_classes.png
:width: 90%

For each cell class and input layer: red bar, the layer receiving the input; blue dot, the centre of the current
(median and quartiles).
```

```{figure} ../_static/media/meg-human-fig5_robustness.png
:width: 90%

Control C. Median current centre for six cell–input pairs under eight membrane settings.
```

## 5. What this means
- Once control B holds (a population of neurons acts as a dipole patch at its current centre), that laminar MEG finds
  the centre is close to a mathematical consequence. The two real findings are the size of the gap between input and
  current centre in human neurons (150–350 µm for apical inputs, robust to membrane uncertainty), and that the
  published method resolves the centre to its surface spacing at realistic SNR in a realistic head.
- A laminar MEG result is a statement about **where current flows inside neurons**. That is a real and useful
  measurement, and the method finds it well at good SNR.
- To turn it into "which layer received input", one needs to know which cells receive the input and their shape. Input
  arriving on apical dendrites appears one or more hundred micrometres deeper than where it arrived; input near cell
  bodies appears higher.
- With `csd_current_centre`, any laminar probe recording gives the depth laminar MEG would report, millisecond by
  millisecond. This links invasive laminar recordings and non-invasive laminar MEG directly, without a model.

## 6. In real recordings: mouse V1, no model
The human-neuron model predicts that input arriving near the cell bodies of cells with symmetric current flow is
nearly invisible to MEG. Control D makes this testable in recordings: from a laminar CSD spanning the cortex, the
dipole (what MEG sees) and the symmetric, MEG-blind part (the quadrupole) are computed directly.
`examples/laminar_csd_mouse_v1.py` does this on the Allen Brain Observatory Visual Coding Neuropixels data (Siegle et
al. 2021; DANDI 000021): flash-evoked LFP of primary visual cortex in 23 sessions (7 others have no atlas position or too few cortical channels), CSD at 40 µm, layers of each channel
from the mouse brain atlas. The rules were fixed before running all sessions, and every result holds under four
settings (3- or 5-point or no smoothing; onset threshold 5 or 8 baseline SD).

| Measure | Result (range over the four settings) |
|---|---|
| first sink | 35–38 ms, in layer 4 or deep layer 2/3 (21–23 of 23 sessions) |
| at that time: the symmetric (MEG-blind) part | median z 6.3–12.2, significant in 87–100 % of sessions |
| at that time: the dipole (what MEG sees) | median z 1.4–2.2, significant in 4–43 % of sessions |
| first visible dipole | 14–18 ms (median) after the first sink; never before it (0 % of sessions); none at all in 1–8 sessions |
| at the dipole's peak: MEG depth in the layer of the strongest sink | in 13–30 % of sessions |

```{figure} ../_static/media/meg-mouse-v1-csd.png
:width: 100%

Left: CSD averaged over sessions on a normalised cortical depth (red: sinks): the first sink in layer 4 has sources
just above and below it. Middle: z-scores of the symmetric part and of the dipole (median over sessions). Right: delay
from the first sink to a visible dipole. Results: `meg-mouse-v1-csd-results.json`.
```

So in real cortex, the first thalamocortical input is a balanced pattern that MEG barely sees, and the signal MEG
does see starts about 15 ms later. The layer of the strongest sink at the dipole peak, and the time of that peak,
depend on the analysis settings, so no claim is made about them.

## 7. Limits
- The recordings are from mouse, whose cortex (0.9 mm) and timing differ from human; the physics is the same.
- Mostly one area (human middle temporal gyrus); cortical areas with very different layers, such as V1 with its
  thick, subdivided layer IV and spiny stellate cells, need their own neurons.
- Brain slices cut many long apical dendrites (2 of 20 layer 5 cells reach layer I), so the most distal inputs are
  under-represented.
- Passive membranes: active dendritic currents (e.g. calcium spikes in layer 5 tufts) are not included.
- One head (fsaverage) and one cortical patch. The depth comparison uses the exact log evidence of the same model
  family instead of the published SPM software.

## 8. Next step
Apply `csd_current_centre` to laminar recordings that span the whole cortical depth (the currents must sum to zero
over the probe; the function reports this as `balance`), with known contact spacing and layer assignment. This predicts
the laminar MEG result of a response whose input layers are known from the same recording.
