# What does laminar MEG measure? A test with real human neurons

**In one sentence:** laminar MEG reliably finds the depth of the *centre of the current inside neurons*, but that
depth is often not the layer where the input arrives, so reading laminar MEG as "which layer received input" needs a
model of the neurons, which this toolbox provides.

Code: `examples/meg_human_neurons.py` (data by manifest: `examples/datasets/allen-human-morphologies.json`).
Results: `meg-human-neurons-results.json`. Functions: `neurogenesis.analysis.extracellular`.

## 1. The question
Szul et al. (2026, Nat Commun 17:10128) compare MEG source models placed at 11 depths of the cortex and report which
depth fits best. In human V1 they find "granular" (layer IV) evidence around 60 ms, then "supragranular" (layers
I–III) evidence at the peak of the response (79–104 ms), and read this as thalamic input to layer IV followed by
processing in the upper layers.

MEG does not see synapses. It sees the electric current **inside** neurons: a synaptic current enters the cell at
the synapse and flows along the dendrites to where it leaves through the membrane, mostly near the cell body. So we ask:

- What depth does the laminar MEG method actually report?
- Is it the layer that received the input?

## 2. What we did
1. **Real human neurons.** 156 neurons with fully traced dendrites from the Allen Cell Types Database (human cortex:
   69 layer 2/3, 13 layer 4, 20 layer 5 and 8 layer 6 pyramidal-type cells, and 46 interneurons). The toolbox reads
   them (`neurogenesis.arbors.read_swc`).
2. **Placed in a V1 column.** Each neuron sits at the depth of its layer in a 2.3 mm thick V1 column, with its apical
   dendrite along the column, and keeps its relative extent across the cortex.
3. **Input to one layer at a time.** Synapses are spread evenly over all dendritic membrane in that layer.
4. **Current physics.** The toolbox solves the passive cable equations on each traced tree (`tree_currents`), with
   membrane values measured in human neurons (Eyal et al. 2016, eLife). This gives the current in every dendritic
   piece.
5. **Realistic head.** The same currents are placed in V1 of the fsaverage brain, with a 3-layer head model and 275
   MEG sensors (MNE-Python, `mne_lead_field`).
6. **The published method.** We run the depth comparison of Szul et al.: 11 depth surfaces, one source patch per
   surface, the best-fitting surface wins (`depth_log_evidence`).

```{figure} ../_static/media/meg-human-fig1_neuron.png
:width: 90%

One human layer 5 neuron in a V1 column. Red: dendrites receiving the input. Arrow: the current flows towards the
cell body. Blue bar: the centre of the current. Input to layer II/III (left) has its centre in layer IV; input to
layer IV (right) has its centre below the cell body, because the current leaves mostly through the large basal
dendrites.
```

## 3. Controls: why a result cannot be blamed on the simulation
| Control | Question | Result |
|---|---|---|
| **A. The method works** | Data made exactly as the method assumes (a source patch on one depth surface): is the right surface found? | Yes: 100 % without noise, 96 % at 20 dB, 46 % at 10 dB, 23 % at 0 dB (chance: 9 %). |
| **B. The summary is accurate** | Is the field of every dendritic piece of a neuron (averaged over orientations, as in a population) the same as one source at the current centre? | Yes: median error 0.2 %, worst 0.5 % (11 neuron–input pairs). |
| **C. Robust to uncertain cell properties** | Do the results change when membrane resistance, internal resistance, spines and frequency (0, 20, 80 Hz) vary? | No lamina changes for any cell class and input (one case sits on the V/VI border). |
| **D. Physics, no model** | Is the "current centre" a property of the model? | No: for any tree, it equals the second moment of the current source density divided by twice its first moment (exact identity, tested on random trees). It can be measured with a laminar probe. |

```{figure} ../_static/media/meg-human-fig2_positive_control.png
:width: 50%

Control A. Dashed line: chance.
```

## 4. Results
**MEG reports the centre of the current, not the input layer.** For 329 neuron–input pairs, the depth MEG chooses (20
dB) lies a median 47 µm from the current centre (90 % within 143 µm). It falls in the same layer as the current centre
in 86 % of cases, but in the layer of the input in only 42 %.

```{figure} ../_static/media/meg-human-fig3_physics_control.png
:width: 95%

Left: depth chosen by MEG against the current centre (each dot a neuron with input to one layer). Right: depth
chosen by MEG for each input layer; red lines are the layer's boundaries.
```

**Where the current centre lies for each input** (median over neurons; all hold under every variation of control C):

| Input to | onto | Current centre in | Neurons | Dipole per unit input |
|---|---|---|---|---|
| layer II/III | layer 5 cells (apical dendrite) | **layer IV** | 13 of 13 | large (−304 nA·m/mA) |
| layer IV | layer 5 cells | **layer V** | 15 of 20 | large (−130) |
| layer IV | layer 6 cells | **layer V** | 5 of 5 | large (−229) |
| layer II/III | layer 4 pyramidal-type cells | **layer IV** | 10 of 12 | large (−154) |
| layer IV | layer 4 pyramidal-type cells | layer IV | 9 of 13 | small (+20) |
| layer II/III | layer 2/3 cells | layer II/III | 65 of 69 | small (+28) |
| any layer | interneurons | – | 46 | about zero (closed field) |

```{figure} ../_static/media/meg-human-fig4_classes.png
:width: 90%

For each cell class (columns) and input layer: red bar, the layer receiving the input; blue dot, the centre of the
current (median and quartiles).
```

Three rules come out of this:

1. **The current centre lies between the synapses and the cell body.** Input to the apical dendrite of a deeper
   cell appears about one layer deeper than where it arrived.
2. **Those inputs dominate MEG.** Inputs far from the cell body give 4–10 times larger dipoles than inputs near
   it, and interneurons give almost none.
3. **Layer I input is placed at the top of layer II/III** (0.10 of the thickness, against a boundary at 0.08). That
   difference is too small to resolve, so we draw no conclusion from it.

```{figure} ../_static/media/meg-human-fig5_robustness.png
:width: 90%

Control C. Median current centre for six cell–input pairs under eight membrane settings.
```

## 5. What this means for "granular evidence at 60 ms" in human V1
Human timing, from human recordings only:

```{figure} ../_static/media/meg-human-fig6_human_timing.png
:width: 95%

First responses in human V1: MEG 37–50 ms (Inui et al. 2006; the P50m), ECoG about 50 ms (Regev et al. 2018, one
patient), EEG C1 onset about 55 ms and peak about 90 ms (Di Russo et al. 2002). We found no invasive laminar
recordings with timing in human V1. The laminar MEG results of Szul et al. are shown in orange.
```

- "Granular" MEG evidence means a current centred in layer IV. In human neurons this comes from **input to layer
  II/III onto layer 5 cells**, or from **input to layer II/III or IV onto layer 4 pyramidal-type cells**.
- Thalamic input to layer IV **onto layer 5 or 6 cells** appears in **layer V**, not layer IV.
- Thalamic input to the **spiny stellate cells of layer IVC** (not in the data; their dendrites spread in all
  directions) would give almost no MEG signal.
- 60 ms is 10–25 ms after the first human V1 responses, so timing alone cannot separate "thalamic input to layer IV"
  from "a second step in layers II/III".

**Conclusion:** granular evidence at 60 ms is compatible with thalamic input to layer IV, but it is not evidence for
it. Other inputs produce the same reading.

## 6. Limits
- The neurons come from human temporal and frontal cortex, not V1. Brain slices cut many long apical dendrites: only
  2 of 20 layer 5 cells reach layer I. Layer I input is therefore under-represented, but the rules above are per cell.
- Passive membranes. Active dendritic currents, such as calcium spikes in layer 5 tufts, are not included.
- One head (fsaverage) and one V1 patch. The depth comparison uses the exact log evidence of the same model family
  instead of the published SPM software.
- How the classes combine in a population depends on cell densities that are only approximate. Inputs to layers
  II/III, IV and V partly cancel across classes, so that part is illustrative (see the results file).

## 7. Next step: a test with laminar recordings
Control D gives a direct experimental test that needs no human timing. From any laminar probe recording (for
example in macaque V1), the toolbox function `csd_current_centre` turns the CSD profile into the depth laminar MEG
would report, millisecond by millisecond. This can be compared with which layers receive input, judged from the same
recording.
