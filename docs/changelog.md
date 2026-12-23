# Changelog

## Unreleased (December 2026)
- Exports to other simulators are for simple spiking networks only: point LIF neurons, drivers, one weight and one delay per
  synapse. A network with 3D dendrites, conductance synapses, another neuron model or an extra current is refused
  (`NotSimpleError`) and no longer written without them. `SNNNetwork.special` and `special_features()` hold these features, also
  in JSON and NPZ files.
- Circuit catalogue: five circuits that did not exist, invented author numbers and an invented DOI are removed. The remaining
  card is shown with its measured values. An ORCID is optional in a card.
- Early coupling (C20): stage `gap_junction_couple`, reciprocal excitatory synapses between neighbours in a
  developmental window. An approximation of gap junctions: spikes pass, subthreshold currents do not.
- Active dendrites (C29): neuron model `active_dendrite` (NMDA-like synapses with magnesium block, plateau potentials),
  `CaptureSignal`, and `run_plastic`, in which the cells' own plateaus drive `BTSPRule` and `ConsolidationRule`.
- `cluster_boutons` (C19): `placement` puts contacts on arbor compartments, `split` makes one synapse per contact.
- Delays (K4b): `arbor_synapses` and `import_connectome` use `max_delay` (default 255 ticks) instead of a fixed 31.
  Networks with longer paths keep their delays now; `max_delay=31` gives the old result.
- Probability rules in large projections (D2): `register("probability", name, pairs=fn)`; built-in rules unchanged.
- Development and simulation in turns (C26): `neurogenesis.lifelong` runs any stages between simulation blocks; cells keep
  their slot, the kernel state is carried over and the kernel is compiled once within the reserved size.
- Growth history of arbors (N6): `grow_arbors` option `record_growth`, `ArborStore.at_step`, `temporal_barcodes`,
  `temporal_barcode_distance` and the fit metric of that name.
- Receptive fields (E2): `neurogenesis.analysis.receptive_fields` and the fit metric `receptive_field`.
- Exports to PyNN (J4: NEST, NEURON, Brian 2) and NeuroML 2 (J5: jNeuroML): formats `pynn` and `neuroml` of
  `neurogenesis.interop`, with drivers as spike sources or replayed from a raster; `scripts/compare_simulators.py` compares
  the spike statistics of five routes with `lif_int` (J6). Correction: PyNN reads the SONATA circuits only after one change
  in `edge_types.csv` (`docs/integration/other-simulators.md`).
- Morphologies through NeuroM and navis (J7): `neurogenesis.data.read_morphologies`, `from_neurom`, `from_navis`, `to_navis`.
- Gene-expression grids as fields (J8): `neurogenesis.data.expression` (`expression_field`, `read_expression_grid`,
  `box_transform`, `fit_transform`, `structure_centres`) and the field operation `Transformed`.
- Recordings as fit targets (J9): `neurogenesis.data.recordings` (NWB, neo), `neurogenesis.analysis.spikes`, fit metrics
  `spike_statistic` and `psth_distance`. Targets of one evaluation share the simulation.
- EEG and grown arbors (J14): `sphere_eeg_lead_field` (potential on the scalp of a head of concentric shells),
  `arbor_dipoles` and `arbor_synaptic_dipoles` (dipole of each cell of an `ArborStore` from the place of its synapses).
- Docs networks (J12): the networks of four examples open in the 3D viewer from their docs pages; `?network=` centres and
  scales a network into view.
- Connection statistics (J10): `weight_distribution`, `triad_census` and `motif_ratios` in `analysis.connectome`; fit
  metrics `weight_distribution` and `motif`; `extract_fitting_targets(network=True)` and `compare_network_statistics`;
  validation assays can gate them (`{"readout": {"measure": "reciprocity"}}` raised `KeyError` before).
- Studies: `neurogenesis.study` and `python -m neurogenesis study`: a plan in a file (question, inventory, provenance of every
  number, fit set, held-out set, seeds), one test per version of a committed plan, and a log of every run
  (`docs/tutorials/studies.md`, `examples/studies/division_rounds`). `fit` and `jacobian` refuse targets marked
  `"held_out": true`; targets can be measured in a `condition` (a mutant: other genes, or stages left out).
- `refine_by_activity`: options `prune` (remove synapses on the activity just simulated) and `model` (any neuron model).
- `stochastic_wiring`: options `jump_radius` (axons spread locally) and `label_noise`; its memory estimate counts the
  random numbers of short chains correctly.
- `partner_select`: transmitter-receptor match with a pharmacology `profile` (P2). Receptor sign `"invert"` and the built-in
  profile `"receptor_sign"`, equal to the weight rule of that name.
- Demos: an evolved 1-D forager with hidden rules and a 2-D orchard with nested rules (`docs/demos.md`).

## Unreleased (November 2026)
- `neurogenesis.analysis.extracellular` (J14): the electric and magnetic signals of synaptic currents. Current dipoles
  of ball-and-stick cells (`cable_dipole`, `cable_currents`) and of reconstructed dendritic trees (`tree_currents`,
  `tree_membrane_area`), per-cell dipoles over time from spikes (`synaptic_dipoles`), MEG in a spherical head
  (`sphere_lead_field`, `sphere_meg`, Sarvas 1987) or a realistic head through MNE-Python (`mne_lead_field`, optional
  extra `meg`), laminar LFP and CSD (`point_source_potential`, `standard_csd`), the centre of the primary current from
  a CSD profile (`csd_current_centre`, exact for any tree), the single-patch depth comparison of laminar MEG
  (`depth_log_evidence`), the cancellation index and sensor caps; known-answer tests in `tests/test_extracellular.py`.
  Study `examples/meg_human_neurons.py` (`docs/use-cases/meg-laminar-human-neurons.md`): with 156 reconstructed human
  neurons in a realistic head, laminar MEG reports the centre of the intracellular current, not the depth of the
  input, with four controls.
- Docs: removed the "Open In Colab" badges from the tutorial and use-case pages. They pointed to `notebooks/*.ipynb`,
  which do not exist in the repository, so every badge was a broken link.
- Fix: in streamed growth (`grow_axons_streaming`), `expression_gradient` normalised each gene (`normalize="minmax"`)
  over the current chunk of source cells only, so the map depended on `chunk_size`. It now takes the range from the
  whole projection (`expression_src_all`); non-streamed growth is unchanged (`tests/test_expression_gradient.py`).
- `ligand_matching` target rule for `grow_axons`: receptor levels on source axons matched to a ligand gradient in the
  target, with competition for target space (relative signalling; Brown et al. 2000, Reber et al. 2004) blended with
  an absolute set-point balance (Gierer 1983), and an optional `reverse` term (a countergradient ligand on the axons).
  A knock-in of extra receptor in half of the axons duplicates the map, a small one collapses it where the endogenous
  gradient is steep (`tests/test_ligand_matching.py`). Inactive without its gene; existing networks unchanged. Streamed
  growth now also passes `expression_names` to guidance rules. `examples/retinothalamic.py --map-source ligand` builds
  its map with this rule.
- `stochastic_wiring` stage (C8): Markov-chain synapse remodelling with chemistry, competition and correlated
  activity (Tsigankov & Koulakov 2006, J Comput Neurosci), Numba-accelerated, deterministic
  (`tests/test_stochastic_wiring.py`).
- `refine_by_activity`: optional `waves.radius` (wave domains).
- `docs/RESEARCH_PROTOCOL.md`: draft research protocol for simulation studies, for the maintainer to approve.
- Ideas from related tools (GENESIS, Neurosim, the Neurosphere Simulator, a reward-STDP sandbox), all off by default;
  existing networks and assays unchanged:
  - `proliferate`: contact inhibition of division (`crowding_radius`, `crowding_k`, `crowding_min`), resting stem cells
    (`rest_channel`, `activation_prob`, `min_rest`, `rest_after_division`) and a division budget (`budget`,
    `budget_channel`, `budget_types`) (`tests/test_proliferate_options.py`).
  - Validation assays: `reset`, `order_check`, matched `control` with an effect gate, random `lesion` of cells or
    synapses (`tests/test_validation_checks.py`).
  - `neurogenesis.spiking.state`: versioned simulation state files (`save_state`, `load_state`, `extend_state`,
    `network_fingerprint`); pause / resume is bit-identical; a step towards C26 (design note in the roadmap).
  - `neurogenesis.analysis`: `spike_raster` (any input over time) and `step_convergence` (step-halving check of the float
    models); `hh` and `two_compartment` accept `n_substeps`; new model `hh_table` (tabulated gates).
  - Textbook-phenomena tests and a scoreboard of firing features per model (`docs/NEURON_MODELS.md`).
  - Viewer: `?network=<url>`, puzzle mode (`?hide=`), ARIA labels, an activity summary for screen readers, keyboard
    shortcuts.
  - Related-work page: GENESIS / MOOSE, Neurosim and the Neurosphere Simulator, with their references.
- Three generic mechanisms (C28): `random_projection` stage (random sparse convergence, optional fixed `plastic` mask),
  `BTSPRule` (plateau-driven, seconds-wide, weight-dependent bidirectional plasticity) and `ConsolidationRule` (fast + slow
  synaptic components with gated capture: tagging and capture). Off by default (`tests/test_convergence_and_synaptic_rules.py`).
- Front-page playground: thalamic axons now grow with the C27 options of `grow_arbors` instead of jumping to a target
  point. Layer-4 cells release a cue (`secrete_cue`); each axon heads for its chemoaffinity target, turns up the cue's
  gradient with an evolvable receptor gain (negative repels), switches from shaft to branching arbor at an evolvable
  arrival threshold, and makes synapses where its arbor meets cell bodies (`arbor_synapses`). Three genes (receptor
  gain, arrival threshold, arbor branching) replace the arbor spread σ; the page animates the grown nodes step by step.
  `NGJS.CueField` and `NGJS.growArbors` match Python (`tests/test_docs_playground.py`); playground statistics updated
  (`docs/getting-started/playground.md`).
- Fix: cell selectors given to `grow_arbors` (`cells`), `secrete_cue` (`cells`) and `refine_by_activity` (wave `cells`)
  through `run_schedule` arrive as `Const(dict)` and were ignored (every cell selected); they now select. `refine_by_activity`
  `sources` also accepts a {region, cell_type} selector (before: cell ids only). Projects that relied on the old behaviour
  get it back by omitting the selector (`tests/test_schedule_selectors.py`).
- Cues released by cells and two-phase arbor growth (C27): `secrete_cue` (`neurogenesis.stages.guidance`) makes selected
  cells (by type or ligand expression) or their arbor terminals sources of a `CueField` (exp(−r/λ), cell-list
  evaluation); `grow_arbors` gains `guidance` (several cues, per-cell receptor gains from expression, unit or relative
  gradient sensing) and a pathfinding → arbor switch at a target threshold (`target_field`, `arbor_*`,
  `confine_to_target`). Off by default; existing networks unchanged (`tests/test_cell_cues.py`). Rationale and
  references: `docs/background/cell-cues-and-target-recognition.md`.
- `neurogenesis.spiking.currents`: slow intrinsic currents without Hodgkin–Huxley gates, given to any model as external
  current: `t_current` (low-threshold burst current, integrate-and-fire-or-burst form) and `recovery_current` (one linear
  recovery variable: sag, resonance, adaptation). Zero with neutral parameters (`tests/test_currents.py`,
  `docs/NEURON_MODELS.md`).
- Neuromorphic Intermediate Representation (NIR) export and import (J3, `neurogenesis.interop.nir`):
  - `export_nir(net, path, **opts)` and `import_nir(path)` registered in `neurogenesis.interop` (`format="nir"`).
  - Translates integer LIF networks into NIR computation graphs using `nir.CubaLIF` nodes with continuous-time ODE parameters from the shared dynamics mapping.
  - Segregates Poisson / burster drivers into dedicated external input channels (`drivers="input"`) or drops them with explicit warnings (`drivers="drop"`).
  - Honest `ExportReport` telemetry detailing exact parameters, approximations (discretisation, missing refractory periods/delays), and dropped attributes.
  - Low-compute enforcement: dense weight matrices bounded at $N \le 2048$ cells ($O(N^2)$ scaling invariant).
  - Round-trip support reconstructing valid `SNNNetwork` instances from NIR graphs.
- Partner selection stage (C18, `partner_select` in `neurogenesis.stages.partner`, PR #89):
  - Recognition channels and transmitter-receptor compatibility filtering on candidate synapses.
- Configurable development: Project schema (A1), Tissue (A2), Params and stage scheduler (A3, A4), legacy plans
  compiled into schedules with identical networks (A5).
- Geometry (primitives, CSG, meshes, voxel masks) and fields (grids, analytic fields, layer stacks, operations, maps).
- Stage library C1–C12 (experimental; fix wave in progress).
- Cell list (D1) and sparse guidance (D2); online plasticity (E1).
- Bridge (`python -m neurogenesis.bridge`), NGB1 format, portable C kernel `nglif` with golden fixtures, macOS app.
- This documentation site.
- Analysis package `neurogenesis.analysis` (measures only, one module per kind: `cells`, `structure`, `criticality`;
  old imports kept): modularity, within-group fraction and synapse lengths; criticality measures (branching parameter
  by multistep regression, avalanche exponents with KS-chosen xmin, crackling scaling relation). Package layout page
  (grow / simulate / measure).
- `neurogenesis.spiking.numba_backend`: event-driven CPU kernel with the same `lif_int` spikes (optional extra `fast`).
- `express` weight matrices accept Genes; `arbor_synapses` `max_delay` and `axon_velocity_by_type`.
- `neurogenesis.analysis.geometry`: cross-validated PCA (`cvpca`), participation ratio, connectivity dimensionality.
- `neurogenesis.evolution.strategies.evolve_es`: evolution strategies on [0, 1] gene vectors, beside the island model
  (Salimans et al. 2017): one centre, antithetic variants evaluated on the same seeds, centred-rank or z-score shaping,
  SGD or Adam steps, frozen genes; the centre is evaluated every generation. Same `evaluate(genomes, seeds)` as
  `islands.evolve` (`tests/test_evolution_strategies.py`).
- Front page (J12, part): a browser playground that grows and evolves a toy cortical map with a JavaScript port of the
  toolbox (`docs/_static/ngjs/ng-core.js`: the `lif_int` kernel with spikes identical to Python, gene coding,
  `seeds_of`, `coactivity`, competitive elimination, 2D stages) and animates the founder and the champion through six
  stages (`docs/getting-started/playground.md`). It replaces the scripted animation, whose fitness curve and readout
  were drawn, not computed; the front-page code example now uses functions that exist and runs
  (`tests/test_docs_playground.py`), and the figure captions describe what the figures show.
- Fixes to the discovery platform (PR #107):
  - `set_gene` and `from_unit` again raise `KeyError` on a gene path missing from the genome (a misspelled gene no
    longer becomes a silent dead gene); `create=True` adds missing keys.
  - `collect_project_genes` and `collect_fits` include the `pharmacology` and `drugs` sections in `neurogenesis.params`
    itself, instead of `neurogenesis.fitting` replacing them at import (their result depended on whether `fitting` had
    been imported).
  - The 1.2.0 Project sections (`targets`, `compute_cost`, `provenance`) are fields of `Project`, instead of being
    patched in at validation time.
  - The duplicate catalogue card `cortical_alpha_microcircuit.json` is removed.
  - Viewer, live target score: the dominant frequency and the variability index are computed by the simulation worker
    at 1-ms resolution, in simulated time (`viz/src/sim/rhythm.ts`). Before, they came from one tick's spike count
    sampled once per display frame (about 20 simulated ms), with frequencies computed as if each sample were 1 ms.
    The E/I and arbor sliders scale the baseline adjacency weights instead of compounding on already-scaled ones.

## Earlier (0.1.0 baseline)
- Integer LIF kernel (`lif_int`) with bit-identical spikes in Python, JAX, the browser, and C (`nglif`); neuron models
  `two_compartment` and `hh`; calibrated cost estimates; `BodyPlan`, genomes, island evolution, and shareable modules;
  3D browser viewer.
- Release builds and installer packages for macOS, Windows, and Linux are built automatically on `v*` tags by
  `.github/workflows/release.yml` and `.github/workflows/avalonia-app.yml`.
