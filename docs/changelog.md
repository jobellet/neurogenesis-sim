# Changelog

## Unreleased (November 2026)
- J14, what laminar MEG measures (`examples/meg_human_neurons.py`, `docs/use-cases/meg-laminar-human-neurons.md`):
  `tree_currents` and `tree_membrane_area` (passive currents of reconstructed dendritic trees), `csd_current_centre`
  (the depth laminar MEG reports, from a CSD profile; exact for any tree). On 156 human neurons (Allen Cell Types
  Database, by manifest) in a realistic head, the published depth comparison reports the centre of the intracellular
  current (median 47 µm away at 20 dB) and the lamina of the input in only 42 % of cases; four controls (the method
  on its own model, whole-tree versus centre fields, membrane variations, the CSD identity).
- J14, V1 laminar MEG with a known ground truth (`examples/meg_v1_laminar.py`, `docs/use-cases/meg-from-circuits.md`):
  `cable_currents` (segment primary currents and node transmembrane currents, optional basal dendrite),
  `point_source_potential`, `standard_csd`, `mne_lead_field` (realistic heads through MNE-Python, optional extra
  `meg`; equal to `sphere_lead_field` on a sphere) and `depth_log_evidence`; ball-and-stick cells with macaque-like
  timing, an example of the tools (its timing is not comparable with human data).
- `neurogenesis.analysis.extracellular` (J14): current dipoles of synaptic currents along passive ball-and-stick
  dendrites (`cable_dipole`), per-cell dipoles over time from spikes (`synaptic_dipoles`), the MEG field in a
  spherical head (`sphere_lead_field`, `sphere_meg`, Sarvas 1987), the cancellation index (`cancellation_index`) and
  sensor caps (`cap_sensors`); known-answer tests in `tests/test_extracellular.py`. Exploratory examples
  `meg_laminar_depth.py` and `meg_folded_sheet.py` check published claims on laminar and cerebellar MEG
  (`docs/use-cases/meg-from-circuits.md`): in a ball-and-stick column, layer I input is placed in lamina II/III and
  layer IV input is nearly silent; on a folded sheet, a microzone-shaped strip cancels as much as a uniform patch,
  while a beam along a fold ranges from almost nothing to 1.4 times the flat-sheet field.
- Docs: removed the "Open In Colab" badges from the tutorial and use-case pages. They pointed to `notebooks/*.ipynb`,
  which do not exist in the repository, so every badge was a broken link.
- Fix: in streamed growth (`grow_axons_streaming`), `expression_gradient` normalised each gene (`normalize="minmax"`)
  over the current chunk of source cells only, so the map depended on `chunk_size`. It now takes the range from the
  whole projection (`expression_src_all`); non-streamed growth is unchanged (`tests/test_expression_gradient.py`).
- `ligand_matching` target rule for `grow_axons`: receptor levels on source axons matched to a ligand gradient in the
  target, with competition for target space (relative signalling; Brown et al. 2000, Reber et al. 2004) blended with
  an absolute set-point balance (Gierer 1983). A knock-in of extra receptor in half of the axons duplicates the map, a
  small one collapses it where the endogenous gradient is steep (`tests/test_ligand_matching.py`). Inactive without
  its gene; existing networks unchanged. Streamed growth now also passes `expression_names` to guidance rules.
- `examples/retinothalamic.py --map-source ligand [--competition c]`: the map from `ligand_matching` (EphA + EphA3 /
  EphB against relay ephrin gradients), with two knock-in conditions, EphA3ki and EphA3het, and knock-in metrics
  (`r_x` per population, nasal / temporal offsets). The knock-in duplicates the map; no collapse with the model's
  shallow EphA gradient (`docs/use-cases/retinothalamic.md`). The `B` and `expression` projects are unchanged.
- `examples/retinocollicular_knockin.py` and the dataset manifest `examples/datasets/hjorth2015-retinalmap.json`
  (RetinalMap, Hjorth et al. 2015, ModelDB 183251, GPL-2.0, fetched, not copied): measured mouse Eph / ephrin
  gradients, `ligand_matching` through `grow_axons`, termination zones compared with the WT, Isl2-EphA3 ki/ki and ki/+
  data. With competition, WT RMSE 0.027 and a duplicated ki/ki map; the two maps are too far apart and the ki/+
  collapse point comes too late (0.96 against 0.76) at every competition value
  (`docs/use-cases/retinocollicular-knockin.md`).
- `ligand_matching`: optional `reverse` term (axons ranked by `R − w·A`, a countergradient ligand on the axons;
  relative matching only). Pre-registered test in the knock-in comparison
  (`docs/hypotheses/2026-11-29-retinocollicular-reverse.md`): it narrows the knock-in gaps in every seed and lowers
  the knock-in errors, but does not give the ki/+ collapse point at any weight.
- `stochastic_wiring` stage (C8): Markov-chain synapse remodelling with chemistry, competition and correlated
  activity (Tsigankov & Koulakov 2006); knock-in example `--model energy` with the published parameters. With nothing
  tuned, the ki/+ collapse point appears (0.71 in 10 of 10 seeds; data 0.76); the nasal gaps are too wide and the WT
  map is shifted (`docs/use-cases/retinocollicular-knockin.md`).
- Knock-in example: `--sc-outline`, `--reverse-strength`, `--phenotypes`, `--seed-start`. Planned fit
  (`docs/hypotheses/2026-11-29-retinocollicular-fit-plan.md`): outline plus reverse signalling (strength 90, fitted on
  WT and ki/ki) halves the WT error and lowers the held-out ki/+ error, but predicts the collapse point too early
  (0.60; data 0.76).
- Knock-in example: `--elife` (retinal ephrin-A shapes from the qPCR source data of eLife 2020;9:e59754, manifest
  `examples/datasets/elife2020-59754-fig1.json`, CC BY 4.0, fetched, not copied) and `--scale ki_dose_span=...`.
  Planned fit 2 (`docs/hypotheses/2026-11-29-retinocollicular-fit-plan-2.md`): keeping the ki/ki maps apart chose
  reverse strength 360 and dose 0.55; the ki/+ nasal gap then matches the data (0.20; data 0.18), but the WT map is
  worse and the collapse point too late (0.90; data 0.76).
- `docs/RESEARCH_PROTOCOL.md`: draft research protocol for simulation studies, for the maintainer to approve.
- `refine_by_activity`: optional `waves.radius` (wave domains). Knock-in example `--refine baseline|activity` (broad
  projection, then local waves, STDP and competitive elimination). Pre-registered test
  (`docs/hypotheses/2026-11-29-retinocollicular-activity.md`): refinement keeps and sharpens the WT map but does not
  pull the ki/+ maps together; the collapse point does not move (9 of 10 seeds).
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
