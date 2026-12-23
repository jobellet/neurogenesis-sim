# Python API

Generated from the docstrings of the installed package.

## Development
```{eval-rst}
.. automodule:: neurogenesis.development
   :members: BodyPlan, Region, FixedPlacement, grow, region_of, knockout, tonic_current, register

.. automodule:: neurogenesis.development.parallel
   :members: set_workers, map_calls, grow_many

.. automodule:: neurogenesis.development.legacy_compiler
   :members: compile_plan_to_schedule, compile_plan_to_project
```

## Fitting and studies
```{eval-rst}
.. automodule:: neurogenesis.fitting
   :members: fit, evaluate, jacobian, identifiability_report, in_condition, register_metric, FitResult, HeldOutError

.. automodule:: neurogenesis.study
   :members: Study, StudyError, format_test
```

## Projects, Params and stages
```{eval-rst}
.. automodule:: neurogenesis.project.io
   :members: Project

.. automodule:: neurogenesis.project.schema
   :members: validate, migrate

.. automodule:: neurogenesis.params
   :members: Const, Gene, Field, Fit, Expr, param_from_dict, param_to_dict, resolve, collect_genes

.. automodule:: neurogenesis.stages.base
   :members: register_stage, Stage, run_schedule, schedule_cost

.. automodule:: neurogenesis.tissue
   :members: Tissue, SparseConnectivity
```

## Networks that go on growing
```{eval-rst}
.. automodule:: neurogenesis.lifelong
   :members: LivingNetwork, live
```

## Geometry and fields
```{eval-rst}
.. automodule:: neurogenesis.geometry
   :members: Box, Sphere, Ellipsoid, Cylinder, Sheet2D, CurvedSheet, Union, Difference, geometry_from_dict, register_geometry

.. automodule:: neurogenesis.fields.core
   :members: GridField, AnalyticField, LayerStackField, field_from_dict, register_field

.. automodule:: neurogenesis.fields.maps
   :members:
```

## Genomes, evolution, modules
```{eval-rst}
.. automodule:: neurogenesis.genome
   :members: get_gene, set_gene, to_unit, from_unit, to_json, from_json, guidance_genes, body_genes, field_genes, differentiation_genes, identity_genes, typed_guidance_genes

.. automodule:: neurogenesis.evolution
   :members: evolve, choose, audit, robust_value, seeds_of

.. automodule:: neurogenesis.evolution.strategies
   :members: evolve_es, shape, centred_ranks, zscores, antithetic, gradient, Adam

.. automodule:: neurogenesis.evolution.quality_diversity
   :members: evolve_qd, Archive, CMAEmitter

.. automodule:: neurogenesis.modules
   :members: Module, compose
```

## Spiking
```{eval-rst}
.. automodule:: neurogenesis.spiking.network
   :members: SNNNetwork, NeuronData, SynapseData

.. automodule:: neurogenesis.spiking.batch
   :members: simulate_counts

.. automodule:: neurogenesis.spiking.numba_backend
   :members: simulate, arrays

.. automodule:: neurogenesis.spiking.currents
   :members: t_current, t_decays, recovery_current

.. automodule:: neurogenesis.spiking.models
   :members: register_model

.. automodule:: neurogenesis.spiking.plasticity
   :members: STDPRule, HebbianRule, ThreeFactorRule

.. automodule:: neurogenesis.spiking.surrogate
   :members: run_differentiable

.. automodule:: neurogenesis.spiking.state
   :members: save_state, load_state, extend_state, network_fingerprint
```

## Cost
```{eval-rst}
.. automodule:: neurogenesis.cost
   :members: estimate, check, calibrate, memory_bytes, available_memory, CostError

```

## Analysis
Measurements on grown networks and their activity (layout and rules for new measures: [](layout.md)).
```{eval-rst}
.. automodule:: neurogenesis.analysis

.. automodule:: neurogenesis.analysis.cells
   :members: fi_curve

.. automodule:: neurogenesis.analysis.structure
   :members: nearest_neighbour_regularity, connection_lengths, within_group_fraction, modularity

.. automodule:: neurogenesis.analysis.criticality
   :members: summary, branching_mr, avalanches, powerlaw_fit, powerlaw_fit_xmin, crackling, branching_process

.. automodule:: neurogenesis.analysis.geometry
   :members: cvpca, participation_ratio, connectivity_dimensionality

.. automodule:: neurogenesis.analysis.connectome
   :members:

.. automodule:: neurogenesis.analysis.morphology
   :members:

.. automodule:: neurogenesis.analysis.receptive_fields
   :members:

.. automodule:: neurogenesis.analysis.extracellular
   :members:
```

## Interoperability
```{eval-rst}
.. automodule:: neurogenesis.interop.core
   :members: export_network, import_network, formats, register_format, ExportReport, require_simple, NotSimpleError

.. automodule:: neurogenesis.interop.dynamics
   :members: tau_ms, shift_from_tau, delay_ms, delay_ticks, lif_params, LIFParams

.. automodule:: neurogenesis.interop.sonata
   :members: export_sonata, import_sonata

.. automodule:: neurogenesis.interop.pynn
   :members: export_pynn

.. automodule:: neurogenesis.interop.neuroml
   :members: export_neuroml

.. automodule:: neurogenesis.interop.flat
   :members: FlatNetwork, flatten, burst_times

.. automodule:: neurogenesis.interop.compare
   :members: raster, spike_statistics, compare
```

## Data as fields, arbors and targets
```{eval-rst}
.. automodule:: neurogenesis.data.expression
   :members: read_expression_grid, expression_field, structure_centres, box_transform, fit_transform

.. automodule:: neurogenesis.data.morphologies
   :members: read_morphologies, from_neurom, from_navis, to_navis

.. automodule:: neurogenesis.data.recordings
   :members: Recording, read_nwb, from_neo, recording_targets, psth_target

.. automodule:: neurogenesis.analysis.spikes
   :members: raster, spike_statistics, psth
```

## Bridge
```{eval-rst}
.. automodule:: neurogenesis.bridge.ngb
   :members:
```
