"""Analysis: measurements on grown networks and their activity. Nothing here grows, changes or simulates a network
for its own sake; functions take a tissue, a network, positions, connectivity arrays or recorded activity and return
numbers.

Layout (one module per kind of measure; add new measures to the matching module or a new one here):

- `cells`: single-cell responses (frequency-current curves);
- `structure`: anatomy and wiring (mosaic regularity, connection lengths, modules);
- `criticality`: statistics of population activity (branching parameter, avalanches, scaling relations);
- `geometry`: geometry of representations and connectivity (cross-validated PCA, participation ratio);
- `connectome`: statistical connectome measures (degrees, reciprocity, distance and common-neighbour dependence,
  directed simplices);
- `receptive_fields`: size, shape and map order of the cells' receptive fields, from wiring or from responses to spots;
- `spikes`: rates, interval regularity, pairwise correlations and event histograms of spike rasters;
- `morphology`: arbor morphometry (morphometrics, Sholl profiles, TMD barcodes, persistence images);
- `extracellular`: current dipoles of synaptic currents and their MEG field in a spherical head (cable dipoles,
  Sarvas lead fields, cancellation index).

Development lives in `neurogenesis.stages` / `neurogenesis.development`, simulation in `neurogenesis.spiking`
(see docs/reference/layout.md).
"""
from . import cells, connectome, criticality, extracellular, geometry, morphology, receptive_fields, spikes, structure
from .cells import fi_curve, spike_raster, step_convergence
from .structure import connection_lengths, modularity, nearest_neighbour_regularity, within_group_fraction

__all__ = ["cells", "connectome", "criticality", "extracellular", "geometry", "morphology", "receptive_fields", "spikes", "structure", "fi_curve", "spike_raster", "step_convergence", "nearest_neighbour_regularity", "connection_lengths",
           "within_group_fraction", "modularity"]
