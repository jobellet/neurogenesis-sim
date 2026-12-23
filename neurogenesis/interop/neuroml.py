"""NeuroML 2 export (roadmap task J5): the network file and a LEMS file that simulates it.

`export_network(net, "neuroml", "out")` writes `out/network.net.nml` with libNeuroML (`pip install libNeuroML`), checked with
its validator, and `out/LEMS_network.xml`, which runs it and records every spike::

    pip install pyneuroml                            # brings jNeuroML; needs Java
    pynml out/LEMS_network.xml -nogui                # or -neuron, -netpyne, ... to translate it

Cells with the same parameters form one population of `IF_curr_exp` cells (the exponential current-based LIF of the NeuroML
core types, equal to the translation of `neurogenesis.interop.dynamics`; `iafRefCell` has the same equation, with a
conductance in place of tau_m), with `expCurrSynapse` synapses and connections with weight (nA) and delay. Spike sources
(`neurogenesis.interop.flat`) are `SpikeSourcePoisson` and `spikeArray` components. NeuroML 2: Cannon et al. 2014, Front
Neuroinform 8:79. Options: `replay`, `ticks` (as for PyNN; also the length of the simulation in ms) and `timestep` (ms).
The file is XML: about 150 bytes per synapse.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..spiking.network import SNNNetwork
from .core import ExportReport, register_format, require
from .dynamics import DEFAULT_C_M, DEFAULT_E_L, DEFAULT_MV_PER_UNIT
from .flat import PARAMS, flatten, report


def export_neuroml(net: SNNNetwork, path: Path, replay: Optional[np.ndarray] = None, ticks: int = 1000, timestep: float = 0.05,
                   mV_per_unit: float = DEFAULT_MV_PER_UNIT, E_L: float = DEFAULT_E_L, C_m: float = DEFAULT_C_M,
                   validate: bool = True) -> ExportReport:
    """Writes the network and its LEMS simulation into directory `path`; raises if the validator refuses the file."""
    nml = require("neuroml", "neuroml")
    require("neuroml.writers", "neuroml")
    f = flatten(net, replay, ticks, mV_per_unit, E_L, C_m)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    doc = nml.NeuroMLDocument(id="network", notes="Written by neurogenesis-sim (neurogenesis.interop.neuroml). Position unit: "
                                                  "the toolbox's space unit, written as um.")
    network = nml.Network(id="net")
    doc.networks.append(network)
    where: Dict[int, Tuple[int, int]] = {}                    # neuron -> (population, place in it)
    populations: List[Tuple[str, str, np.ndarray]] = []
    synapse_of: List[str] = []

    def populate(name: str, component: str, ids: np.ndarray, synapse: str = "") -> None:
        pop = nml.Population(id=name, component=component, type="populationList", size=len(ids))
        for k, i in enumerate(ids.tolist()):
            x, y, z = (round(float(v), 6) for v in f.positions[i])
            pop.instances.append(nml.Instance(id=k, location=nml.Location(x=x, y=y, z=z)))
            where[i] = (len(populations), k)
        network.populations.append(pop)
        populations.append((name, component, ids))
        synapse_of.append(synapse)

    values = np.stack([f.params[k] for k in PARAMS], axis=1) if len(f.cells) else np.zeros((0, len(PARAMS)))
    kinds, kind = np.unique(values, axis=0, return_inverse=True)
    kind = np.asarray(kind).ravel()
    taus = sorted(set(kinds[:, PARAMS.index("tau_syn")].tolist()))
    for k, tau in enumerate(taus):
        doc.exp_curr_synapses.append(nml.ExpCurrSynapse(id=f"syn_{k}", tau_syn=tau))
    for k, row in enumerate(kinds):
        p = dict(zip(PARAMS, row.tolist()))
        doc.IF_curr_exp.append(nml.IF_curr_exp(
            id=f"cell_{k}", cm=p["cm"], i_offset=0.0, tau_syn_E=p["tau_syn"], tau_syn_I=p["tau_syn"], v_init=p["v_rest"],
            tau_m=p["tau_m"], tau_refrac=p["tau_refrac"], v_reset=p["v_reset"], v_rest=p["v_rest"], v_thresh=p["v_thresh"]))
        populate(f"cells_{k}", f"cell_{k}", f.cells[kind == k], f"syn_{taus.index(p['tau_syn'])}")
    for hz in np.unique(f.rate_hz[f.rate_hz > 0]):
        k = len(doc.SpikeSourcePoisson)
        doc.SpikeSourcePoisson.append(nml.SpikeSourcePoisson(id=f"poisson_{k}", start="0ms", duration=f"{float(ticks)}ms",
                                                            rate=f"{hz}Hz"))
        populate(f"drivers_{k}", f"poisson_{k}", f.poisson[f.rate_hz == hz])
    for i, times in sorted(f.trains.items()):
        array = nml.SpikeArray(id=f"train_{i}")
        for k, t in enumerate(times.tolist()):
            array.spikes.append(nml.Spike(id=k, time=f"{t}ms"))
        if len(times):                                        # a silent source needs no component
            doc.spike_arrays.append(array)
            populate(f"trains_{i}", f"train_{i}", np.asarray([i]))

    if not populations:
        raise ValueError("a NeuroML network needs at least one cell or one source that spikes")
    size = len(populations)
    known = np.full(len(f.neuron), -1, np.int64)
    place = np.zeros(len(f.neuron), np.int64)
    for i, (p, k) in where.items():
        known[i], place[i] = p, k
    keep = (known[f.pre] >= 0) & (f.weight != 0)
    pre, post, weight, delay = f.pre[keep], f.post[keep], f.weight[keep], f.delay[keep]
    pair = known[pre] * size + known[post]
    order = np.argsort(pair, kind="stable")
    for block in np.split(order, np.flatnonzero(np.diff(pair[order])) + 1) if len(order) else []:
        a, b = divmod(int(pair[block[0]]), size)
        (pa, ca, _), (pb, cb, _) = populations[a], populations[b]
        projection = nml.Projection(id=f"{pa}_to_{pb}", presynaptic_population=pa, postsynaptic_population=pb,
                                    synapse=synapse_of[b])
        for k, s in enumerate(block.tolist()):
            projection.connection_wds.append(nml.ConnectionWD(
                id=k, pre_cell_id=f"../{pa}/{place[pre[s]]}/{ca}", post_cell_id=f"../{pb}/{place[post[s]]}/{cb}",
                weight=float(weight[s]), delay=f"{delay[s]}ms"))
        network.projections.append(projection)

    file = path / "network.net.nml"
    nml.writers.NeuroMLWriter.write(doc, str(file))
    if validate:
        from neuroml.utils import validate_neuroml2
        validate_neuroml2(str(file))
    selections = "\n".join(f'            <EventSelection id="{i}" select="{name}/{k}/{component}" eventPort="spike"/>'
                           for name, component, ids in populations for k, i in enumerate(ids.tolist()))
    (path / "LEMS_network.xml").write_text(f"""<Lems>
    <!-- Written by neurogenesis-sim. Output: network.spikes, one line per spike: time (s), unit. Unit i is neuron i of the
         original network{"".join(f"; unit {u} has the spontaneous spikes of neuron {i}" for u, i in enumerate(f.neuron.tolist()) if u != i)}. -->
    <Target component="sim"/>
    <Include file="Cells.xml"/>
    <Include file="Networks.xml"/>
    <Include file="PyNN.xml"/>
    <Include file="Simulation.xml"/>
    <Include file="network.net.nml"/>
    <Simulation id="sim" length="{float(ticks)}ms" step="{float(timestep)}ms" target="net" seed="0">
        <EventOutputFile id="spikes" fileName="network.spikes" format="TIME_ID">
{selections}
        </EventOutputFile>
    </Simulation>
</Lems>
""")
    r = report(net, f, "neuroml", path, replay is not None, ticks)
    r.counts["synapses"] = int(np.sum(keep))
    if np.any(~keep):
        r.dropped["silent synapses"] = f"{int(np.sum(~keep))} synapses with weight 0 or from a source without spikes"
    return r


register_format("neuroml", export=export_neuroml, extra="neuroml",
                description="NeuroML 2 network and LEMS simulation (jNeuroML, NEURON, NetPyNE, Open Source Brain)")
