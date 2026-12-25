"""PyNN export (roadmap task J4): a self-contained script and its arrays.

`export_network(net, "pynn", "out")` writes `out/network.npz` and `out/run_pynn.py`. The script needs PyNN and one of its
simulators, not this toolbox::

    pip install pynn brian2
    python out/run_pynn.py brian2 --ms 1000          # or nest, neuron, spiNNaker, ...

It builds one population of `IF_curr_exp` cells (parameters of `neurogenesis.interop.dynamics`), the spike sources
(`neurogenesis.interop.flat`) and `FromListConnector` projections, runs, and writes `spikes_<simulator>.npz` with the
network index and the time (ms) of every spike. PyNN: Davison et al. 2009, Front Neuroinform 2:11. Options of the export:
`replay` (raster whose driver spikes are replayed), `ticks` (length of burst trains, default 1000).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..spiking.network import SNNNetwork
from .core import ExportReport, register_format
from .dynamics import DEFAULT_C_M, DEFAULT_E_L, DEFAULT_MV_PER_UNIT
from .flat import PARAMS, flatten, report

SCRIPT = '''"""Runs the network of network.npz in a simulator with a PyNN interface (written by neurogenesis-sim).

    python run_pynn.py brian2 --ms 1000 [--timestep 0.1] [--seed 0] [--out spikes_brian2.npz]

The first argument names a PyNN backend: brian2, nest, neuron or, on its hardware, spiNNaker. The output holds `neuron`
(index in the original network) and `time_ms` of every spike. Units: nF, ms, mV, nA.
"""
import argparse
import importlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def build(sim, net, ms, timestep, seed):
    """The populations, as a list of (population, its units)."""
    delay = np.maximum(net["delay"], timestep)
    # NEST's interface emits given spikes min_delay earlier, and the first ones are at 1 ms
    sim.setup(timestep=timestep, min_delay=timestep, max_delay=float(max(delay.max(initial=1.0), 1.0)))
    where = np.full(len(net["neuron"]), -1)                 # population of every unit, and its place there
    local = np.zeros(len(where), int)
    out = []

    def add(ids, cell, label):
        if len(ids):
            place = sim.Population(len(ids), cell, label=label)
            place.positions = net["positions"][ids].T
            where[ids], local[ids] = len(out), np.arange(len(ids))
            out.append((place, ids))

    for refractory in np.unique(net["tau_refrac"]):         # Brian 2 takes one refractory period per population
        m = net["tau_refrac"] == refractory
        p = {k: net[k][m] for k in %(params)r}
        add(net["cells"][m], sim.IF_curr_exp(
            cm=p["cm"], tau_m=p["tau_m"], tau_syn_E=p["tau_syn"], tau_syn_I=p["tau_syn"], v_rest=p["v_rest"],
            v_reset=p["v_reset"], v_thresh=p["v_thresh"], tau_refrac=max(refractory, timestep)), "cells_%%g" %% refractory)
        out[-1][0].initialize(v=p["v_rest"])
    n_cells = len(out)
    add(net["poisson"], sim.SpikeSourcePoisson(rate=net["rate_hz"], start=0.0, duration=float(ms)), "poisson")
    ends = np.cumsum(net["train_length"])
    trains = [t[t < ms].tolist() for t in np.split(net["train_times"], ends[:-1])] if len(ends) else []
    add(net["trains"], sim.SpikeSourceArray(spike_times=trains), "trains")

    pre, post = net["pre"], net["post"]
    for k, (source, _) in enumerate(out):
        for target, sign, receptor in ((j, s, r) for j in range(n_cells) for s, r in ((1, "excitatory"), (-1, "inhibitory"))):
            m = (where[pre] == k) & (where[post] == target) & (net["weight"] * sign > 0)
            if m.any():
                rows = np.column_stack([local[pre[m]], local[post[m]], net["weight"][m], delay[m]])
                sim.Projection(source, out[target][0], sim.FromListConnector(
                    [(int(a), int(b), w, d) for a, b, w, d in rows.tolist()], column_names=["weight", "delay"]),
                    sim.StaticSynapse(), receptor_type=receptor)
    return out


def main():
    ap = argparse.ArgumentParser(description="Simulate network.npz with PyNN.")
    ap.add_argument("simulator")
    ap.add_argument("--ms", type=float, default=1000.0)
    ap.add_argument("--timestep", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compile", action="store_true", help="Brian 2: compile the model (slow start, fast long runs)")
    a = ap.parse_args()
    np.random.seed(a.seed)
    if a.simulator == "brian2":
        import brian2
        brian2.seed(a.seed)
        if not a.compile:
            brian2.prefs.codegen.target = "numpy"
    sim = importlib.import_module("pyNN." + a.simulator)
    with np.load(HERE / "network.npz") as f:
        net = {k: f[k] for k in f.files}
    populations = build(sim, net, a.ms, a.timestep, a.seed)
    for place, _ in populations:
        place.record("spikes")
    sim.run(a.ms)
    neuron, time = [np.zeros(0, int)], [np.zeros(0)]
    for place, ids in populations:
        for i, train in zip(ids, place.get_data("spikes").segments[0].spiketrains):
            t = np.asarray(train.rescale("ms").magnitude, float)
            neuron.append(np.full(len(t), net["neuron"][i]))
            time.append(t)
    sim.end()
    neuron, time = np.concatenate(neuron), np.concatenate(time)
    order = np.argsort(time, kind="stable")
    out = Path(a.out) if a.out else HERE / ("spikes_%%s.npz" %% a.simulator)
    np.savez(out, neuron=neuron[order], time_ms=time[order], ms=a.ms)
    print("%%d neurons, %%d spikes in %%g ms -> %%s" %% (net["neuron"].max(initial=-1) + 1, len(time), a.ms, out))


if __name__ == "__main__":
    main()
''' % dict(params=PARAMS)


def export_pynn(net: SNNNetwork, path: Path, replay: Optional[np.ndarray] = None, ticks: int = 1000,
                mV_per_unit: float = DEFAULT_MV_PER_UNIT, E_L: float = DEFAULT_E_L, C_m: float = DEFAULT_C_M) -> ExportReport:
    """Writes `run_pynn.py` and `network.npz` into directory `path`."""
    f = flatten(net, replay, ticks, mV_per_unit, E_L, C_m)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(sorted(f.trains), np.int64)
    times = [f.trains[int(i)] for i in ids]
    np.savez_compressed(path / "network.npz", neuron=f.neuron, positions=f.positions, cells=f.cells, **f.params, poisson=f.poisson,
                        rate_hz=f.rate_hz, trains=ids, train_length=np.asarray([len(t) for t in times], np.int64),
                        train_times=np.concatenate(times) if times else np.zeros(0), pre=f.pre, post=f.post,
                        weight=f.weight, delay=f.delay)
    (path / "run_pynn.py").write_text(SCRIPT)
    return report(net, f, "pynn", path, replay is not None, ticks)


register_format("pynn", export=export_pynn, extra="pynn",
                description="PyNN script and arrays (NEST, NEURON, Brian 2, SpiNNaker)")
