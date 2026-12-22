"""A network split into cells and spike sources, in simulator units: shared by the PyNN and NeuroML exporters.

Other simulators have no neuron that fires spontaneously and integrates its inputs at once. A Poisson driver becomes a
Poisson process with the same mean rate, a burster the list of its spikes. A driver that also receives synapses becomes two
units, a cell with its inputs and a source with its spontaneous spikes, which both have its outgoing synapses. With `replay`
(a raster of the toolbox, ticks x neurons) every driver is a source with the exact spikes of that raster, so that two
simulators can be compared on the same input.

Units are numbered as the neurons of the network; the additional sources follow, from n on (`neuron` maps back).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ..spiking.network import SNNNetwork
from .core import ExportReport
from .dynamics import APPROXIMATION, DEFAULT_C_M, DEFAULT_E_L, DEFAULT_MV_PER_UNIT, delay_ms, lif_params

PARAMS = ("cm", "tau_m", "tau_syn", "v_rest", "v_reset", "v_thresh", "tau_refrac")


@dataclass
class FlatNetwork:
    """`cells`, `poisson`, `trains`: units that integrate, Poisson sources and sources with given spikes. `params`: per cell,
    in nF, ms and mV. Connections between units: weight in nA, delay in ms. `silent`: synapses left out because they end on
    a replayed driver; `split`: drivers with inputs, written as two units."""
    neuron: np.ndarray
    positions: np.ndarray
    cells: np.ndarray
    params: Dict[str, np.ndarray]
    poisson: np.ndarray
    rate_hz: np.ndarray
    trains: Dict[int, np.ndarray]
    pre: np.ndarray
    post: np.ndarray
    weight: np.ndarray
    delay: np.ndarray
    silent: int
    split: int


def burst_times(period: int, duty: int, refractory: int, ticks: int) -> np.ndarray:
    """Spike times (ms) of a burster without inputs: the kernel's phase counter, silent for `refractory` ticks after a
    spike."""
    period, duty = int(period) or 200, int(duty) or 24
    phase = np.arange(1, int(ticks) + 1) % period
    out, free = [], 0
    for t in np.flatnonzero((phase < duty) & (phase % 4 == 0)):
        if t >= free:
            out.append(t)
            free = t + int(refractory) + 1
    return np.asarray(out, np.float64) + 1.0


def flatten(net: SNNNetwork, replay: Optional[np.ndarray] = None, ticks: int = 1000, mV_per_unit: float = DEFAULT_MV_PER_UNIT,
            E_L: float = DEFAULT_E_L, C_m: float = DEFAULT_C_M) -> FlatNetwork:
    """`ticks`: length of the burst trains to write out. A spike of tick t is at t + 1 ms, the end of that tick."""
    neurons = net.neurons
    n = len(neurons)
    mode = np.asarray([x.mode for x in neurons], np.int64)
    syn = net.synapses
    pre, post = np.asarray([s.pre for s in syn], np.int64), np.asarray([s.post for s in syn], np.int64)
    w, d = np.asarray([s.weight for s in syn], np.float64), np.asarray([s.delay for s in syn], np.float64)
    if replay is not None:
        replay = np.asarray(replay)
        if replay.ndim != 2 or replay.shape[1] < n:
            raise ValueError(f"replay must be a raster (ticks, neurons) of the {n} neurons, got shape {replay.shape}")
        split = np.zeros(0, np.int64)
        keep = mode[post] == 0 if n else np.zeros(0, bool)
    else:
        split = np.intersect1d(np.flatnonzero(mode != 0), post)
        keep = np.ones(len(post), bool)
    silent = int(np.sum(~keep))
    pre, post, w, d = pre[keep], post[keep], w[keep], d[keep]
    neuron = np.concatenate([np.arange(n), split])
    source = np.arange(n)                                     # the unit with the spontaneous spikes of each neuron
    source[split] = n + np.arange(len(split))
    again = np.isin(pre, split)                               # both parts of a split driver have its outgoing synapses
    pre, post = np.concatenate([pre, source[pre[again]]]), np.concatenate([post, post[again]])
    w, d = np.concatenate([w, w[again]]), np.concatenate([d, d[again]])

    cells = np.union1d(np.flatnonzero(mode == 0), split)
    lif = [lif_params(neurons[i], mV_per_unit, E_L, C_m) for i in cells]
    values = [[p.C_m / 1000.0, p.tau_m, p.tau_syn, p.E_L, p.V_reset, p.V_th, p.t_ref] for p in lif]
    params = dict(zip(PARAMS, np.asarray(values, np.float64).reshape(-1, len(PARAMS)).T))
    trains: Dict[int, np.ndarray] = {}
    poisson = np.flatnonzero(mode == 1)
    if replay is not None:
        trains = {int(i): np.flatnonzero(replay[:, i]) + 1.0 for i in np.flatnonzero(mode != 0)}
        poisson = poisson[:0]
    else:
        for i in np.flatnonzero(mode == 2):
            x = neurons[i]
            trains[int(source[i])] = burst_times(x.burst_period, x.burst_duty, x.refractory, ticks)
    p = np.minimum(np.asarray([neurons[i].poisson_hz for i in poisson], np.float64) / 1000.0, 1.0)
    dead = np.asarray([neurons[i].refractory for i in poisson], np.float64)
    unit = np.zeros(len(neuron))
    unit[cells] = [q.psc_amplitude(1.0) / 1000.0 for q in lif]
    xyz = np.asarray([[x.x, x.y, x.z] for x in neurons], np.float64).reshape(-1, 3)
    return FlatNetwork(neuron=neuron, positions=xyz[neuron], cells=cells, params=params, poisson=source[poisson],
                       rate_hz=1000.0 * p / (1.0 + p * dead), trains=trains, pre=pre, post=post, weight=w * unit[post],
                       delay=delay_ms(0) + d, silent=silent, split=len(split))


def report(net: SNNNetwork, flat: FlatNetwork, fmt: str, path, replay: bool, ticks: int) -> ExportReport:
    """The export report of these formats."""
    r = ExportReport(fmt, str(path), exact=["positions", "connectivity between cells", "sign of weights"],
                     counts=dict(cells=len(flat.cells), poisson_sources=len(flat.poisson), spike_trains=len(flat.trains),
                                 synapses=len(flat.pre)))
    r.approximated["neuron dynamics, weights, delays"] = APPROXIMATION
    if len(flat.poisson):
        r.approximated["Poisson drivers"] = ("Poisson processes with the same mean rate (the refractory period lowers it); "
                                             "other random numbers, no dead time")
    if flat.trains:
        r.approximated["drivers with given spikes"] = ("the spikes of the given raster" if replay else
                                                       f"burst spikes written out for {int(ticks)} ms")
    if flat.split:
        r.approximated["drivers with inputs"] = (f"{flat.split} drivers are written as a cell and a source with the same targets: "
                                                 "a spontaneous spike does not reset the cell")
    if flat.silent:
        r.dropped["synapses onto drivers"] = f"{flat.silent} synapses: the spikes of the drivers are given"
    arrays = net.synapse_arrays or {}
    extra = [k for k in ("e_rev", "tau_decay", "channel") if k in arrays]
    if extra:
        r.dropped["receptor kinetics"] = f"{', '.join(extra)}: synapses are written as currents with one time constant per cell"
    r.dropped["toolbox attributes"] = "role, compartment and growth parameters"
    return r
