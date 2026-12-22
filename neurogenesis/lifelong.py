"""Development and simulation in turns, for networks that go on growing while they run (C26).

`LivingNetwork` runs a tissue in blocks. Between two blocks, any stages of the registry add, move, connect or remove cells
and synapses; within a block the wiring is fixed, as the kernels need. Every cell has a slot that never changes: new cells
take new slots at the end, and the slot of a dead cell stays, silent and without synapses (weight 0), so rasters and
states of different blocks line up. The state of the kernel is carried from block to block: old cells continue exactly,
new cells start from rest. Slots are reserved in advance (`cells`, `synapses`, `drivers`), so that the kernel is compiled
once; when they run out they double (counted in `compilations`). `freeze` renumbers on purpose and returns the map.

The stages are the ordinary ones and need not know about slots: cells are followed by their `cell_id`, synapses by
(pre, post, delay). With `rate_channel`, the firing rate of the last block is written to an expression channel of the
tissue, where a stage can read it (survival or growth that depends on activity). Changing the wiring between blocks of
simulation is the usual scheme for structural plasticity (Butz & van Ooyen 2013, PLoS Comput Biol; Diaz-Pier et al. 2016,
Front Neuroanat).

Cost per block: that of the stages, O(N + E log E) to place cells and synapses, and the simulation at the reserved size.
"""
from __future__ import annotations

import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from .params import param_from_dict
from .spiking.network import NeuronData, SNNNetwork
from .stages.base import Stage, _instantiate_fields
from .stages.freeze import freeze as freeze_tissue
from .tissue import Tissue

SILENT = NeuronData(id=-1, x=0.0, y=0.0, z=0.0, dir_x=1.0, dir_y=0.0, dir_z=0.0, mode=0, base_weight=0, threshold=4096)
_FILL = {"e_rev": np.nan, "tau_decay": np.nan}


def _double(size: int, need: int) -> int:
    while size < need:
        size *= 2
    return size


class LivingNetwork:
    """A tissue that is simulated and developed in turns (see the module text).

    `cells`, `synapses`, `drivers`: reserved numbers of cells, synapses and Poisson cells (default: twice the present
    ones, at least 64, 256 and 1). `max_delay`: longest delay to reserve room for (ticks, default the longest present;
    memory is 4 bytes per cell for every 32 ticks). `model`: neuron model; `seed`: seed of the kernel's drivers.

    Attributes: `tissue` (its rows may be renumbered by stages), `cell_id`, `born`, `died` (per slot: id, block of
    birth, block of death or -1), `block` (blocks developed so far), `state` (kernel state) and `compilations`."""

    def __init__(self, tissue: Tissue, model: str = "lif_int", cells: Optional[int] = None, synapses: Optional[int] = None,
                 drivers: Optional[int] = None, max_delay: Optional[int] = None, seed: int = 12345,
                 rate_channel: Optional[Union[int, str]] = None):
        n, e = len(tissue.alive), len(tissue.connectivity.pre)
        self.tissue, self.model, self.seed, self.rate_channel = tissue, model, int(seed), rate_channel
        self.capacity = dict(cells=max(64, 2 * n) if cells is None else max(1, int(cells)),
                             synapses=max(256, 2 * e) if synapses is None else max(1, int(synapses)),
                             drivers=max(1, 2 * int(np.sum(tissue.mode == 1))) if drivers is None else max(1, int(drivers)),
                             words=1 if max_delay is None else (int(max_delay) + 32) // 32)
        self.cell_id = np.zeros(0, np.int64)
        self.born = np.zeros(0, np.int64)
        self.died = np.zeros(0, np.int64)
        self._syn: Dict[str, np.ndarray] = {}
        self._syn_key = np.zeros(0, np.int64)                    # identity of each synapse slot
        self.block = 0
        self.state = None
        self.compilations = 0
        self._sizes = None
        self._place()

    # Slots -----------------------------------------------------------------------------------------------------------
    @property
    def alive(self) -> np.ndarray:
        """Per slot: is the cell alive?"""
        return self.died < 0

    @property
    def slots(self) -> np.ndarray:
        """Slot of every living cell of the tissue, in the order of the tissue's living rows."""
        order = np.argsort(self.cell_id, kind="stable")
        return order[np.searchsorted(self.cell_id, self.tissue.cell_id[self.tissue.alive], sorter=order)]

    def _place(self) -> None:
        """Gives slots to new cells and synapses, silences those that are gone and packs the network."""
        from .spiking.jax_backend import pack
        from .spiking.state import extend_state
        net = freeze_tissue(self.tissue)
        ids = np.asarray(self.tissue.cell_id[self.tissue.alive], np.int64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("LivingNetwork: the cell_id of living cells must be unique")
        gone = self.alive & ~np.isin(self.cell_id, ids)
        self.died[gone] = self.block
        back = np.isin(ids, self.cell_id[~self.alive])
        if back.any():
            raise ValueError(f"LivingNetwork: cell_id {ids[back][:5].tolist()} belonged to cells that died")
        new = ids[~np.isin(ids, self.cell_id)]
        n_old = len(self.cell_id)
        self.cell_id = np.concatenate([self.cell_id, new])
        self.born = np.concatenate([self.born, np.full(len(new), self.block)])
        self.died = np.concatenate([self.died, np.full(len(new), -1)])
        slots = self.slots
        neurons: List[NeuronData] = [SILENT] * len(self.cell_id)
        for s, cell in zip(slots.tolist(), net.neurons):
            neurons[s] = cell
        self._place_synapses(net.synapse_arrays, slots)
        self.network = SNNNetwork.from_arrays("1.0.0", net.morphology, neurons, self._syn)

        cap = self.capacity
        cap["cells"] = _double(cap["cells"], len(neurons))
        cap["synapses"] = _double(cap["synapses"], len(self._syn_key))
        cap["drivers"] = _double(cap["drivers"], sum(c.mode == 1 for c in neurons))
        arrays = pack(self.network, cap["cells"], cap["synapses"], cap["drivers"])
        cap["words"] = max(cap["words"], arrays["bits0"].shape[-1] if arrays["bits0"].ndim == 2 else 1)
        if cap["words"] > 1:
            arrays["bits0"] = np.zeros((cap["cells"], cap["words"]), np.uint32)
        self.arrays = arrays
        if self.state is None:
            from .spiking.models import get_model
            self.state = get_model(self.model).init_state(arrays, self.seed)
        else:
            self.state = extend_state(self.state, arrays, self.model, n_old=n_old, seed=self.seed)

    def _place_synapses(self, syn: Dict[str, np.ndarray], slots: np.ndarray) -> None:
        """Keeps the slot of every synapse that still exists, sets the weight of the others to 0 and appends new ones."""
        pre, post, delay = slots[syn["pre"].astype(np.int64)], slots[syn["post"].astype(np.int64)], syn["delay"]
        if len(self.cell_id) >= 1 << 22:
            raise ValueError("LivingNetwork: more than 4 million slots")
        base = ((pre << 22 | post) << 8 | delay.astype(np.int64)) << 11
        order = np.argsort(base, kind="stable")                  # parallel synapses are told apart by their order
        b = base[order]
        start = np.flatnonzero(np.r_[True, b[1:] != b[:-1]]) if len(b) else np.zeros(0, np.int64)
        copy = np.empty(len(b), np.int64)
        copy[order] = np.arange(len(b)) - np.repeat(start, np.diff(np.r_[start, len(b)]))
        if len(b) and copy.max() >= 1 << 11:
            raise ValueError("LivingNetwork: more than 2048 synapses with the same cells and the same delay")
        key, n_old = base | copy, len(self._syn_key)
        order = np.argsort(self._syn_key)
        at = np.searchsorted(self._syn_key, key, sorter=order)
        where = order[np.minimum(at, n_old - 1)] if n_old else np.zeros(len(key), np.int64)
        fresh = np.flatnonzero(self._syn_key[where] != key) if n_old else np.arange(len(key))
        where[fresh] = n_old + np.arange(len(fresh))
        total = n_old + len(fresh)
        keys = np.concatenate([self._syn_key, key[fresh]])
        out = {}
        for name in sorted(set(self._syn) | set(syn)):
            ref = syn.get(name, self._syn.get(name))
            a = np.full(total, _FILL.get(name, 0), ref.dtype)
            if name in self._syn:
                a[:n_old] = self._syn[name]
            if name == "weight":
                a[:] = 0
            if name in syn:
                a[where] = syn[name]
            elif len(where):
                a[where] = _FILL.get(name, 0)
            out[name] = a
        out["pre"][where], out["post"][where] = pre, post
        self._syn, self._syn_key = out, keys

    # Turns -----------------------------------------------------------------------------------------------------------
    def develop(self, stages: Sequence[Dict[str, Any]], genome: Optional[Dict[str, Any]] = None,
                fields: Optional[Dict[str, Any]] = None, seed: int = 0) -> "LivingNetwork":
        """Runs `stages` (entries of a Project's schedule) on the tissue, then gives slots to what is new. Random numbers
        depend on (seed, stage name, block, repeat); `when` and `repeat` work as in a schedule."""
        genome = genome or {}
        fields = _instantiate_fields(fields or {})
        fields = {k: (f.bind(genome) if hasattr(f, "bind") else f) for k, f in fields.items()}
        self.block += 1
        for i, config in enumerate(stages):
            name = config.get("name", f"stage_{i}")
            salt = zlib.crc32(name.encode()) & 0xFFFFFFFF
            stage = Stage(name=name, operator=config["operator"], when=config.get("when"), repeat=int(config.get("repeat", 1)),
                          params={k: param_from_dict(v) if isinstance(v, dict) else v
                                  for k, v in config.get("params", {}).items()})
            for rep in range(stage.repeat):
                rng = np.random.default_rng([seed, salt, self.block, rep])
                self.tissue = stage.run(self.tissue, genome, fields, rng, rep=rep)
        self._place()
        return self

    def refresh(self) -> "LivingNetwork":
        """Takes changes made directly to `tissue` (for example learned weights) into the network, within the block."""
        self._place()
        return self

    def run(self, ticks: int, ext=None) -> np.ndarray:
        """Simulates `ticks` ticks from the present state. `ext`: external input per living cell of the tissue, (N,) or
        (ticks, N), in the units of the model. Returns the spikes (ticks, slots), 0 / 1."""
        import jax
        import jax.numpy as jnp
        from .spiking.models import get_model
        ticks, slots, size = int(ticks), self.slots, self.capacity["cells"]
        model = get_model(self.model)
        dtype = np.int32 if self.model == "lif_int" else np.float32
        inp = np.zeros((ticks, size), dtype)
        if ext is not None:
            ext = np.asarray(ext)
            if ext.shape not in ((len(slots),), (ticks, len(slots))):
                raise ValueError(f"run: ext must have shape ({len(slots)},) or ({ticks}, {len(slots)}), got {ext.shape}")
            inp[:, slots] = ext
        sizes = (ticks, tuple((k, np.shape(v)) for k, v in sorted(self.arrays.items())))
        if sizes != self._sizes:
            self.compilations += 1
            self._sizes = sizes

            def scan(arrays, state, inp):
                def tick(s, e):
                    s, spikes, _ = model.tick(arrays, s, e)
                    return s, spikes.astype(jnp.uint8)
                return jax.lax.scan(tick, state, inp)
            self._scan = jax.jit(scan)
        self.state, spikes = self._scan(self.arrays, self.state, inp)
        spikes = np.array(spikes)[:, :len(self.cell_id)]
        spikes[:, ~self.alive] = 0
        if self.rate_channel is not None:
            rate = np.zeros(len(self.tissue.alive), np.float32)
            rate[self.tissue.alive] = spikes[:, slots].mean(0) * 1000.0
            _set_channel(self.tissue, self.rate_channel, rate)
        return spikes

    def freeze(self) -> np.ndarray:
        """Renumbers on purpose: drops the slots of dead cells and removed synapses, keeps the state of the living cells.
        Returns the new slot of every old slot (-1 for the dead)."""
        import jax.numpy as jnp
        keep = np.flatnonzero(self.alive)
        new = np.full(len(self.cell_id), -1, np.int64)
        new[keep] = np.arange(len(keep))
        size = self.capacity["cells"]
        state = {}
        for name, a in self.state.items():
            a = np.array(a)
            axes = [i for i in range(a.ndim) if a.shape[i] == size]
            if axes:
                a = np.moveaxis(a, axes[0], 0)
                a[:len(keep)] = a[keep]
                a = np.moveaxis(a, 0, axes[0])
            state[name] = jnp.asarray(a)
        born = self.born[keep]
        self.cell_id, self.born, self.died = self.cell_id[keep], born, np.full(len(keep), -1)
        self._syn, self._syn_key = {}, np.zeros(0, np.int64)
        self.state = state
        self._place()
        return new


def _set_channel(tissue: Tissue, channel: Union[int, str], values: np.ndarray) -> None:
    """Writes one expression channel, added at the end if it is new."""
    names = tissue.expression_names
    if isinstance(channel, str):
        if channel not in names:
            tissue.expression = np.concatenate(
                [tissue.expression, np.zeros((len(tissue.alive), 1), tissue.expression.dtype)], axis=1)
            unnamed = range(len(names), tissue.expression.shape[1] - 1)
            tissue.expression_names = list(names) + [f"channel_{k}" for k in unnamed] + [channel]
        channel = list(tissue.expression_names).index(channel)
    tissue.expression[:, int(channel)] = values


def live(tissue: Tissue, stages: Sequence[Dict[str, Any]], blocks: int, ticks: int, genome: Optional[Dict[str, Any]] = None,
         fields: Optional[Dict[str, Any]] = None, seed: int = 0, ext: Optional[Callable] = None,
         on_block: Optional[Callable] = None, **options):
    """Simulates `blocks` blocks of `ticks` ticks, with `stages` between two blocks. `ext(living)` gives the input of the
    next block; `on_block(living, spikes)` is called after each. `options` go to `LivingNetwork`. Returns the
    `LivingNetwork` and the spikes of each block, (ticks, slots at that time)."""
    living, spikes = LivingNetwork(tissue, **options), []
    for b in range(int(blocks)):
        if b:
            living.develop(stages, genome, fields, seed)
        spikes.append(living.run(ticks, ext(living) if ext else None))
        if on_block:
            on_block(living, spikes[-1])
    return living, spikes
