"""Recorded spike trains as fit and validation targets (roadmap task J9).

    rec = read_nwb("session.nwb")                                     # the units table; extra `recordings` (pynwb, neo)
    rec = from_neo(segment)                                           # a neo Segment, Block or list of SpikeTrains
    rec = rec.select(rec.units["quality"] == "good")
    targets = recording_targets(rec, cell_type=1, ticks=5000)         # rate, CV and pair correlation, with their errors
    targets += [psth_target(rec, rec.events["start_time"], input_region=2, amplitude=300)]
    neurogenesis.fitting.fit(project, targets)

A target carries the measured value and, as `scale`, its bootstrap standard error over the recorded units, so that a fit does
not chase differences that the recording cannot resolve. The model is measured in the same way (`neurogenesis.analysis.
spikes`, on 1-ms rasters). Sorted units are usually the more active cells: their mean rate tends to exceed that of the whole tissue.
NWB: Ruebel et al. 2022, eLife; neo: Garcia et al. 2014, Front Neuroinform.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ..analysis.spikes import psth, raster, spike_statistics
from ..interop.core import require


@dataclass
class Recording:
    """Spike times (ms) of each unit in the session window [`start`, `stop`), columns of the units (`units`) and times of
    events (`events`, ms)."""
    times: List[np.ndarray]
    start: float
    stop: float
    units: Dict[str, np.ndarray] = field(default_factory=dict)
    events: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_units(self) -> int:
        return len(self.times)

    @property
    def duration(self) -> float:
        return self.stop - self.start

    def select(self, mask) -> "Recording":
        """The units of a boolean mask or of a list of indices."""
        idx = np.arange(self.n_units)[np.asarray(mask)]
        return Recording([self.times[i] for i in idx], self.start, self.stop, {k: np.asarray(v)[idx] for k, v in self.units.items()},
                         self.events)

    def window(self, start: float, stop: float) -> "Recording":
        """The same units between two times (ms) of the session."""
        start, stop = max(float(start), self.start), min(float(stop), self.stop)
        if stop <= start:
            raise ValueError(f"empty window: the recording runs from {self.start} to {self.stop} ms")
        return Recording([t[(t >= start) & (t < stop)] for t in self.times], start, stop, self.units, self.events)

    def raster(self) -> np.ndarray:
        """(ms, units) spike counts in 1-ms bins from `start`."""
        ms = int(np.floor(self.duration))
        neuron = np.repeat(np.arange(self.n_units), [len(t) for t in self.times])
        t = np.concatenate(self.times) if self.times else np.zeros(0)
        return raster(neuron, np.floor(t - self.start) + 1.0, self.n_units, ms)


def _recording(times, start, stop, units, events) -> Recording:
    times = [np.sort(np.asarray(t, np.float64)) for t in times]
    flat = np.concatenate(times) if times else np.zeros(0)
    if start is None:
        start = float(np.floor(flat.min())) if len(flat) else 0.0
    if stop is None:
        stop = float(np.floor(flat.max()) + 1.0) if len(flat) else start + 1.0
    times = [t[(t >= start) & (t < stop)] for t in times]
    return Recording(times, float(start), float(stop), units, events)


def read_nwb(path: Union[str, Path], start: Optional[float] = None, stop: Optional[float] = None) -> Recording:
    """The units of an NWB file. `units` holds the scalar columns of the units table, `events` the start and stop times of the
    trials and, per value of every text column of the trials table, the start times of those trials ("column=value").
    `start` and `stop` (ms) default to the observation intervals of the units (the span common to all) or, without them, to
    the first and last spike. Pauses between observation intervals count as silence, so a warning names their share when it
    exceeds 5 %: give a window without them. Times that the file leaves undefined are dropped from `events`."""
    pynwb = require("pynwb", "recordings")
    with pynwb.NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        f = io.read()
        table = f.units
        if table is None or len(table) == 0 or "spike_times" not in table.colnames:
            raise ValueError(f"{path}: no units with spike times")
        n = len(table)
        times = [np.asarray(table.get_unit_spike_times(i), np.float64) * 1000.0 for i in range(n)]
        if "obs_intervals" in table.colnames:
            spans = [np.asarray(table.get_unit_obs_intervals(i), np.float64).reshape(-1, 2) * 1000.0 for i in range(n)]
            spans = [s for s in spans if len(s)]
            if spans:
                start = max(s.min() for s in spans) if start is None else start
                stop = min(s.max() for s in spans) if stop is None else stop
                seen = [np.clip(np.minimum(s[:, 1], stop) - np.maximum(s[:, 0], start), 0, None).sum() for s in spans]
                pause = 1.0 - float(np.mean(seen)) / max(stop - start, 1e-9)
                if pause > 0.05:
                    warnings.warn(f"{path}: the units were not observed during {pause:.0%} of {start:.0f} to {stop:.0f} ms; rates "
                                  "are too low and intervals too long over this window", stacklevel=2)
        units, events = {}, {}
        for name in table.colnames:
            if name in ("spike_times", "obs_intervals") or f"{name}_index" in table:
                continue
            values = np.asarray(table[name][:]) if not hasattr(table[name], "target") else np.zeros(0)
            if values.shape == (n,) and values.dtype.kind in "biufSUO" and not hasattr(values[0], "fields"):
                units[name] = values.astype(str) if values.dtype.kind == "O" else values
        trials = f.trials
        if trials is not None and len(trials):
            begin = np.asarray(trials["start_time"][:], np.float64) * 1000.0
            events = {"start_time": begin, "stop_time": np.asarray(trials["stop_time"][:], np.float64) * 1000.0}
            for name in trials.colnames:
                values = np.asarray(trials[name][:])
                if name not in events and values.shape == begin.shape and values.dtype.kind in "OSU":
                    for v in np.unique(values.astype(str)):
                        events[f"{name}={v}"] = begin[values.astype(str) == v]
    events = {k: v[np.isfinite(v)] for k, v in events.items()}
    return _recording(times, start, stop, units, {k: v for k, v in events.items() if len(v)})


def from_neo(source, segment: int = 0) -> Recording:
    """The spike trains of a neo `Segment`, of one segment of a `Block`, or of a list of `SpikeTrain` objects. `units` holds the
    annotations that every train has, `events` the times of the segment's `Event` objects, by name. The window is the span common to
    all trains."""
    if hasattr(source, "segments"):
        source = source.segments[segment]
    trains = list(source.spiketrains if hasattr(source, "spiketrains") else source)
    if not trains:
        raise ValueError("no spike trains")
    ms = lambda q: np.asarray(q.rescale("ms").magnitude, np.float64)
    shared = set.intersection(*[set(t.annotations) for t in trains])
    units = {k: np.asarray([t.annotations[k] for t in trains]) for k in sorted(shared) if np.ndim(trains[0].annotations[k]) == 0}
    events = {str(e.name or f"event_{k}"): ms(e.times) for k, e in enumerate(getattr(source, "events", []))}
    return _recording([ms(t) for t in trains], max(float(ms(t.t_start)) for t in trains), min(float(ms(t.t_stop)) for t in trains),
                      units, events)


def bootstrap_error(rec: Recording, statistics: Sequence[str], bin_ms: int = 20, draws: int = 200, seed: int = 0) -> Dict[str, float]:
    """Standard error of each statistic when the recorded units are drawn again with replacement. Pairs of the same unit do
    not count in the correlation."""
    s, n = rec.raster(), rec.n_units
    one = [spike_statistics(s[:, [i]], bin_ms=bin_ms) for i in range(n)]
    rate, cv = np.asarray([o["rate"] for o in one]), np.asarray([o["cv"] for o in one])
    whole = len(s) // bin_ms * bin_ms
    counts = s[:whole].reshape(-1, bin_ms, n).sum(1).astype(np.float64)
    active = counts.std(0) > 0 if len(counts) else np.zeros(n, bool)
    c = np.full((n, n), np.nan)
    if active.sum() > 1:
        c[np.ix_(active, active)] = np.corrcoef(counts[:, active].T)
    np.fill_diagonal(c, np.nan)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in statistics}
    for _ in range(draws):
        i = rng.integers(0, n, n)
        now = dict(rate=rate[i], cv=cv[i], pair_correlation=c[np.ix_(i, i)])
        for k in statistics:
            v = now[k][np.isfinite(now[k])]
            if v.size:
                out[k].append(v.mean())
    return {k: float(np.std(v)) if len(v) > 1 else float("nan") for k, v in out.items()}


def recording_targets(rec: Recording, statistics: Sequence[str] = ("rate", "cv", "pair_correlation"), bin_ms: int = 20,
                      min_scale: float = 0.02, **options: Any) -> List[Dict[str, Any]]:
    """Target dicts (metric `spike_statistic`) for `fitting.fit` and validation. `options` go into every target: the cells of
    the model (`region`, `cell_type`), `ticks`, `warmup`, `ext_current`. `scale` is the bootstrap standard error, at least
    `min_scale` times the value. Statistics that the recording is too silent for are left out."""
    measured = spike_statistics(rec.raster(), bin_ms=bin_ms)
    error = bootstrap_error(rec, statistics, bin_ms)
    out = []
    for k in statistics:
        value = float(measured[k])
        if not np.isfinite(value):
            continue
        scale = max(error[k] if np.isfinite(error[k]) else 0.0, min_scale * abs(value), 1e-6)
        out.append({"metric": "spike_statistic", "statistic": k, "value": value, "scale": scale, "bin_ms": int(bin_ms), **options})
    return out


def psth_target(rec: Recording, events: Sequence[float], before: float = 100.0, after: float = 300.0, bin_ms: float = 10.0,
                repeats: int = 20, **options: Any) -> Dict[str, Any]:
    """Target dict (metric `psth_distance`, value 0) for the response of the units to `events` (ms of the session). The model
    gets `repeats` events, one window apart, each with the current `amplitude` for `duration` ms to its input cells
    (`input_region`, `input_cell_type`), given in `options`. `scale` is the standard error of the histogram over the units,
    averaged over bins: the distance that two recordings of the same cells would have."""
    s, at = rec.raster(), np.asarray(events, np.float64) - rec.start
    _, mean = psth(s, at, before, after, bin_ms)
    each = np.stack([psth(s[:, [i]], at, before, after, bin_ms)[1] for i in range(rec.n_units)])
    error = np.sqrt(np.mean(each.var(0, ddof=1) / rec.n_units)) if rec.n_units > 1 else 0.0
    period = before + after
    return {"metric": "psth_distance", "value": 0.0, "scale": float(max(error, 0.02 * mean.max(), 1e-6)),
            "reference": [float(x) for x in mean], "before": float(before), "bin_ms": float(bin_ms),
            "events": [float(before + k * period) for k in range(repeats)], "ticks": int(np.ceil(repeats * period)), **options}
