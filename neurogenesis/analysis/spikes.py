"""Statistics of spike trains, measured or simulated, from a raster (time bins of 1 ms, neurons).

`raster` builds one from lists of spikes. `spike_statistics` gives the rates, the regularity of the inter-spike intervals and
the pairwise correlation; `psth` the mean rate around events. The same functions read recordings
(`neurogenesis.data.recordings`), fitted networks (fit metrics `spike_statistic`, `psth_distance`) and other simulators
(`neurogenesis.interop.compare`).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def raster(neuron, time_ms, n: int, ms: float) -> np.ndarray:
    """(ms, n) spike counts per 1-ms bin from lists of spikes; a spike at time t falls into bin ceil(t) - 1, as a spike of
    tick k is exported at k + 1 ms."""
    neuron, time_ms = np.asarray(neuron, np.int64), np.asarray(time_ms, np.float64)
    k = np.clip(np.ceil(np.round(time_ms, 6)).astype(np.int64) - 1, 0, None)
    out = np.zeros((int(ms), int(n)), np.int32)
    ok = k < int(ms)
    np.add.at(out, (k[ok], neuron[ok]), 1)
    return out


def spike_statistics(spikes, cells: Optional[Sequence[int]] = None, bin_ms: int = 20) -> Dict[str, object]:
    """`rates` (Hz per neuron), `rate` (their mean), `cv` (mean coefficient of variation of the inter-spike intervals of
    neurons with at least 5 spikes) and `pair_correlation` (mean Pearson correlation of the spike counts in `bin_ms` bins
    over pairs of neurons that fired). nan where nothing can be computed."""
    s = np.asarray(spikes)
    s = s if cells is None else s[:, np.asarray(cells)]
    rates = s.sum(0) * 1000.0 / len(s)
    cvs = []
    for i in np.flatnonzero(s.sum(0) >= 5):
        isi = np.diff(np.repeat(np.arange(len(s)), s[:, i]))
        cvs.append(isi.std() / isi.mean() if isi.mean() > 0 else np.nan)
    whole = len(s) // bin_ms * bin_ms
    counts = s[:whole].reshape(-1, bin_ms, s.shape[1]).sum(1).astype(float)
    counts = counts[:, counts.std(0) > 0]
    pair = float("nan")
    if counts.shape[1] > 1:
        c = np.corrcoef(counts.T)
        pair = float(c[np.triu_indices(len(c), 1)].mean())
    return dict(rates=rates, rate=float(rates.mean()) if len(rates) else float("nan"),
                cv=float(np.nanmean(cvs)) if cvs else float("nan"), pair_correlation=pair)


def psth(spikes, events: Sequence[float], before: float = 100.0, after: float = 300.0, bin_ms: float = 10.0,
         cells: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(bin centres in ms from the event, mean rate in Hz per neuron) of the peri-stimulus time histogram over `events` (ms
    from the start of the raster). Events whose window leaves the raster are left out; raises if none is left."""
    s = np.asarray(spikes)
    s = s if cells is None else s[:, np.asarray(cells)]
    b, n = int(round(bin_ms)), int(round((before + after) / bin_ms))
    if b < 1 or n < 1:
        raise ValueError("psth needs bins of at least 1 ms and a window of at least one bin")
    events = np.asarray(events, np.float64)
    start = np.round(events[np.isfinite(events)] - before).astype(np.int64)
    start = start[(start >= 0) & (start + n * b <= len(s))]
    if len(start) == 0:
        raise ValueError(f"no event has its whole window (-{before} to {after} ms) inside the {len(s)} ms of the raster")
    total = s.sum(1).astype(np.float64)
    counts = total[start[:, None] + np.arange(n * b)[None]].reshape(len(start), n, b).sum(2).mean(0)
    return -before + (np.arange(n) + 0.5) * b, counts * 1000.0 / (b * max(1, s.shape[1]))
