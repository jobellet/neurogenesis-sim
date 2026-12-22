"""Spike statistics of one network in two simulators (roadmap task J6): report only, no claim of equivalence.

`spike_statistics` takes a raster (time bins of 1 ms, neurons); `compare` puts two of them side by side with declared
tolerances. `scripts/compare_simulators.py` runs the exports in the simulators that are installed and prints the table.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

# largest accepted difference: mean rate (relative), mean CV of the inter-spike intervals, mean pairwise correlation; and
# the smallest accepted correlation, over neurons, of the two sets of rates
TOLERANCES = dict(rate=0.15, cv=0.15, pair_correlation=0.05, rate_agreement=0.95)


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


def compare(reference, other, cells: Optional[Sequence[int]] = None, tolerances: Optional[Dict[str, float]] = None) -> Dict[str, dict]:
    """{statistic: {reference, other, difference, tolerance, within}} for two rasters of the same neurons. The difference of
    the rate is relative; `rate_agreement` is the Pearson correlation of the neurons' rates in the two rasters."""
    tol = {**TOLERANCES, **(tolerances or {})}
    a, b = spike_statistics(reference, cells), spike_statistics(other, cells)
    out = {}
    for k in ("rate", "cv", "pair_correlation"):
        d = b[k] - a[k]
        if k == "rate":
            d = d / a[k] if a[k] > 0 else (0.0 if b[k] == 0 else float("inf"))
        out[k] = dict(reference=a[k], other=b[k], difference=float(d), tolerance=tol[k], within=bool(abs(d) <= tol[k]))
    varied = a["rates"].std() > 0 and b["rates"].std() > 0
    r = float(np.corrcoef(a["rates"], b["rates"])[0, 1]) if varied else float("nan")
    out["rate_agreement"] = dict(reference=1.0, other=r, difference=r - 1.0, tolerance=tol["rate_agreement"],
                                 within=bool(r >= tol["rate_agreement"]))
    return out
