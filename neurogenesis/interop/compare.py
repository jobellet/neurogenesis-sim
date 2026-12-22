"""Spike statistics of one network in two simulators (roadmap task J6): report only, no claim of equivalence.

`compare` puts the statistics of two rasters (`neurogenesis.analysis.spikes`) side by side with declared tolerances. `scripts/compare_simulators.py` runs the exports in the simulators that are installed and prints the table.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ..analysis.spikes import raster, spike_statistics

__all__ = ["TOLERANCES", "compare", "raster", "spike_statistics"]

# largest accepted difference: mean rate (relative), mean CV of the inter-spike intervals, mean pairwise correlation; and
# the smallest accepted correlation, over neurons, of the two sets of rates
TOLERANCES = dict(rate=0.15, cv=0.15, pair_correlation=0.05, rate_agreement=0.95)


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
