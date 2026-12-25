"""Supervised fitting of `Fit` params to data targets (E2).

A `Fit(target, init, lo, hi)` param is a free number named `target`. Its fitted value is stored in the genome under
`params.FIT_KEY` ({target: value}), so `resolve` and `run_schedule` use it everywhere the Fit appears; without a
fitted value it resolves to `init`. `fit()` searches the values that make the developed tissue match measured targets::

    targets = [{"metric": "cell_count", "value": 800, "scale": 50},
               {"metric": "layer_thickness", "cell_type": 1, "axis": 2, "value": 0.2, "scale": 0.02}]
    result = fit(project, targets, seeds=(0, 1, 2))
    genome = result.genome                       # base genome + {"__fit__": {...}}

Each target is {"metric": name, "value": number, "scale": tolerance (default 1), "weight": 1, ...metric options}.
The loss of a candidate is the mean over development seeds of sum_k weight_k ((metric_k - value_k) / scale_k)^2, so
several seeds per evaluation make the fit robust to developmental noise. The default optimiser is a CMA-ES (Hansen &
Ostermeier 2001, Evol Comput) on the [0, 1]-coded Fit values: gradient free, robust to stochastic development, and
deterministic for a given `seed`. Metrics are registered with `@register_metric`; built in: cell_count, density,
layer_thickness, synapse_count, mean_in_degree, connection_probability, firing_rate, and the J10 / N6 measures
reciprocity, degree_skewness, simplex_count, arbor (a morphometric) and barcode_distance (TMD).

Before searching, `fit` measures the Jacobian of the metrics with respect to the Fit values (`jacobian`) and warns about
a Fit param that moves no target metric (it cannot be fitted from these targets: unused by the model, masked by a clip,
or outside the targets' reach) and about a target that no Fit param moves (it cannot be matched whatever the values).
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .params import FIT_KEY, collect_fits, collect_project_genes  # noqa: F401  (re-exported)
from .tissue import Tissue

METRICS: Dict[str, Callable[[Tissue, Dict[str, Any]], float]] = {}


def register_metric(name: str):
    """Registers metric(tissue, options) -> float under `name`."""
    def deco(f):
        METRICS[name] = f
        return f
    return deco


def select(tissue: Tissue, options: Dict[str, Any], prefix: str = "") -> np.ndarray:
    """Indices of living cells matching options `<prefix>region` and `<prefix>cell_type` (int or list; absent = all)."""
    mask = tissue.alive.copy()
    for key in ("region", "cell_type"):
        v = options.get(prefix + key)
        if v is not None:
            mask &= np.isin(getattr(tissue, key), np.asarray(v).ravel())
    return np.flatnonzero(mask)


@register_metric("cell_count")
def _cell_count(t: Tissue, o: Dict[str, Any]) -> float:
    """Number of living cells (optionally of a region / cell type)."""
    return float(len(select(t, o)))


@register_metric("density")
def _density(t: Tissue, o: Dict[str, Any]) -> float:
    """Selected cells per unit volume; option `volume` (space units cubed, required)."""
    return float(len(select(t, o))) / float(o["volume"])


@register_metric("layer_thickness")
def _layer_thickness(t: Tissue, o: Dict[str, Any]) -> float:
    """Extent of the selected cells along `axis` (0, 1, 2 or a vector; default 2): the `upper` minus `lower`
    percentiles (default 95 and 5) of their coordinates."""
    idx = select(t, o)
    if len(idx) < 2:
        return 0.0
    axis = o.get("axis", 2)
    x = t.positions[idx] @ (np.eye(3)[axis] if np.isscalar(axis) else np.asarray(axis, float) / np.linalg.norm(axis))
    return float(np.percentile(x, o.get("upper", 95)) - np.percentile(x, o.get("lower", 5)))


@register_metric("synapse_count")
def _synapse_count(t: Tissue, o: Dict[str, Any]) -> float:
    """Synapses between selected pre (`pre_region`, `pre_cell_type`) and post (`post_...`) cells."""
    c = t.connectivity
    pre_ok = np.zeros(len(t.alive), bool)
    pre_ok[select(t, o, "pre_")] = True
    post_ok = np.zeros(len(t.alive), bool)
    post_ok[select(t, o, "post_")] = True
    return float(np.sum(pre_ok[c.pre] & post_ok[c.post])) if len(c.pre) else 0.0


@register_metric("mean_in_degree")
def _mean_in_degree(t: Tissue, o: Dict[str, Any]) -> float:
    """Synapses per selected post cell (from selected pre cells)."""
    n = len(select(t, o, "post_"))
    return _synapse_count(t, o) / n if n else 0.0


@register_metric("connection_probability")
def _connection_probability(t: Tissue, o: Dict[str, Any]) -> float:
    """Fraction of (pre, post) pairs at distance in [`d_min`, `d_max`) (default 0, inf) that are connected; pairs come
    from the cell list when `d_max` is finite, so memory is O(pairs within d_max)."""
    from .spatial import CellList
    pre, post = select(t, o, "pre_"), select(t, o, "post_")
    if len(pre) == 0 or len(post) == 0:
        return 0.0
    d_min, d_max = float(o.get("d_min", 0.0)), float(o.get("d_max", np.inf))
    c = t.connectivity
    syn_d = np.linalg.norm(t.positions[c.post] - t.positions[c.pre], axis=1) if len(c.pre) else np.zeros(0)
    pre_ok = np.isin(c.pre, pre) & np.isin(c.post, post) & (syn_d >= d_min) & (syn_d < d_max) & (c.pre != c.post)
    connected = len(set(zip(c.pre[pre_ok].tolist(), c.post[pre_ok].tolist())))
    if np.isfinite(d_max):
        q, k, d = CellList(t.positions[post], d_max).query_radius(t.positions[pre], d_max, return_distances=True)
        n_pairs = int(np.sum((d >= d_min) & (d < d_max) & (pre[q] != post[k])))
    else:
        n_pairs = len(pre) * len(post) - len(np.intersect1d(pre, post))
    return connected / n_pairs if n_pairs else 0.0


@register_metric("firing_rate")
def _firing_rate(t: Tissue, o: Dict[str, Any]) -> float:
    """Mean rate (Hz) of the selected cells in a `lif_int` simulation of `ticks` (default 500) with a constant
    `ext_current` (default 0) and kernel seed `sim_seed` (default 0)."""
    from .stages.refinement import simulate_tissue
    t = copy.deepcopy(t)
    t.compact()
    ticks = int(o.get("ticks", 500))
    ext = np.full(len(t.alive), int(o.get("ext_current", 0)), np.int32)
    spikes = simulate_tissue(t, ticks, int(o.get("sim_seed", 0)), ext)
    idx = select(t, o)
    return float(spikes[:, idx].sum() * 1000.0 / (ticks * max(1, len(idx))))


_RASTERS: Optional[Dict[Any, np.ndarray]] = None              # rasters shared by the targets of one `target_loss` call


def _spike_raster(t: Tissue, o: Dict[str, Any]) -> np.ndarray:
    """(ticks, cells) raster of a `lif_int` run of `warmup` (default 200) + `ticks` (default 2000) ticks, without the
    warm-up. Input: a constant `ext_current` to all cells, and with `events` (ms after the warm-up) a current `amplitude`
    for `duration` ms (default 10) to the cells selected by `input_region` / `input_cell_type`."""
    from .stages.refinement import simulate_tissue
    ticks, warmup = int(o.get("ticks", 2000)), int(o.get("warmup", 200))
    events = np.asarray(o.get("events", ()), np.float64)
    key = (ticks, warmup, int(o.get("ext_current", 0)), int(o.get("sim_seed", 0)), tuple(events.tolist()),
           repr([o.get(k) for k in ("amplitude", "duration", "input_region", "input_cell_type")]))
    if _RASTERS is not None and key in _RASTERS:
        return _RASTERS[key]
    n = len(t.alive)
    ext = np.full(n, int(o.get("ext_current", 0)), np.int32)
    if len(events):
        on = np.zeros(warmup + ticks, bool)
        for e in np.round(events).astype(int) + warmup:
            on[max(0, e):max(0, e + int(o.get("duration", 10)))] = True
        ext = np.tile(ext, (warmup + ticks, 1))
        ext[np.ix_(on, select(t, o, "input_"))] += int(o.get("amplitude", 0))
    out = simulate_tissue(t, warmup + ticks, int(o.get("sim_seed", 0)), ext)[warmup:]
    if _RASTERS is not None:
        _RASTERS[key] = out
    return out


@register_metric("spike_statistic")
def _spike_statistic(t: Tissue, o: Dict[str, Any]) -> float:
    """One statistic of the selected cells in a `lif_int` run (`_spike_raster`: ticks, warmup, ext_current, events ...):
    `statistic` = rate (Hz), cv (of the inter-spike intervals) or pair_correlation (in bins of `bin_ms`, default 20). 0
    where the network is too silent for it."""
    from .analysis.spikes import spike_statistics
    name = o.get("statistic", "rate")
    if name not in ("rate", "cv", "pair_correlation"):
        raise ValueError(f"unknown spike statistic {name!r} (rate, cv, pair_correlation)")
    t = copy.deepcopy(t)
    t.compact()
    value = spike_statistics(_spike_raster(t, o), select(t, o), int(o.get("bin_ms", 20)))[name]
    return value if np.isfinite(value) else 0.0


@register_metric("psth_distance")
def _psth_distance(t: Tissue, o: Dict[str, Any]) -> float:
    """Root mean square difference (Hz) between the event histogram of the selected cells and `reference` (Hz per bin of
    `bin_ms`, default 10, from `before` ms ahead of the event). The events and the current they switch on are those of
    `_spike_raster`."""
    from .analysis.spikes import psth
    ref = np.asarray(o["reference"], np.float64)
    before, bin_ms = float(o.get("before", 100.0)), float(o.get("bin_ms", 10.0))
    t = copy.deepcopy(t)
    t.compact()
    _, rate = psth(_spike_raster(t, o), o["events"], before, len(ref) * bin_ms - before, bin_ms, select(t, o))
    return float(np.sqrt(np.mean((rate - ref) ** 2)))


def _subgraph(t: Tissue, o: Dict[str, Any], weights: bool = False):
    """(pre, post, n) of the connections among the selected cells, renumbered 0..n-1; with `weights`, also their weights."""
    idx = select(t, o)
    lut = np.full(len(t.alive), -1, np.int64)
    lut[idx] = np.arange(len(idx))
    c = t.connectivity
    if c is None or len(c.pre) == 0:
        none = np.zeros(0, np.int64)
        return (none, none, len(idx)) + ((none,) if weights else ())
    a, b = lut[c.pre], lut[c.post]
    m = (a >= 0) & (b >= 0)
    return (a[m], b[m], len(idx)) + ((c.weight[m],) if weights else ())


@register_metric("reciprocity")
def _reciprocity(t: Tissue, o: Dict[str, Any]) -> float:
    """Reciprocity among the selected cells (`analysis.connectome.reciprocity`); option `measure`: r (default),
    fraction or overrepresentation."""
    from .analysis.connectome import reciprocity
    return float(reciprocity(*_subgraph(t, o))[o.get("measure", "r")])


@register_metric("degree_skewness")
def _degree_skewness(t: Tissue, o: Dict[str, Any]) -> float:
    """Skewness of the in- (`direction`: "in", default) or out-degree ("out") among the selected cells."""
    from .analysis.connectome import degree_stats
    return float(degree_stats(*_subgraph(t, o))[o.get("direction", "in") + "_skew"])


@register_metric("simplex_count")
def _simplex_count(t: Tissue, o: Dict[str, Any]) -> float:
    """Number of directed simplices of dimension `dim` (default 2) among the selected cells
    (`analysis.connectome.directed_simplices`); `log` (default False) gives log10(1 + count)."""
    from .analysis.connectome import directed_simplices
    dim = int(o.get("dim", 2))
    v = float(directed_simplices(*_subgraph(t, o), max_dim=dim)[dim])
    return float(np.log10(1.0 + v)) if o.get("log", False) else v


@register_metric("weight_distribution")
def _weight_distribution(t: Tissue, o: Dict[str, Any]) -> float:
    """Distribution of connection strengths among the selected cells (`analysis.connectome.weight_distribution`); options
    `measure`: log_sd (default), log_mean, mean, sd, cv, skew, gini or top_share; `sign`: 1 (excitatory, default) or -1.
    0 without connections."""
    from .analysis.connectome import weight_distribution
    pre, post, n, w = _subgraph(t, o, weights=True)
    v = float(weight_distribution(pre, post, w, n, int(o.get("sign", 1)))[o.get("measure", "log_sd")])
    return v if np.isfinite(v) else 0.0


@register_metric("motif")
def _motif(t: Tissue, o: Dict[str, Any]) -> float:
    """3-cell motif `motif` (name in `analysis.connectome.MOTIFS`, default "030T", the feed-forward triangle) among the
    selected cells; `measure`: ratio (default, count over the count expected from independent pairs; 0 if none is
    expected) or count."""
    from .analysis.connectome import motif_ratios, triad_census
    name, measure = str(o.get("motif", "030T")), o.get("measure", "ratio")
    if measure not in ("ratio", "count"):
        raise ValueError(f"motif: unknown measure {measure!r} (use 'ratio' or 'count')")
    v = float((triad_census if measure == "count" else motif_ratios)(*_subgraph(t, o))[name])
    return v if np.isfinite(v) else 0.0


@register_metric("receptive_field")
def _receptive_field(t: Tissue, o: Dict[str, Any]) -> float:
    """Receptive fields of the post cells (`post_region`, `post_cell_type`) in the sheet of the pre cells (`pre_...`),
    `analysis.receptive_fields`. `measure`: size (default; mean s.d. in space units), elongation (mean, 1 = round), stimuli
    (mean number of effective inputs or spots), map_r2 (order of the map, 0 to 1), map_scatter, or driven (share of the
    cells with a field). `source`: "wiring" (default; direct excitatory synapses) or "spikes" (counts of a `lif_int`
    simulation in response to `spots` x `spots` spots, default 8, of `spot_radius`, each `ticks` long, default 50, after
    `blank` ticks, default 50, with current `ext_current`, default 400, into the inputs; the count without a stimulus is
    subtracted). `axes` of the sheet: default [0, 1]. 0 without fields."""
    from .analysis.receptive_fields import field_moments, spot_stimuli, topography, wiring_matrix
    measure, source, axes = o.get("measure", "size"), o.get("source", "wiring"), list(o.get("axes", (0, 1)))
    if measure not in ("size", "elongation", "stimuli", "map_r2", "map_scatter", "driven"):
        raise ValueError(f"receptive_field: unknown measure {measure!r}")
    if source not in ("wiring", "spikes"):
        raise ValueError(f"receptive_field: unknown source {source!r} (use 'wiring' or 'spikes')")
    pre, post = select(t, o, "pre_"), select(t, o, "post_")
    if len(pre) == 0 or len(post) == 0 or len(t.connectivity.pre) == 0:
        return 0.0
    if source == "wiring":
        c = t.connectivity
        where, responses = t.positions[pre][:, axes], wiring_matrix(c.pre, c.post, c.weight, pre, post)
    else:
        from .spiking.batch import simulate_counts
        row = np.cumsum(t.alive) - 1                              # the network has the living cells only
        where, lit = spot_stimuli(t.positions[pre][:, axes], int(o.get("spots", 8)), o.get("spot_radius"))
        ext = np.zeros((len(where) + 1, int(t.alive.sum())), np.int32)
        ext[1:, row[pre]] = lit * int(o.get("ext_current", 400))
        counts = simulate_counts([t.to_network()], [ext], ticks=int(o.get("ticks", 50)), blank=int(o.get("blank", 50)))[0]
        responses = (counts[1:].astype(float) - counts[0])[:, row[post]]
    f = field_moments(where, responses)
    if measure in ("map_r2", "map_scatter"):
        v = topography(t.positions[post][:, axes], f["centre"])[{"map_r2": "r2", "map_scatter": "scatter"}[measure]]
        return float(v) if np.isfinite(v) else 0.0
    if measure == "driven":
        return float(np.isfinite(f["size"]).mean())
    v = np.asarray(f[measure], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else 0.0


@register_metric("arbor")
def _arbor(t: Tissue, o: Dict[str, Any]) -> float:
    """Mean over the selected cells with arbors of a morphometric (`measure`, a key of
    `analysis.morphology.morphometrics`, default total_length); 0 without arbors."""
    from .analysis.morphology import morphometrics
    m = t.morphology
    if m is None or m.n_nodes == 0:
        return 0.0
    cells = np.intersect1d(select(t, o), np.unique(m.cell))
    if len(cells) == 0:
        return 0.0
    v = np.asarray(morphometrics(m, cells)[o.get("measure", "total_length")], float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else 0.0


@register_metric("barcode_distance")
def _barcode_distance(t: Tissue, o: Dict[str, Any]) -> float:
    """Persistence-image distance between the pooled TMD barcode of the selected cells' arbors and a reference
    barcode `bars` ([[birth, death], ...]); `feature` radial (default) or path. Use with value 0."""
    from .analysis.morphology import barcode_distance, tmd_barcodes
    m = t.morphology
    ref = np.asarray(o["bars"], float).reshape(-1, 2)
    if m is None or m.n_nodes == 0:
        return barcode_distance(np.zeros((0, 2)), ref)
    cells = np.intersect1d(select(t, o), np.unique(m.cell))
    bars = tmd_barcodes(m, o.get("feature", "radial"), cells)
    pooled = np.concatenate([bars[int(c)] for c in cells]) if len(cells) else np.zeros((0, 2))
    return barcode_distance(pooled, ref)


@register_metric("temporal_barcode_distance")
def _temporal_barcode_distance(t: Tissue, o: Dict[str, Any]) -> float:
    """Mean distance over growth steps between the pooled barcodes of the selected cells' growing arbors and a reference
    `bars` ({step: [[birth, death], ...]}); `feature` radial (default) or path. The arbors need `record_growth`. Use with
    value 0."""
    from .analysis.morphology import pooled_bars, temporal_barcode_distance, temporal_barcodes
    ref = {int(k): np.asarray(b, float).reshape(-1, 2) for k, b in o["bars"].items()}
    m = t.morphology
    if m is None or m.n_nodes == 0:
        return temporal_barcode_distance({}, ref)
    bars = temporal_barcodes(m, sorted(ref), o.get("feature", "radial"), select(t, o))
    return temporal_barcode_distance({k: pooled_bars(b) for k, b in bars.items()}, ref)


def target_loss(tissue: Tissue, targets: Sequence[Dict[str, Any]]) -> Tuple[float, List[float]]:
    """(sum_k weight ((metric - value) / scale)^2, list of metric values) of one tissue. Targets that need the same
    simulation share it."""
    global _RASTERS
    outer, _RASTERS = _RASTERS, {}
    try:
        return _target_loss(tissue, targets)
    finally:
        _RASTERS = outer


def _target_loss(tissue: Tissue, targets: Sequence[Dict[str, Any]]) -> Tuple[float, List[float]]:
    loss, values = 0.0, []
    for tg in targets:
        m_name = tg.get("metric") or tg.get("target")
        if not m_name:
            raise ValueError(f"target dict missing 'metric' or 'target': {tg}")
        if m_name not in METRICS:
            from .data.targets import TARGETS
            if m_name in TARGETS:
                spec = TARGETS[m_name]
                METRICS[m_name] = lambda t, o, _s=spec: _s(t, o)
            else:
                raise ValueError(f"unknown metric {m_name!r} (registered: {sorted(METRICS)})")
        m = METRICS[m_name](tissue, tg)
        values.append(m)
        loss += float(tg.get("weight", 1.0)) * ((m - float(tg["value"])) / float(tg.get("scale", 1.0))) ** 2
    return loss, values


def with_fit(genome: Dict[str, Any], values: Dict[str, float]) -> Dict[str, Any]:
    """Copy of a genome with fitted values set (merged with any already there)."""
    g = copy.deepcopy(genome)
    g[FIT_KEY] = {**g.get(FIT_KEY, {}), **{k: float(v) for k, v in values.items()}}
    return g


class HeldOutError(RuntimeError):
    """A target or a dataset marked as held out was given to code that fits."""


def refuse_held_out(targets: Sequence[Dict[str, Any]]) -> None:
    """Raises `HeldOutError` when a target carries `"held_out": true` (see `neurogenesis.study`)."""
    held = [str(t.get("name") or t.get("metric") or t.get("target")) for t in targets if t.get("held_out")]
    if held:
        raise HeldOutError(f"held-out targets cannot be used for fitting: {', '.join(held)} (evaluate them once, after "
                           "the fit, with neurogenesis.study)")


def in_condition(project: Dict[str, Any], genome: Dict[str, Any], condition: Dict[str, Any]
                 ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(project, genome) of an experimental condition: `genome` entries merged over the genome (nested dicts merge), and
    the stages named in `skip` left out. Every other stage keeps its random stream, which depends on its name."""
    unknown = set(condition) - {"genome", "skip", "description"}
    if unknown:
        raise ValueError(f"unknown entries in a condition: {sorted(unknown)} (known: genome, skip, description)")

    def merge(a, b):
        return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}
    skip = set(condition.get("skip", ()))
    names = [c.get("name", f"stage_{i}") for i, c in enumerate(project.get("schedule", []))]
    if skip - set(names):
        raise ValueError(f"a condition skips stages that the schedule does not have: {sorted(skip - set(names))}")
    kept = [dict(c, name=n) for n, c in zip(names, project.get("schedule", [])) if n not in skip]
    return dict(project, schedule=kept), merge(copy.deepcopy(genome), condition.get("genome", {}))


def evaluate(project: Dict[str, Any], genome: Dict[str, Any], targets: Sequence[Dict[str, Any]], seeds: Sequence[int],
             conditions: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[float, List[List[float]]]:
    """Mean target loss over development seeds, and the metric values per seed. A target with a `condition` is measured
    on tissue grown in that entry of `conditions` (`in_condition`, e.g. a mutant); the others on the project as it is."""
    from .stages.base import run_schedule
    groups: Dict[Optional[str], List[int]] = {}
    for i, t in enumerate(targets):
        groups.setdefault(t.get("condition"), []).append(i)
    missing = sorted(set(groups) - {None} - set(conditions or {}))
    if missing:
        raise ValueError(f"targets name conditions that are not defined: {missing}")
    setups = {c: (project, genome) if c is None else in_condition(project, genome, conditions[c]) for c in groups}
    losses, values = [], []
    for s in seeds:
        loss, v = 0.0, [0.0] * len(targets)
        for c, members in groups.items():
            part, found = target_loss(run_schedule(*setups[c], int(s)), [targets[i] for i in members])
            loss += part
            for i, x in zip(members, found):
                v[i] = x
        losses.append(loss)
        values.append(v)
    return float(np.mean(losses)), values


def cmaes(f: Callable[[np.ndarray], float], x0: np.ndarray, sigma0: float = 0.3, iterations: int = 30,
          popsize: Optional[int] = None, seed: int = 0, log: Optional[Callable[[dict], None]] = None):
    """Minimises f on [0, 1]^d with a CMA-ES (rank-one and rank-mu updates, cumulative step-size adaptation; Hansen
    2016, arXiv:1604.00772). Candidates are clipped to the cube. Returns (best x, best f, history)."""
    rng = np.random.default_rng(seed)
    d = len(x0)
    lam = popsize or 4 + int(3 * np.log(d))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w ** 2)
    cc = (4 + mueff / d) / (d + 4 + 2 * mueff / d)
    cs = (mueff + 2) / (d + mueff + 5)
    c1 = 2 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((d + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (d + 1)) - 1) + cs
    chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
    m, sigma = np.clip(np.asarray(x0, float), 0, 1), float(sigma0)
    C, pc, ps = np.eye(d), np.zeros(d), np.zeros(d)
    best_x, best_f = m.copy(), float(f(m))
    hist = [dict(iteration=-1, best=best_f, sigma=sigma)]
    for it in range(iterations):
        evals, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(evals, 1e-20))
        z = rng.standard_normal((lam, d))
        y = z @ (B * D).T
        X = np.clip(m + sigma * y, 0, 1)
        F = np.asarray([f(x) for x in X])
        o = np.argsort(F, kind="stable")
        if F[o[0]] < best_f:
            best_f, best_x = float(F[o[0]]), X[o[0]].copy()
        y_sel = (X[o[:mu]] - m) / sigma
        y_w = w @ y_sel
        m = m + sigma * y_w
        C_inv_sqrt = (B / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (C_inv_sqrt @ y_w)
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (it + 1))) < (1.4 + 2 / (d + 1)) * chi
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (not hsig) * cc * (2 - cc) * C) + cmu * (y_sel.T * w) @ y_sel
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chi - 1))
        sigma = float(min(sigma, 1.0))
        hist.append(dict(iteration=it, best=best_f, generation_best=float(F[o[0]]), sigma=sigma))
        if log:
            log(hist[-1])
    return best_x, best_f, hist


def jacobian(project: Dict[str, Any], targets: Sequence[Dict[str, Any]], genome: Optional[Dict[str, Any]] = None,
             seeds: Sequence[int] = (0, 1, 2), rel_step: float = 0.05,
             conditions: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[np.ndarray, List[str]]:
    """Sensitivity of the target metrics (mean over development seeds) to each Fit param, by central differences over
    +/- `rel_step` of the param's range (one-sided at a bound), around the genome's fitted values or the inits.
    Returns (matrix of shape targets x Fit params, in metric units per full range of the param; Fit names in order).
    Development is deterministic for given seeds, so a param that changes nothing gives exactly 0. Costs
    2 x params x seeds developments."""
    refuse_held_out(targets)
    genome = genome or {}
    fits = collect_fits(project)
    if not fits:
        return np.zeros((len(targets), 0)), []
    lo = np.asarray([f[2] for f in fits], np.float64)
    span = np.maximum(np.asarray([f[3] for f in fits], np.float64) - lo, 1e-12)
    current = genome.get(FIT_KEY, {})
    x0 = np.clip((np.asarray([current.get(f[0], f[1]) for f in fits], np.float64) - lo) / span, 0.0, 1.0)

    def mean_metrics(x):
        vals = {f[0]: float(v) for f, v in zip(fits, lo + x * span)}
        return np.mean(np.asarray(evaluate(project, with_fit(genome, vals), targets, seeds, conditions)[1], np.float64), axis=0)

    J = np.zeros((len(targets), len(fits)))
    for j in range(len(fits)):
        up, dn = x0.copy(), x0.copy()
        up[j], dn[j] = min(x0[j] + rel_step, 1.0), max(x0[j] - rel_step, 0.0)
        if up[j] > dn[j]:
            J[:, j] = (mean_metrics(up) - mean_metrics(dn)) / (up[j] - dn[j])
    return J, [f[0] for f in fits]


def identifiability_report(J: np.ndarray, names: Sequence[str], targets: Sequence[Dict[str, Any]],
                           rtol: float = 1e-9) -> Dict[str, Any]:
    """What the Jacobian says about the fit: Fit params that move no target (`unidentifiable`), targets that no param
    moves (`unreachable`), and the singular values of the Jacobian scaled by each target's tolerance and weight (the
    directions of parameter space the data constrain are those with a large singular value; `rank` counts those above
    `rtol` times the largest)."""
    scale = np.asarray([float(t.get("scale", 1.0)) / np.sqrt(max(float(t.get("weight", 1.0)), 1e-12)) for t in targets])
    Js = J / scale[:, None] if J.size else J
    sv = np.linalg.svd(Js, compute_uv=False) if Js.size else np.zeros(0)
    tiny = rtol * max(1.0, float(np.abs(Js).max()) if Js.size else 1.0)
    return {
        "unidentifiable": [n for j, n in enumerate(names) if not np.any(np.abs(Js[:, j]) > tiny)],
        "unreachable": [(t.get("metric") or t.get("target", "metric")) + (f" ({t['cell_type']})" if "cell_type" in t else "")
                        for i, t in enumerate(targets) if names and not np.any(np.abs(Js[i, :]) > tiny)],
        "singular_values": sv.tolist(),
        "rank": int(np.sum(sv > rtol * sv.max())) if sv.size and sv.max() > 0 else 0,
    }


@dataclass
class FitResult:
    values: Dict[str, float]                 # fitted value per Fit target
    loss: float                              # mean target loss over the fitting seeds
    genome: Dict[str, Any]                   # base genome with the fitted values (params.FIT_KEY)
    metrics: List[List[float]]               # metric values per seed at the fitted values
    history: List[dict] = field(default_factory=list)
    jacobian: Optional[np.ndarray] = None    # (targets x Fit params) d metric / d value, at the start (see `jacobian`)
    identifiability: Optional[Dict[str, Any]] = None   # `identifiability_report` of that Jacobian


def fit(project: Dict[str, Any], targets: Sequence[Dict[str, Any]], seeds: Sequence[int] = (0, 1, 2),
        genome: Optional[Dict[str, Any]] = None, iterations: int = 30, popsize: Optional[int] = None,
        sigma0: float = 0.3, seed: int = 0, log: Optional[Callable[[dict], None]] = None,
        check_identifiability: bool = True, conditions: Optional[Dict[str, Dict[str, Any]]] = None) -> FitResult:
    """Fits every Fit param of the project (`collect_fits`) to the targets with CMA-ES, starting from their init (or
    the values already in the genome). Deterministic for given seeds. A project without Fit params is evaluated as is.
    With `check_identifiability` (default) the Jacobian at the start is computed first (2 x params x seeds extra
    developments) and a warning names every Fit param that moves no target and every target no Fit param moves.
    Targets marked `"held_out": true` are refused; targets with a `condition` are measured in it (see `evaluate`)."""
    refuse_held_out(targets)
    genome = genome or {}
    fits = collect_fits(project)
    if not fits:
        loss, metrics = evaluate(project, genome, targets, seeds, conditions)
        return FitResult({}, loss, copy.deepcopy(genome), metrics)
    lo = np.asarray([f[2] for f in fits])
    span = np.maximum(np.asarray([f[3] for f in fits]) - lo, 1e-12)
    current = genome.get(FIT_KEY, {})
    x0 = (np.asarray([current.get(f[0], f[1]) for f in fits]) - lo) / span

    def values_of(x):
        return {f[0]: float(v) for f, v in zip(fits, lo + np.clip(x, 0, 1) * span)}

    def loss_of(x):
        return evaluate(project, with_fit(genome, values_of(x)), targets, seeds, conditions)[0]

    J = report = None
    if check_identifiability:
        J, names = jacobian(project, targets, genome, seeds, conditions=conditions)
        report = identifiability_report(J, names, targets)
        for n in report["unidentifiable"]:
            warnings.warn(f"Fit param {n!r} moves no target metric over +/-5% of its range on seeds {list(seeds)}: it "
                          f"cannot be fitted from these targets (unused by the model, masked by a clip, or outside "
                          f"their reach); drop it or add a target it affects", UserWarning, stacklevel=2)
        for t in report["unreachable"]:
            warnings.warn(f"target {t!r} responds to no Fit param: it cannot be matched whatever the fitted values; "
                          f"drop it, give it weight 0 (a diagnostic) or add a Fit param that acts on it",
                          UserWarning, stacklevel=2)
    x, best, hist = cmaes(loss_of, x0, sigma0=sigma0, iterations=iterations, popsize=popsize, seed=seed, log=log)
    g = with_fit(genome, values_of(x))
    loss, metrics = evaluate(project, g, targets, seeds, conditions)
    return FitResult(values_of(x), loss, g, metrics, hist, J, report)
