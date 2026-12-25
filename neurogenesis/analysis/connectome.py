"""Statistical connectome measures (J10): degrees, reciprocity, distance- and common-neighbour-dependent connection
probability, weight distributions, 3-cell motifs, directed simplices (NumPy).

The same functions run on grown networks and on imported connectomes. Connectivity is given as arrays of presynaptic
and postsynaptic cell indices (`Tissue.connectivity.pre / post`, `SNNNetwork.synapse_arrays`) and the number of cells
`n`; multiple synapses between the same ordered pair count as one connection and self-connections are ignored, so every
measure is on the binary directed graph A (A_ij = 1 if i connects to j). Vocabulary of statistical connectome analysis:
Song et al. 2005, PLoS Biol (reciprocity, motifs); Perin et al. 2011, PNAS (common neighbours); Reimann et al. 2017,
Front Comput Neurosci and 2019, Nat Commun (directed simplices); Connectome-Manipulator, Pokorny et al. 2025.

Costs: O(N + E) for degrees and reciprocity; O(E log E) for weights; O(pairs within d_max) for distance bins (cell list);
O(sum_k deg_k^2) for common neighbours and the triad census; directed simplices grow with the number of simplices found (bounded by `max_simplices`).
"""
from __future__ import annotations

import itertools
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..spatial import CellList, _concat_ranges


def edges(pre, post, n: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, int]:
    """(pre, post, n) of the binary directed graph: unique ordered pairs, self-connections removed, sorted by (pre,
    post). n defaults to 1 + the largest index."""
    pre = np.asarray(pre, np.int64).ravel()
    post = np.asarray(post, np.int64).ravel()
    if pre.shape != post.shape:
        raise ValueError("pre and post must have the same length")
    if n is None:
        n = int(max(pre.max(initial=-1), post.max(initial=-1)) + 1)
    if len(pre) and (min(pre.min(), post.min()) < 0 or max(pre.max(), post.max()) >= n):
        raise ValueError(f"cell indices must lie in [0, {n})")
    keep = pre != post
    key = np.unique(pre[keep] * n + post[keep])
    return key // n, key % n, int(n)


def degrees(pre, post, n: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(in-degree, out-degree) of every cell in the binary directed graph."""
    a, b, n = edges(pre, post, n)
    return np.bincount(b, minlength=n), np.bincount(a, minlength=n)


def _skewness(x) -> float:
    x = np.asarray(x, float)
    sd = x.std()
    return float(np.mean((x - x.mean()) ** 3) / sd ** 3) if sd > 0 else 0.0


def degree_stats(pre, post, n: Optional[int] = None) -> Dict[str, float]:
    """Mean, s.d. and skewness of in- and out-degrees (skewness 0 for a constant degree). A heavier out-degree tail
    gives out_skew > in_skew."""
    k_in, k_out = degrees(pre, post, n)
    if len(k_in) == 0:
        return dict(in_mean=float("nan"), in_sd=float("nan"), in_skew=float("nan"),
                    out_mean=float("nan"), out_sd=float("nan"), out_skew=float("nan"))
    return dict(in_mean=float(k_in.mean()), in_sd=float(k_in.std()), in_skew=_skewness(k_in),
                out_mean=float(k_out.mean()), out_sd=float(k_out.std()), out_skew=_skewness(k_out))


def reciprocity(pre, post, n: Optional[int] = None) -> Dict[str, float]:
    """Reciprocal connections of the binary directed graph:

    - `fraction`: fraction of connections i -> j whose reverse j -> i exists;
    - `pairs`: number of reciprocally connected unordered pairs;
    - `overrepresentation`: fraction / p, with p = E / (n (n - 1)) the connection probability (1 when reciprocal
      pairs are as frequent as in a random graph of the same density; Song et al. 2005 report about 4 in rat cortex);
    - `r`: Pearson correlation between A_ij and A_ji over ordered pairs i != j, (R / M - p^2) / (p (1 - p)) with R
      ordered reciprocal pairs and M = n (n - 1) (0 for an Erdos-Renyi graph, 1 when every connection is reciprocal).

    nan without connections. O(E log E)."""
    a, b, n = edges(pre, post, n)
    E = len(a)
    if E == 0 or n < 2:
        return dict(fraction=float("nan"), pairs=0, overrepresentation=float("nan"), r=float("nan"))
    key = a * n + b
    rev = b * n + a
    R = int(np.isin(rev, key, assume_unique=True).sum())
    M = n * (n - 1)
    p = E / M
    frac = R / E
    r = (R / M - p * p) / (p * (1 - p)) if 0 < p < 1 else float("nan")
    return dict(fraction=float(frac), pairs=R // 2, overrepresentation=float(frac / p), r=float(r))


def distance_dependent_probability(positions, pre, post, bins: Sequence[float], cells=None) -> Dict[str, np.ndarray]:
    """Connection probability as a function of distance (space units): for each bin [bins[k], bins[k+1]), the number of
    ordered pairs (i, j), i != j, at that distance and the fraction of them with i -> j. Pairs come from the cell list,
    so memory is O(pairs within bins[-1]) and `bins[-1]` must be finite. `cells` restricts both ends of the pairs to
    those cells (default all). Returns {"bins", "pairs", "connected", "probability"} (probability nan for an empty
    bin)."""
    pos = np.asarray(positions, np.float64)
    bins = np.asarray(bins, np.float64)
    if bins.ndim != 1 or len(bins) < 2 or not np.all(np.diff(bins) > 0) or not np.isfinite(bins[-1]):
        raise ValueError("bins must be finite, increasing edges (at least 2)")
    n = len(pos)
    idx = np.arange(n) if cells is None else np.unique(np.asarray(cells, np.int64))
    nb = len(bins) - 1
    pairs = np.zeros(nb, np.int64)
    connected = np.zeros(nb, np.int64)
    if len(idx):
        d_max = float(bins[-1])
        q, k, d = CellList(pos[idx], d_max).query_radius(pos[idx], d_max, return_distances=True)
        ok = (idx[q] != idx[k]) & (d >= bins[0]) & (d < d_max)
        pairs = np.bincount(np.searchsorted(bins, d[ok], side="right") - 1, minlength=nb)[:nb]
        a, b, _ = edges(pre, post, n)
        sel = np.zeros(n, bool)
        sel[idx] = True
        m = sel[a] & sel[b]
        de = np.linalg.norm(pos[a[m]] - pos[b[m]], axis=1)
        inb = (de >= bins[0]) & (de < d_max)
        connected = np.bincount(np.searchsorted(bins, de[inb], side="right") - 1, minlength=nb)[:nb]
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = np.where(pairs > 0, connected / np.maximum(pairs, 1), np.nan)
    return dict(bins=bins, pairs=pairs, connected=connected, probability=prob)


def _neighbour_lists(a, b, n):
    """CSR lists of the undirected neighbours of every cell (union of in- and out-neighbours)."""
    u = np.unique(np.concatenate([a * n + b, b * n + a]))
    src, dst = u // n, u % n
    ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])
    return ptr, dst


def common_neighbour_probability(pre, post, n: Optional[int] = None, positions=None, d_max: Optional[float] = None,
                                 max_cn: int = 10, max_pairs: int = 50_000_000) -> Dict[str, np.ndarray]:
    """Connection probability of ordered pairs (i, j), i != j, as a function of their number of common neighbours
    (cells connected to or from both, ignoring direction; Perin et al. 2011, PNAS). `positions` and `d_max` restrict
    the pairs to those closer than d_max. Counts of pairs with 0 common neighbours are exact (all pairs minus the
    others; the cell list gives the pairs within d_max). Pairs with more than `max_cn` common neighbours are counted in
    the last bin. Returns {"cn", "pairs", "connected", "probability"}. Cost O(sum_k deg_k^2) to list the 2-paths;
    raises if that exceeds `max_pairs`."""
    a, b, n = edges(pre, post, n)
    ptr, nb = _neighbour_lists(a, b, n)
    deg = np.diff(ptr)
    n_paths = int(np.sum(deg.astype(np.int64) ** 2))
    if n_paths > max_pairs:
        raise ValueError(f"common_neighbour_probability: {n_paths} two-paths exceed max_pairs={max_pairs}")
    # every pair (i, j) of neighbours of a middle cell k is a 2-path i - k - j
    mid = np.repeat(np.arange(n), deg)                   # one entry (k, i) per neighbour i of k, i = nb
    reps = deg[mid]                                      # each (k, i) pairs with every j in N(k)
    i = np.repeat(nb, reps)
    j = nb[_concat_ranges(ptr[mid], reps)] if len(reps) else np.zeros(0, np.int64)
    ok = i != j
    key = i[ok] * n + j[ok]
    pair_key, cn = np.unique(key, return_counts=True)
    if positions is not None and d_max is not None:
        pos = np.asarray(positions, np.float64)
        pi, pj = pair_key // n, pair_key % n
        near = np.linalg.norm(pos[pi] - pos[pj], axis=1) < d_max
        pair_key, cn = pair_key[near], cn[near]
        q, k, _ = CellList(pos, float(d_max)).query_radius(pos, float(d_max), return_distances=True)
        total = int(np.sum(q != k))
        conn_mask = np.linalg.norm(pos[a] - pos[b], axis=1) < d_max
        conn_key = (a * n + b)[conn_mask]
    else:
        total = n * (n - 1)
        conn_key = a * n + b
    cn = np.minimum(cn, max_cn)
    pairs = np.bincount(cn, minlength=max_cn + 1).astype(np.int64)
    pairs[0] = total - len(pair_key)
    is_conn = np.isin(pair_key, conn_key, assume_unique=True)
    connected = np.bincount(cn[is_conn], minlength=max_cn + 1).astype(np.int64)
    connected[0] = len(conn_key) - int(is_conn.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = np.where(pairs > 0, connected / np.maximum(pairs, 1), np.nan)
    return dict(cn=np.arange(max_cn + 1), pairs=pairs, connected=connected, probability=prob)


def directed_simplices(pre, post, n: Optional[int] = None, max_dim: int = 7,
                       max_simplices: int = 20_000_000) -> np.ndarray:
    """Number of directed simplices of each dimension 0..max_dim in the directed flag complex of the graph (Reimann et
    al. 2017, Front Comput Neurosci): a k-simplex is an ordered list of k + 1 distinct cells (v0, ..., vk) with
    v_a -> v_b for every a < b (v0 is the source, vk the sink). Dimension 0 counts cells, 1 connections; a reciprocal
    pair gives two 1-simplices. Simplices are listed level by level, extending each (k-1)-simplex by the
    out-neighbours of its sink that receive from every other vertex; memory and time grow with the number of simplices
    (raises if a level would exceed `max_simplices`). Trailing zeros are kept up to max_dim."""
    a, b, n = edges(pre, post, n)
    counts = np.zeros(max_dim + 1, np.int64)
    counts[0] = n
    if max_dim < 1 or len(a) == 0:
        return counts
    key = a * n + b                                       # sorted (edges() sorts by pre, then post)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))])
    S = np.stack([a, b], axis=1)                          # 1-simplices
    counts[1] = len(S)
    for dim in range(2, max_dim + 1):
        sink = S[:, -1]
        reps = ptr[sink + 1] - ptr[sink]
        if int(reps.sum()) > max_simplices:
            raise ValueError(f"directed_simplices: more than max_simplices={max_simplices} candidates in dimension {dim}")
        w = b[_concat_ranges(ptr[sink], reps)]
        rows = np.repeat(np.arange(len(S)), reps)
        ok = np.ones(len(w), bool)
        for col in range(S.shape[1] - 1):
            v = S[rows, col]
            k = v * n + w
            pos = np.searchsorted(key, k)
            ok &= (pos < len(key)) & (key[np.minimum(pos, len(key) - 1)] == k)
        S = np.concatenate([S[rows[ok]], w[ok, None]], axis=1)
        counts[dim] = len(S)
        if len(S) == 0:
            break
    return counts


def weight_distribution(pre, post, weight, n: Optional[int] = None, sign: int = 1) -> Dict[str, float]:
    """Distribution of connection strengths `|w|` (toolbox units) of the excitatory (`sign` 1) or inhibitory (-1)
    connections. The strength of a connection is the summed weight of all synapses from i to j; self-connections and sums
    of the other sign or zero are left out. Strengths of cortical connections are close to log-normal, with a few strong ones
    that carry much of the total (Song et al. 2005, PLoS Biol).

    Returns `connections`, `mean`, `sd`, `cv`, `skew`, `log_mean` and `log_sd` (natural log: the two parameters of a
    log-normal), `gini` (0 = all equal) and `top_share`, the share of the summed strength in the strongest 10 % of the
    connections (0.1 = all equal). nan without connections."""
    pre, post = np.asarray(pre, np.int64).ravel(), np.asarray(post, np.int64).ravel()
    w = np.asarray(weight, np.float64).ravel()
    if not len(pre) == len(post) == len(w):
        raise ValueError("pre, post and weight must have the same length")
    if sign not in (1, -1):
        raise ValueError("sign must be 1 (excitatory) or -1 (inhibitory)")
    keep = pre != post
    if n is None:
        n = int(max(pre.max(initial=-1), post.max(initial=-1)) + 1)
    _, where = np.unique(pre[keep] * n + post[keep], return_inverse=True)
    x = np.bincount(where, weights=w[keep]) * sign if keep.any() else np.zeros(0)
    x = np.sort(x[x > 0])
    if len(x) == 0:
        return dict(connections=0, **{k: float("nan") for k in
                                      ("mean", "sd", "cv", "skew", "log_mean", "log_sd", "gini", "top_share")})
    m, total, lx = len(x), float(x.sum()), np.log(x)
    top = m / 10.0                                                       # the last connection may count in part
    k = int(np.floor(top))
    share = (x[m - k:].sum() + (top - k) * (x[m - k - 1] if k < m else 0.0)) / total
    return dict(connections=m, mean=float(x.mean()), sd=float(x.std()), cv=float(x.std() / x.mean()), skew=_skewness(x),
                log_mean=float(lx.mean()), log_sd=float(lx.std()),
                gini=float(2.0 * np.sum(np.arange(1, m + 1) * x) / (m * total) - (m + 1) / m), top_share=float(share))


# The 16 classes of directed 3-cell graphs in the M-A-N notation (mutual, asymmetric and null pairs; Holland & Leinhardt
# 1970), each with one example. D: down (diverging), U: up (converging), C: cyclic or chain, T: transitive.
_TRIADS = {
    "003": (), "012": ("ab",), "102": ("ab", "ba"), "021D": ("ba", "bc"), "021U": ("ab", "cb"), "021C": ("ab", "bc"),
    "111D": ("ab", "ba", "cb"), "111U": ("ab", "ba", "bc"), "030T": ("ab", "bc", "ac"), "030C": ("ab", "bc", "ca"),
    "201": ("ab", "ba", "bc", "cb"), "120D": ("ba", "bc", "ac", "ca"), "120U": ("ab", "cb", "ac", "ca"),
    "120C": ("ab", "bc", "ac", "ca"), "210": ("ab", "bc", "cb", "ac", "ca"),
    "300": ("ab", "ba", "bc", "cb", "ac", "ca")}
TRIADS = tuple(_TRIADS)
MOTIFS = TRIADS[3:]                                                      # the 13 connected ones


def _triad_codes() -> np.ndarray:
    """Class index of each of the 64 graphs on (k, i, j); bits: k->i, i->k, k->j, j->k, i->j, j->i."""
    bits = {"ki": 1, "ik": 2, "kj": 4, "jk": 8, "ij": 16, "ji": 32}
    table = np.zeros(64, np.int64)
    for t, arcs in enumerate(_TRIADS.values()):
        for perm in itertools.permutations("kij"):
            name = dict(zip("abc", perm))
            table[sum(bits[name[a] + name[b]] for a, b in arcs)] = t
    return table


_TRIAD_OF_CODE = _triad_codes()


def triad_census(pre, post, n: Optional[int] = None, max_pairs: int = 50_000_000) -> Dict[str, int]:
    """Number of 3-cell subgraphs of each of the 16 directed classes, over all n (n - 1) (n - 2) / 6 triples (triad
    census, Holland & Leinhardt 1970; the 13 connected classes are the 3-cell motifs of Milo et al. 2002, Science, and Song
    et al. 2005, PLoS Biol). Names: see `TRIADS`; "030T" is the feed-forward triangle, "030C" the cycle. Exact. Lists the
    pairs of neighbours of every cell: O(sum_k deg_k^2); raises above `max_pairs`."""
    a, b, n = edges(pre, post, n)
    key = a * n + b
    ptr, nb = _neighbour_lists(a, b, n)
    deg = np.diff(ptr)
    n_paths = int(np.sum(deg.astype(np.int64) * (deg - 1) // 2))
    if n_paths > max_pairs:
        raise ValueError(f"triad_census: {n_paths} pairs of neighbours exceed max_pairs={max_pairs}")

    def has(i, j):
        q = i * n + j
        p = np.minimum(np.searchsorted(key, q), max(len(key) - 1, 0))
        return (key[p] == q).astype(np.int64) if len(key) else np.zeros(len(q), np.int64)

    third = np.zeros(16, np.int64)                                       # triangles are met 3 times, open triples once
    mid = np.repeat(np.arange(n), deg)
    rank = np.arange(len(nb)) - ptr[mid]
    later = deg[mid] - rank - 1                                          # neighbours of k after i in its sorted list
    ends = np.cumsum(later)
    start = 0
    while start < len(nb):                                               # blocks of about 4 million triples
        stop = int(np.searchsorted(ends, (ends[start - 1] if start else 0) + 4_000_000, side="right"))
        stop = max(start + 1, stop)
        sel = np.arange(start, stop)
        k, i = np.repeat(mid[sel], later[sel]), np.repeat(nb[sel], later[sel])
        j = nb[_concat_ranges(sel + 1, later[sel])] if later[sel].sum() else np.zeros(0, np.int64)
        ij, ji = has(i, j), has(j, i)
        code = has(k, i) + 2 * has(i, k) + 4 * has(k, j) + 8 * has(j, k) + 16 * ij + 32 * ji
        closed = (ij + ji) > 0
        third += np.bincount(_TRIAD_OF_CODE[code[closed]], minlength=16)
        third += 3 * np.bincount(_TRIAD_OF_CODE[code[~closed]], minlength=16)
        start = stop
    counts = third // 3
    mutual = np.array([int(t[0]) for t in TRIADS])
    asymmetric = np.array([int(t[1]) for t in TRIADS])
    pairs = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
    M = len(a) - len(pairs)
    A = len(pairs) - M
    counts[2] = M * max(n - 2, 0) - int(np.sum(counts * mutual))         # triples with one connected pair only
    counts[1] = A * max(n - 2, 0) - int(np.sum(counts * asymmetric))
    counts[0] = n * (n - 1) * (n - 2) // 6 - int(counts[1:].sum())
    return {t: int(c) for t, c in zip(TRIADS, counts)}


def motif_ratios(pre, post, n: Optional[int] = None, max_pairs: int = 50_000_000) -> Dict[str, float]:
    """Count of each connected 3-cell motif divided by the count expected if pairs of cells were independent, with the
    same numbers of one-way and two-way connected pairs as in the network (the comparison of Song et al. 2005): a ratio
    above 1 is an excess that connection density and reciprocity do not explain. nan where nothing is expected."""
    a, b, n = edges(pre, post, n)
    census = triad_census(a, b, n, max_pairs)
    pairs = n * (n - 1) / 2
    if pairs == 0:
        return {t: float("nan") for t in MOTIFS}
    connected = len(np.unique(np.minimum(a, b) * n + np.maximum(a, b)))
    p2 = (len(a) - connected) / pairs                                    # two-way pairs
    p1 = (connected - (len(a) - connected)) / pairs                      # one-way pairs
    dyad = {0: 1.0 - p1 - p2, 1: p1 / 2.0, 2: p1 / 2.0, 3: p2}           # probability of each state of one pair
    codes = np.arange(64)
    prob = np.array([dyad[c & 3] * dyad[(c >> 2) & 3] * dyad[(c >> 4) & 3] for c in codes])
    expected = np.bincount(_TRIAD_OF_CODE, weights=prob, minlength=16) * n * (n - 1) * (n - 2) / 6
    return {t: float(census[t] / e) if e > 0 else float("nan") for t, e in zip(MOTIFS, expected[3:])}


def summary(pre, post, n: Optional[int] = None, positions=None, bins=None, max_dim: int = 4, weight=None) -> Dict[str, object]:
    """Degree statistics, reciprocity, directed simplex counts up to `max_dim` and, with `positions` and `bins`, the
    distance-dependent connection probability, in one dict. With `weight`, also `weights` (`weight_distribution` of the
    excitatory and of the inhibitory connections) and `motifs` (`triad_census`)."""
    if weight is not None:
        extra = dict(weights=dict(excitatory=weight_distribution(pre, post, weight, n, 1),
                                  inhibitory=weight_distribution(pre, post, weight, n, -1)),
                     motifs=triad_census(pre, post, n))
    a, b, n = edges(pre, post, n)
    out: Dict[str, object] = dict(n=n, connections=len(a))
    out.update(degree_stats(a, b, n))
    out["reciprocity"] = reciprocity(a, b, n)
    out["simplices"] = directed_simplices(a, b, n, max_dim)
    if positions is not None and bins is not None:
        out["distance"] = distance_dependent_probability(positions, a, b, bins)
    if weight is not None:
        out.update(extra)
    return out
