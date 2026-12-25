"""Stochastic synapse remodelling driven by chemistry, competition and correlated activity (C8).

The projection src -> dst is remodelled by a Markov chain over synapse counts (Koulakov & Tsigankov 2004, BMC Neurosci
5:30; Tsigankov & Koulakov 2006, J Comput Neurosci 21:101-114; as implemented for model comparison by Hjorth et al.
2015, Dev Neurobiol 75:641-666). Each step proposes adding one synapse unit between a random source cell i and a random
target cell j, then removing one existing unit chosen uniformly among all units; each proposal is accepted with
probability 1 / (1 + exp(4 dE)), where dE is the change of

  E = sum_ij n_ij E_chem(i, j)                                         chemistry (labels on both sides)
    + sum_i [A n_i^alpha + B n_i^beta] + sum_j [D n_j^delta + E n_j^epsilon]   competition (synapses per axon / target)
    - gamma/2 sum_ijkl n_ij n_kl C(i, k) U(j, l)                       correlated activity (Hebbian)

with n_ij the number of synapse units from i to j, E_chem(i, j) = sum_p alpha_p S_p(i) D_p(j) for label pairs p (a
source label times a target label; a positive alpha repels, a negative one attracts), C(i, k) = exp(-|x_i - x_k| / b)
the correlation of source activity (e.g. the measured correlation length of retinal waves) and U(j, l) =
exp(-|y_j - y_l|^2 / (2 a^2)) for target cells within 4a (U = 1 for j = l), the neighbour term scaled by `scaling`
(default 1e4 / N_dst); with activity, C is a dense table, so N_src <= 4096. With `jump_radius` > 0 an axon grows
locally: a source that already has units may add one only on a target within that distance of a target it innervates
(a source without units may start anywhere). With `label_noise` > 0 every cell reads and carries its labels with a
relative Gaussian error. Positions are local coordinates of each region's box (`bounds_min` / `bounds_size`, else the
cells' bounding box). The chain draws all its random numbers from the stage's stream in NumPy, so its result does not
depend on whether Numba (optional extra `fast`) compiles the kernel; without Numba it runs in pure Python (only for
small tissues).
"""
from typing import Any, Dict, Tuple

import numpy as np

from neurogenesis.params import resolve, worst_case
from neurogenesis.stages.base import register_stage
from neurogenesis.tissue import SparseConnectivity, Tissue

_COMP_DEFAULTS = dict(A=-500.0, B=1.0, D=1.0, E=0.0, alpha=0.5, beta=2.0, delta=2.0, epsilon=0.5)
_BLOCK = 1 << 18                      # steps per block of random numbers (5 float64 each: 10 MB)
_DENSE_MAX_SRC = 4096                 # activity: dense (Ns, Ns) correlation table up to this many source cells (128 MB)


def _chain(n_steps, u, S, Dm, Cm, gamma, scaling, comp, nb_ptr, nb_idx, nb_u, jump_ptr, jump_idx,
           pre, w, n_con, tot_src, tot_dst, fen, total):
    """Runs `n_steps` add/remove proposal pairs with the uniforms u (n_steps, 5); updates the state arrays in place
    and returns the new total number of units. Cm: (Ns, Ns) source correlations (unused without activity); pre / w:
    (Nd, maxc) source indices and unit counts per target; fen: a Fenwick tree over tot_dst for sampling a unit
    uniformly; jump_ptr / jump_idx: targets within the jump radius of each target, itself included (CSR; jump_ptr of
    length 1 = no restriction)."""
    local = jump_ptr.shape[0] > 1
    Ns = S.shape[0]
    Nd = Dm.shape[0]
    maxc = pre.shape[1]
    A, B, D, E, al, be, de, ep = comp[0], comp[1], comp[2], comp[3], comp[4], comp[5], comp[6], comp[7]
    for s in range(n_steps):
        for phase in range(2):
            if phase == 0:                                             # propose adding a unit i -> j
                j = min(int(u[s, 0] * Nd), Nd - 1)
                i = min(int(u[s, 1] * Ns), Ns - 1)
                acc = u[s, 2]
                sign = 1.0
                if local and tot_src[i] > 0:                           # is there a unit of i within the jump radius?
                    near = False
                    for q in range(jump_ptr[j], jump_ptr[j + 1]):
                        l = jump_idx[q]
                        for m2 in range(n_con[l]):
                            if pre[l, m2] == i:
                                near = True
                                break
                        if near:
                            break
                    if not near:
                        continue
            else:                                                      # propose removing a random existing unit
                if total <= 0:
                    break
                r = u[s, 3] * total                                    # unit index -> target j (Fenwick descent)
                j = 0
                step = 1
                while step * 2 <= Nd:
                    step *= 2
                pos = 0
                while step > 0:
                    if pos + step <= Nd and fen[pos + step - 1] <= r:
                        pos += step
                        r -= fen[pos - 1]
                    step //= 2
                j = min(pos, Nd - 1)
                if n_con[j] == 0:
                    continue
                m = 0                                                  # unit within target j -> source i
                acc_w = 0.0
                for m in range(n_con[j]):
                    acc_w += w[j, m]
                    if acc_w > r:
                        break
                i = pre[j, m]
                acc = u[s, 4]
                sign = -1.0
            na = tot_src[i]
            nd = tot_dst[j]
            nn = na + sign
            dn = nd + sign
            e_comp = (A * (nn ** al - na ** al) + B * (nn ** be - na ** be)
                      + D * (dn ** de - nd ** de) + E * (dn ** ep - nd ** ep))
            e_chem = 0.0
            for k in range(S.shape[1]):
                e_chem += S[i, k] * Dm[j, k]
            e_act = 0.0
            if gamma > 0.0:
                neigh = 0.0
                for q in range(nb_ptr[j], nb_ptr[j + 1]):
                    l = nb_idx[q]
                    cw = 0.0
                    for m2 in range(n_con[l]):
                        cw += Cm[i, pre[l, m2]] * w[l, m2]
                    neigh += nb_u[q] * cw
                own = 0.0
                n_ij = 0.0
                for m2 in range(n_con[j]):
                    k2 = pre[j, m2]
                    own += Cm[i, k2] * w[j, m2]
                    if k2 == i:
                        n_ij = w[j, m2]
                # self pair: (n+1)^2 - n^2 = 2n + 1 when adding, n^2 - (n-1)^2 = 2n - 1 when removing
                own += (n_ij + 1.0) if sign > 0 else (n_ij - 1.0)
                e_act = -gamma * (scaling * neigh + own)
            d_e = e_comp + sign * (e_chem + e_act)
            x = 4.0 * d_e
            p = 0.0 if x > 700.0 else 1.0 / (1.0 + np.exp(x))
            if acc >= p:
                continue
            # apply
            found = -1
            for m2 in range(n_con[j]):
                if pre[j, m2] == i:
                    found = m2
                    break
            if sign > 0:
                if found >= 0:
                    w[j, found] += 1.0
                else:
                    if n_con[j] >= maxc:
                        continue                                       # target full: proposal dropped
                    pre[j, n_con[j]] = i
                    w[j, n_con[j]] = 1.0
                    n_con[j] += 1
            else:
                w[j, found] -= 1.0
                if w[j, found] <= 0.0:
                    last = n_con[j] - 1
                    pre[j, found] = pre[j, last]
                    w[j, found] = w[j, last]
                    pre[j, last] = -1
                    w[j, last] = 0.0
                    n_con[j] -= 1
            tot_src[i] += sign
            tot_dst[j] += sign
            total += sign
            idx = j + 1                                                # Fenwick update
            while idx <= Nd:
                fen[idx - 1] += sign
                idx += idx & (-idx)
    return total


try:                                                                   # optional extra "fast"
    from numba import njit
    _chain_fast = njit(cache=True)(_chain)
except ImportError:                                                    # pragma: no cover - exercised without numba
    _chain_fast = _chain


def _local(tissue, idx, name, bounds_min, bounds_size):
    p = tissue.positions[idx]
    if name in bounds_min and name in bounds_size:
        return (p - np.asarray(bounds_min[name], float)) / np.asarray(bounds_size[name], float)
    lo, hi = p.min(0), p.max(0)
    return (p - lo) / np.maximum(hi - lo, 1e-9)


def _labels(tissue, idx, genes, what):
    names = list(tissue.expression_names)
    cols = []
    for g in (genes if isinstance(genes, (list, tuple)) else [genes]):
        if isinstance(g, str):
            if g not in names:
                raise ValueError(f"stochastic_wiring: {what} gene {g!r} is not in expression_names {names}")
            cols.append(names.index(g))
        else:
            cols.append(int(g))
    return tissue.expression[idx][:, cols].sum(1).astype(np.float64)


def _neighbours(xy, radius, with_self):
    """Targets within `radius` of each target as (ptr, idx), sorted, and the squared distances."""
    from neurogenesis.spatial import CellList
    qi, qj = CellList(xy, radius).query_radius(xy, radius)
    keep = qi != qj
    qi, qj = qi[keep], qj[keep]
    if with_self:
        qi, qj = np.r_[qi, np.arange(len(xy))], np.r_[qj, np.arange(len(xy))]
    order = np.lexsort((qj, qi))
    qi, qj = qi[order], qj[order]
    ptr = np.r_[0, np.cumsum(np.bincount(qi, minlength=len(xy)))].astype(np.int64)
    return ptr, qj.astype(np.int64), ((xy[qi] - xy[qj]) ** 2).sum(1)


@register_stage("stochastic_wiring")
class StochasticWiring:
    """Remodels the src -> dst synapses by a Markov chain over synapse units (module docstring). Neutral default
    `steps_per_target` 0 = no-op.

    Params: `projection` "src->dst" (region ids, or names in `region_map`); `chemistry`: list of {"src": gene(s) on
    source cells, "dst": gene(s) on target cells, "alpha": strength} (summed expression columns); `competition`: A, B,
    D, E and exponents alpha, beta, delta, epsilon (defaults of Tsigankov & Koulakov 2006); `activity`: {"gamma",
    "b" (source correlation length), "a" (target kernel width), "scaling" (default 1e4 / N_dst)}; `steps_per_target`
    (proposal pairs = steps_per_target * N_dst); `max_connections` (100) distinct sources per target; `weight_unit`
    (100) weight per synapse unit, `w_clip` (2047); `conduction_velocity` (1), `max_delay` (255); `bounds_min` /
    `bounds_size` per region name; `jump_radius` (0 = unrestricted; in local coordinates of the target region) and
    `label_noise` (0; SD of the error relative to each label, drawn once per cell and label from the stage's stream,
    labels never below 0). Existing src -> dst synapses are the initial state (one unit each) and are replaced;
    other synapses are kept. Memory O(N_dst * max_connections + neighbour pairs); time O(steps * K_nb * max_connections)
    with activity (K_nb target neighbours within 4a), O(steps) without.
    """

    @staticmethod
    def cost(N: int, E: int, params: Dict[str, Any]) -> Tuple[int, int]:
        spt = float(worst_case(params.get("steps_per_target"), 0))
        maxc = int(worst_case(params.get("max_connections"), 100))
        act = worst_case(params.get("activity"), {}) or {}
        k_nb = 50 if float(act.get("gamma", 0) or 0) > 0 else 0
        steps = spt * N
        dense = min(N, _DENSE_MAX_SRC) ** 2 * 8 if k_nb else 0
        block = int(min(_BLOCK, steps)) * 40                           # random numbers of one block
        if float(worst_case(params.get("jump_radius"), 0) or 0) > 0:
            return (N * maxc * 12 + N * (k_nb + 58) * 16 + block + dense,
                    int(steps * 2 * (20 + (k_nb + 50) * maxc * 4 + maxc * 4)))
        return N * maxc * 12 + N * (k_nb + 8) * 16 + block + dense, int(steps * 2 * (20 + k_nb * maxc * 4 + maxc * 4))

    def run(self, tissue: Tissue, params: Dict[str, Any], genome: Dict[str, Any], fields: Dict[str, Any],
            rng: np.random.Generator) -> Tissue:
        spt = float(resolve(params.get("steps_per_target", 0), genome, fields))
        if spt <= 0:
            return tissue
        proj = str(resolve(params.get("projection"), genome, fields))
        if "->" not in proj:
            raise ValueError(f"stochastic_wiring: projection {proj!r} is not 'src->dst'")
        s_name, d_name = proj.split("->")
        region_map = resolve(params.get("region_map", {}), genome, fields) or {}
        try:
            s_reg, d_reg = int(region_map.get(s_name, s_name)), int(region_map.get(d_name, d_name))
        except (TypeError, ValueError):
            raise ValueError(f"stochastic_wiring: {proj!r} does not name region ids; add names to 'region_map'") from None
        alive = np.flatnonzero(tissue.alive)
        src = alive[tissue.region[alive] == s_reg]
        dst = alive[tissue.region[alive] == d_reg]
        if len(src) == 0 or len(dst) == 0:
            return tissue
        bmin = resolve(params.get("bounds_min", {}), genome, fields) or {}
        bsize = resolve(params.get("bounds_size", {}), genome, fields) or {}
        src_xy = np.ascontiguousarray(_local(tissue, src, s_name, bmin, bsize), np.float64)
        dst_xy = _local(tissue, dst, d_name, bmin, bsize)

        chem = resolve(params.get("chemistry", []), genome, fields) or []
        S = np.zeros((len(src), max(1, len(chem))))
        Dm = np.zeros((len(dst), max(1, len(chem))))
        noise = float(resolve(params.get("label_noise", 0.0), genome, fields))
        if noise < 0:
            raise ValueError("stochastic_wiring: label_noise must be >= 0")
        errors = {}                                                     # one error per cell and label, also if reused

        def read(idx, genes, what):
            x = _labels(tissue, idx, genes, what)
            if noise > 0:
                key = (what, str(genes))
                if key not in errors:
                    errors[key] = rng.standard_normal(len(idx))
                x = x * np.maximum(0.0, 1.0 + noise * errors[key])
            return x
        for p, c in enumerate(chem):
            S[:, p] = read(src, c["src"], "source")
            Dm[:, p] = float(c.get("alpha", 1.0)) * read(dst, c["dst"], "target")
        comp_cfg = dict(_COMP_DEFAULTS, **(resolve(params.get("competition", {}), genome, fields) or {}))
        comp = np.array([comp_cfg[k] for k in ("A", "B", "D", "E", "alpha", "beta", "delta", "epsilon")], np.float64)
        act = resolve(params.get("activity", {}), genome, fields) or {}
        gamma = float(act.get("gamma", 0.0))
        b = float(act.get("b", 0.11))
        a = float(act.get("a", 0.03))
        if gamma > 0 and (b <= 0 or a <= 0):
            raise ValueError("stochastic_wiring: activity 'a' and 'b' must be > 0")
        scaling = float(act.get("scaling", 1e4 / len(dst)) if act.get("scaling") is not None else 1e4 / len(dst))
        if gamma > 0:
            if len(src) > _DENSE_MAX_SRC:
                raise ValueError(f"stochastic_wiring: activity needs a dense {len(src)} x {len(src)} source correlation "
                                 f"table, above the limit {_DENSE_MAX_SRC} source cells")
            sq = (src_xy ** 2).sum(1)
            Cm = np.exp(-np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * src_xy @ src_xy.T, 0.0)) / b)
            np.fill_diagonal(Cm, 1.0)
        else:
            Cm = np.zeros((1, 1))

        # target neighbours within 4a (cell list), U Gaussian; CSR, excluding self
        if gamma > 0:
            nb_ptr, nb_idx, d2 = _neighbours(dst_xy, 4 * a, with_self=False)
            nb_u = np.exp(-d2 / (2 * a * a))
        else:
            nb_ptr, nb_idx, nb_u = np.zeros(len(dst) + 1, np.int64), np.zeros(0, np.int64), np.zeros(0)
        jump = float(resolve(params.get("jump_radius", 0.0), genome, fields))
        if jump < 0:
            raise ValueError("stochastic_wiring: jump_radius must be >= 0")
        if jump > 0:
            jump_ptr, jump_idx, _ = _neighbours(dst_xy, jump, with_self=True)
        else:
            jump_ptr, jump_idx = np.zeros(1, np.int64), np.zeros(0, np.int64)

        # initial state: existing src -> dst synapses, one unit each
        maxc = int(resolve(params.get("max_connections", 100), genome, fields))
        pre = -np.ones((len(dst), maxc), np.int64)
        w = np.zeros((len(dst), maxc))
        n_con = np.zeros(len(dst), np.int64)
        conn = tissue.connectivity if tissue.connectivity is not None else SparseConnectivity.empty()
        s_pos = -np.ones(len(tissue.alive), np.int64)
        s_pos[src] = np.arange(len(src))
        d_pos = -np.ones(len(tissue.alive), np.int64)
        d_pos[dst] = np.arange(len(dst))
        in_proj = (s_pos[conn.pre] >= 0) & (d_pos[conn.post] >= 0)
        for i0, j0 in zip(s_pos[conn.pre[in_proj]], d_pos[conn.post[in_proj]]):   # once, O(E_proj)
            hit = np.flatnonzero(pre[j0, :n_con[j0]] == i0)
            if hit.size:
                w[j0, hit[0]] += 1
            elif n_con[j0] < maxc:
                pre[j0, n_con[j0]] = i0
                w[j0, n_con[j0]] = 1
                n_con[j0] += 1
        tot_dst = w.sum(1)
        tot_src = np.bincount(pre[pre >= 0], w[pre >= 0], len(src)).astype(np.float64)
        fen = np.zeros(len(dst))
        for jj in range(len(dst)):                                      # Fenwick build, O(Nd log Nd)
            k = jj + 1
            while k <= len(dst):
                fen[k - 1] += tot_dst[jj]
                k += k & (-k)
        total = float(tot_dst.sum())

        n_steps = int(round(spt * len(dst)))
        done = 0
        while done < n_steps:
            nb = min(_BLOCK, n_steps - done)
            u = rng.random((nb, 5))
            total = _chain_fast(nb, u, S, Dm, Cm, gamma, scaling, comp, nb_ptr, nb_idx, nb_u,
                                jump_ptr, jump_idx, pre, w, n_con, tot_src, tot_dst, fen, total)
            done += nb

        # write back: replace the projection's synapses
        unit = int(resolve(params.get("weight_unit", 100), genome, fields))
        w_clip = int(resolve(params.get("w_clip", 2047), genome, fields))
        cv = float(resolve(params.get("conduction_velocity", 1.0), genome, fields))
        max_delay = int(resolve(params.get("max_delay", 255), genome, fields))
        jj, mm = np.nonzero(pre >= 0)
        new_pre, new_post, cnt = src[pre[jj, mm]], dst[jj], w[jj, mm]
        sgn = np.where(tissue.sign[new_pre] < 0, -1, 1)
        weight = (sgn * np.minimum(cnt * unit, w_clip)).astype(np.int32)
        dist = np.linalg.norm(tissue.positions[new_pre] - tissue.positions[new_post], axis=1)
        delay = np.clip(np.round(dist / cv), 1, max_delay).astype(np.int32)
        kept = conn.take(~in_proj)
        tissue.connectivity = kept.append(new_pre, new_post, weight, delay)
        tissue._stochastic_wiring_units = dict(pre=new_pre, post=new_post, units=cnt)     # in memory, for analyses
        return tissue
