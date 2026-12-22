"""Developmental rules: the extension points of growth.

Five phases, each a list of named rules in the plan (BodyPlan.rules); a rule acts only when the genes it reads are present,
so adding a rule to a plan never changes networks whose genomes do not use it. Rules must not draw random numbers.
  placement    PlacementContext: moves the local positions of a region's neurons, after their placement and before
               their sign is drawn (e.g. "mosaic": homotypic repulsion);
  shift, target, probability    GuidanceContext: axon guidance of a projection (below);
  weight       WeightContext: modifies the weights of a projection's new synapses before rounding and clipping
               (e.g. "receptor_sign": sign-inverting receptors).

Growth of a projection src -> dst (neurogenesis.development.grow):
  shift   = c                                         then every "shift" rule
  target  = sigmoid(4 B (pos_src - 1/2) + shift)      then every "target" rule      (positional chemoaffinity)
  p_ij    = p0 exp(-|pos_dst_j - target_i|^2 / 2 sigma^2)   then every "probability" rule
Synapses then form with probability p_ij. Rules are registered by name and listed per phase in the plan (BodyPlan.rules),
so new molecular mechanisms can be added without changing the engine. A rule receives a GuidanceContext and modifies it;
rules must not draw random numbers (development stays reproducible).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RULES = {"placement": {}, "shift": {}, "target": {}, "probability": {}, "weight": {}}
PAIR_RULES = {}      # probability rule name -> its per-pair form, used by the sparse search of large projections


@dataclass
class GuidanceContext:
    src: str
    dst: str
    pos_src: np.ndarray          # (Ns, 3) local positions
    pos_dst: np.ndarray          # (Nd, 3)
    inhibitory_src: np.ndarray   # (Ns,) bool
    identity_src: np.ndarray | None   # (Ns,) int, molecular identity of the source neurons (None: untyped region)
    gd: dict                     # the projection's genes (genome["guidance"][(src, dst)])
    shift: np.ndarray | None = None
    target: np.ndarray | None = None
    p: np.ndarray | None = None
    id_src: np.ndarray | None = None  # (Ns,) and (Nd,) tissue indices, set when pos_src is only a part of the region
    id_dst: np.ndarray | None = None


@dataclass
class PlacementContext:
    region: str
    pos: np.ndarray              # (n, 3) local positions, modified in place by rules
    genome: dict


@dataclass
class WeightContext:
    src: str
    dst: str
    pre: np.ndarray              # (S,) source index within the region of each new synapse
    post: np.ndarray             # (S,) target index within the region
    w: np.ndarray                # (S,) float weights (sign from the source neuron), modified by rules
    gd: dict


def register(phase, name, pairs=None):
    """Decorator: register a rule for a phase ("placement", "shift", "target", "probability" or "weight").

    A probability rule changes the dense matrix ctx.p (Ns x Nd). Large projections never build that matrix, so a
    probability rule also gives `pairs`, the same rule for a list of candidate pairs: `pairs(ctx, pre, post)`, with pre and
    post indices into ctx.pos_src and ctx.pos_dst, returns one value per pair: a factor on its probability (float), or
    True / False to keep or drop the pair (bool), or None for no change. Without `pairs`, the rule works only on
    projections small enough for the dense matrix."""
    if pairs is not None and phase != "probability":
        raise ValueError("only probability rules have a per-pair form")

    def deco(fn):
        RULES[phase][name] = fn
        PAIR_RULES.pop(name, None) if phase == "probability" else None
        if pairs is not None:
            PAIR_RULES[name] = pairs
        return fn
    return deco


def apply_pair_rules(names, ctx, pre, post, p):
    """The probability rules `names`, in order, on candidate pairs (pre, post) with probabilities p; returns the kept
    (pre, post, p). O(pairs)."""
    for name in names:
        if name not in RULES["probability"]:
            raise ValueError(f"Unknown probability rule: {name!r}")
        if name not in PAIR_RULES:
            raise NotImplementedError(f"Probability rule '{name}' is not supported in sparse guidance mode: register it "
                                      f"with a per-pair form, register(\"probability\", {name!r}, pairs=fn)")
        f = PAIR_RULES[name](ctx, pre, post)
        if f is None:
            continue
        f = np.asarray(f)
        if f.dtype == bool:
            pre, post, p = pre[f], post[f], p[f]
        else:
            p = p * f
    return pre, post, p


@register("shift", "identity_offset")
def identity_offset(ctx):
    """Each molecular identity of the source region adds its own target offset (genes gd["type_c"], K x 3)."""
    if ctx.identity_src is not None and "type_c" in ctx.gd:
        ctx.shift = ctx.shift + np.asarray(ctx.gd["type_c"], float)[ctx.identity_src]


@register("target", "lamina")
def lamina(ctx):
    """Laminar targeting: the target depth (w) is set by the source neuron's channel, read from its w label
    (gd["lamina"]: one depth per channel, channels evenly spaced on w)."""
    if "lamina" in ctx.gd:
        lam = np.asarray(ctx.gd["lamina"], float)
        ctx.target = ctx.target.copy()
        ctx.target[:, 2] = lam[np.clip(np.round(ctx.pos_src[:, 2] * (len(lam) - 1)).astype(int), 0, len(lam) - 1)]


def _identity_expression_pairs(ctx, pre, post):
    if ctx.identity_src is not None and "type_s" in ctx.gd:
        return np.clip(np.asarray(ctx.gd["type_s"], float)[ctx.identity_src], 0.0, 1.0)[pre]


def _no_autapse_pairs(ctx, pre, post):
    if ctx.src == ctx.dst:
        return pre != post if ctx.id_src is None else ctx.id_src[pre] != ctx.id_dst[post]


def _source_sign_pairs(ctx, pre, post):
    if ctx.gd.get("source") in ("exc", "inh"):
        return (ctx.inhibitory_src[pre] == (ctx.gd["source"] == "inh")).astype(float)


@register("probability", "identity_expression", pairs=_identity_expression_pairs)
def identity_expression(ctx):
    """Each identity expresses the projection's guidance receptor at its own level (gd["type_s"], K values in [0, 1])."""
    if ctx.identity_src is not None and "type_s" in ctx.gd:
        ctx.p = ctx.p * np.clip(np.asarray(ctx.gd["type_s"], float)[ctx.identity_src], 0.0, 1.0)[:, None]


@register("probability", "no_autapse", pairs=_no_autapse_pairs)
def no_autapse(ctx):
    """No synapse from a neuron onto itself."""
    if ctx.src == ctx.dst:
        np.fill_diagonal(ctx.p, 0.0)


@register("probability", "source_sign", pairs=_source_sign_pairs)
def source_sign(ctx):
    """gd["source"] = "exc" or "inh": the projection is made only by excitatory or only by inhibitory neurons."""
    if ctx.gd.get("source") in ("exc", "inh"):
        ctx.p = ctx.p * (ctx.inhibitory_src == (ctx.gd["source"] == "inh"))[:, None]


@register("target", "topographic")
def topographic(ctx):
    """Point-to-point map (matched gradients): along the axes set in gd["topographic"] (e.g. [1, 1, 0]), the target equals
    the source's own local position, instead of the sigmoid map."""
    if "topographic" in ctx.gd:
        m = np.asarray(ctx.gd["topographic"], bool)
        ctx.target = ctx.target.copy()
        ctx.target[:, m] = ctx.pos_src[:, m]


_EXPR_NORMS = ("minmax", "none")


@register("target", "expression_gradient")
def expression_gradient(ctx):
    """Chemoaffinity read from graded receptor expression (Sperry, 1963, PNAS; EphA / ephrin-A and EphB / ephrin-B
    gradients, McLaughlin & O'Leary, 2005, Annu Rev Neurosci): along each listed axis the target logit is
    4 sum_g gain_g sign_g (e_g - 1/2) + shift, e_g the source cell's normalised expression of gene g.

    gd["expression_gradient"]: a list of entries, or {"genes": [...], "mode": ...}. Each entry:
      gene: name in tissue.expression_names (or an int column); axis: 0, 1 or 2 (target u, v, w);
      gain (default 1); sign: +1 / "attract" (high expression -> high target coordinate) or -1 / "repel";
      normalize: "minmax" (default, over all source cells of the projection: ctx.expression_src_all when streamed
      growth passes one chunk; a constant gene gives 1/2, i.e. no map along its axis) or "none" (raw levels, expected
      in [0, 1]).
    mode: "replace" (default; the listed axes ignore B) or "modulate" (the terms are added to the logit of the current
    target). Requires ctx.expression_src (set by grow_axons from tissue.expression); a missing gene raises ValueError.
    """
    spec = ctx.gd.get("expression_gradient")
    if spec is None:
        return
    entries, mode = (spec.get("genes", []), spec.get("mode", "replace")) if isinstance(spec, dict) else (spec, "replace")
    if mode not in ("replace", "modulate"):
        raise ValueError(f"expression_gradient: mode {mode!r} is not 'replace' or 'modulate'")
    expr = getattr(ctx, "expression_src", None)
    if expr is None or np.asarray(expr).size == 0:
        raise ValueError(f"expression_gradient: projection {ctx.src}->{ctx.dst} has no source expression; "
                         f"run 'express' before 'grow_axons'")
    expr = np.asarray(expr, float)
    expr_all = getattr(ctx, "expression_src_all", None)
    expr_all = expr if expr_all is None else np.asarray(expr_all, float)
    names = list(getattr(ctx, "expression_names", None) or [])
    shift = np.broadcast_to(np.asarray(ctx.shift if ctx.shift is not None else 0.0, float), ctx.target.shape)
    logit = np.zeros_like(ctx.target)
    axes = set()
    for e in entries:
        gene = e["gene"]
        if isinstance(gene, str):
            if gene not in names:
                raise ValueError(f"expression_gradient: gene {gene!r} is not in expression_names {names}; name the "
                                 f"columns with express(names=...)")
            col = names.index(gene)
        else:
            col = int(gene)
            if not 0 <= col < expr.shape[1]:
                raise ValueError(f"expression_gradient: column {col} is outside the {expr.shape[1]} expression columns")
        axis = int(e["axis"])
        if axis not in (0, 1, 2):
            raise ValueError(f"expression_gradient: axis {axis} is not 0, 1 or 2")
        sign = e.get("sign", 1)
        sign = {"attract": 1.0, "repel": -1.0}.get(sign, sign) if isinstance(sign, str) else float(sign)
        if sign not in (1.0, -1.0):
            raise ValueError(f"expression_gradient: sign {e.get('sign')!r} is not +1, -1, 'attract' or 'repel'")
        norm = e.get("normalize", "minmax")
        if norm not in _EXPR_NORMS:
            raise ValueError(f"expression_gradient: normalize {norm!r} is not one of {_EXPR_NORMS}")
        x = expr[:, col]
        if norm == "minmax":
            x_all = expr_all[:, col]
            lo, span = x_all.min(), x_all.max() - x_all.min()
            x = (x - lo) / span if span > 0 else np.full_like(x, 0.5)
        logit[:, axis] += 4.0 * float(e.get("gain", 1.0)) * sign * (x - 0.5)
        axes.add(axis)
    if not axes:
        return
    m = sorted(axes)
    t = np.clip(ctx.target[:, m], 1e-12, 1.0 - 1e-12)
    base = shift[:, m] if mode == "replace" else np.log(t / (1.0 - t))
    ctx.target = ctx.target.copy()
    ctx.target[:, m] = 1.0 / (1.0 + np.exp(-np.clip(base + logit[:, m], -30.0, 30.0)))


_LIGAND_PROFILES = ("exp", "linear")


def _ligand_profile(spec, coord):
    """Ligand level at local coordinates `coord` (in [0, 1]) for an analytic profile, and its inverse t(L).
    "exp": L = exp(rate (t - 1)), "linear": L = floor + (1 - floor) t; "reverse": true mirrors t -> 1 - t."""
    kind = spec.get("profile", "exp")
    if kind not in _LIGAND_PROFILES:
        raise ValueError(f"ligand_matching: ligand profile {kind!r} is not one of {_LIGAND_PROFILES}")
    rev = bool(spec.get("reverse", False))
    if kind == "exp":
        rate = float(spec.get("rate", 2.0))
        if rate <= 0:
            raise ValueError(f"ligand_matching: exp profile rate {rate} must be > 0")
        lo = np.exp(-rate)
        fwd = lambda t: np.exp(rate * (t - 1.0))                                  # noqa: E731
        inv = lambda L: 1.0 + np.log(np.clip(L, lo, 1.0)) / rate                  # noqa: E731
    else:
        floor = float(spec.get("floor", 0.0))
        if not 0.0 <= floor < 1.0:
            raise ValueError(f"ligand_matching: linear profile floor {floor} must be in [0, 1)")
        fwd = lambda t: floor + (1.0 - floor) * t                                 # noqa: E731
        inv = lambda L: (np.clip(L, floor, 1.0) - floor) / (1.0 - floor)          # noqa: E731
    if rev:
        return fwd(1.0 - coord), (lambda L: 1.0 - inv(L))
    return fwd(coord), inv


def _isotonic(y, w):
    """Weighted least-squares non-decreasing fit of y (pool adjacent violators; len(y) is a small number of bins)."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2)
            wts[-1] += w2
            cnt[-1] += c2
    return np.repeat(vals, cnt)


def _measured_inverse(coord, L):
    """Inverse t(L) of a ligand read from target cells: mean level in up to 64 bins along the axis, made monotone
    (direction from the sign of the correlation, pool adjacent violators), then interpolated. O(Nd)."""
    nb = int(np.clip(len(coord) // 8, 2, 64))
    b = np.minimum((np.clip(coord, 0.0, 1.0) * nb).astype(int), nb - 1)
    n = np.bincount(b, minlength=nb).astype(float)
    keep = n > 0
    tc = (np.bincount(b, coord, nb)[keep] / n[keep])
    lv = (np.bincount(b, L, nb)[keep] / n[keep])
    if len(tc) < 2 or np.ptp(L) == 0:
        raise ValueError("ligand_matching: the target cells' ligand is constant along the axis; it cannot set a map")
    up = np.corrcoef(tc, lv)[0, 1] >= 0 if np.ptp(lv) > 0 else True
    fit = _isotonic(lv if up else -lv, n[keep])
    fit = fit if up else -fit
    order = np.argsort(fit, kind="stable")
    fs, ts = fit[order], tc[order]
    u, start = np.unique(fs, return_index=True)            # flat runs: one level, their mean coordinate
    tm = np.add.reduceat(ts, start) / np.diff(np.r_[start, len(ts)])
    return lambda x: np.interp(x, u, tm) if len(u) > 1 else np.full_like(np.asarray(x, float), tm[0])


@register("target", "ligand_matching")
def ligand_matching(ctx):
    """Receptor–ligand matching with competition for target space (EphA / ephrin-A countergradients).

    Each source axon carries a receptor level R (sum of the listed source expression columns, raw levels); the target
    carries a ligand L along one axis, read from target cells' expression or an analytic profile. Two terms, blended
    in target coordinates with weight `competition` c in [0, 1]:
      absolute (c = 0; Gierer, 1983, Proc R Soc Lond B): the axon goes where its signal balances a set point,
        R L(t) = s0 for "repel" (high R -> low ligand), L(t) = s0 R for "attract";
      relative (c = 1; Reber et al., 2004, Nature; Brown et al., 2000, Cell): axons sort by R among all axons of the
        projection and share the target cells in order of ligand level (1D monotone matching of the two distributions,
        so each target cell receives the same share of axons). Raising R in a subset of axons (e.g. an EphA3 knock-in)
        therefore moves the other axons too, which a purely absolute rule cannot do.

    gd["ligand_matching"]: an entry or a list of entries, one per axis:
      receptor: gene name or list of names in tissue.expression_names (or int columns); levels are summed, >= 0;
      ligand: gene name (target cells' expression) or {"profile": "exp", "rate": k} / {"profile": "linear",
        "floor": f}, optionally "reverse": true (default: increasing along the axis);
      axis: 0, 1 or 2; sign: "repel" (default) or "attract"; competition: c (default 1);
      set_point: s0, required when c < 1;
      reverse: {"ligand": gene name(s) on the source cells, "weight": w} (optional; relative matching only, c = 1):
        reverse signalling by a countergradient ligand on the axons (e.g. retinal ephrin-A repelled by target EphA;
        Rashid et al., 2005, Neuron): axons are ranked by R - w A instead of R (A: summed axon ligand levels, >= 0).
        The target side is unchanged, since only the order of target positions matters in relative matching.
    The listed axes replace the target from B. Deterministic, O(Ns log Ns + Nd); in streamed growth the ranking uses
    every source cell of the projection (ctx.expression_src_all), not only the chunk.
    """
    spec = ctx.gd.get("ligand_matching")
    if spec is None:
        return
    entries = [spec] if isinstance(spec, dict) else list(spec)
    expr = getattr(ctx, "expression_src", None)
    if expr is None or np.asarray(expr).size == 0:
        raise ValueError(f"ligand_matching: projection {ctx.src}->{ctx.dst} has no source expression; "
                         f"run 'express' before 'grow_axons'")
    expr = np.asarray(expr, float)
    expr_all = np.asarray(getattr(ctx, "expression_src_all", None) if getattr(ctx, "expression_src_all", None)
                          is not None else expr, float)
    names = list(getattr(ctx, "expression_names", None) or [])

    def col(g, width):
        if isinstance(g, str):
            if g not in names:
                raise ValueError(f"ligand_matching: gene {g!r} is not in expression_names {names}; name the columns "
                                 f"with express(names=...)")
            return names.index(g)
        c = int(g)
        if not 0 <= c < width:
            raise ValueError(f"ligand_matching: column {c} is outside the {width} expression columns")
        return c

    target = ctx.target.copy()
    for e in entries:
        axis = int(e["axis"])
        if axis not in (0, 1, 2):
            raise ValueError(f"ligand_matching: axis {axis} is not 0, 1 or 2")
        sign = e.get("sign", "repel")
        if sign not in ("repel", "attract", 1, -1):
            raise ValueError(f"ligand_matching: sign {sign!r} is not 'repel' or 'attract'")
        repel = sign in ("repel", -1)
        c = float(e.get("competition", 1.0))
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"ligand_matching: competition {c} is not in [0, 1]")
        rec = e["receptor"]
        cols = [col(g, expr.shape[1]) for g in (rec if isinstance(rec, (list, tuple)) else [rec])]
        R, R_all = expr[:, cols].sum(1), expr_all[:, cols].sum(1)
        if np.any(R_all < 0):
            raise ValueError("ligand_matching: receptor levels must be >= 0")
        rev = e.get("reverse")
        S, S_all = R, R_all                                       # ranking score
        if rev is not None:
            if c != 1.0:
                raise ValueError("ligand_matching: 'reverse' is defined for relative matching only (competition 1)")
            w_rev = float(rev.get("weight", 1.0))
            if w_rev < 0:
                raise ValueError(f"ligand_matching: reverse weight {w_rev} must be >= 0")
            rl = rev["ligand"]
            rcols = [col(g, expr.shape[1]) for g in (rl if isinstance(rl, (list, tuple)) else [rl])]
            A, A_all = expr[:, rcols].sum(1), expr_all[:, rcols].sum(1)
            if np.any(A_all < 0):
                raise ValueError("ligand_matching: reverse ligand levels must be >= 0")
            S, S_all = R - w_rev * A, R_all - w_rev * A_all

        coord = ctx.pos_dst[:, axis]
        lig = e["ligand"]
        if isinstance(lig, dict):
            L_dst, inv = _ligand_profile(lig, coord)
        else:
            dexp = getattr(ctx, "expression_dst", None)
            if dexp is None or np.asarray(dexp).size == 0:
                raise ValueError(f"ligand_matching: ligand gene {lig!r} needs target expression; run 'express' on the "
                                 f"target region or give an analytic profile")
            dexp = np.asarray(dexp, float)
            L_dst = dexp[:, col(lig, dexp.shape[1])]
            inv = _measured_inverse(coord, L_dst)

        t = np.zeros(len(R))
        if c > 0:
            s = np.sort(S_all)
            q = (np.searchsorted(s, S, "left") + np.searchsorted(s, S, "right")) / (2.0 * len(s))   # mid-rank in (0, 1)
            t += c * inv(np.quantile(L_dst, 1.0 - q if repel else q))
        if c < 1:
            if "set_point" not in e:
                raise ValueError("ligand_matching: competition < 1 needs a 'set_point' (s0)")
            s0 = float(e["set_point"])
            Lstar = s0 / np.maximum(R, 1e-12) if repel else s0 * R
            t += (1.0 - c) * inv(np.clip(Lstar, L_dst.min(), L_dst.max()))
        target[:, axis] = np.clip(t, 0.0, 1.0)
    ctx.target = target


@register("placement", "mosaic")
def mosaic(ctx, iters=None):
    """Homotypic repulsion (regular mosaics of a cell type): genome["mosaic"][region] = {"spacing": d, "iters": n}; cells
    closer than d in the (u, v) plane push each other apart, n deterministic relaxation steps."""
    mg = ctx.genome.get("mosaic", {}).get(ctx.region)
    if not mg or len(ctx.pos) < 2:
        return
    d0 = float(mg["spacing"])
    for _ in range(int(mg.get("iters", 20))):
        uv = ctx.pos[:, :2]
        diff = uv[:, None, :] - uv[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        push = np.clip(d0 - dist, 0.0, None) / np.maximum(dist, 1e-9)   # coincident cells (diff = 0) do not move each other
        np.fill_diagonal(push, 0.0)
        ctx.pos[:, :2] = np.clip(uv + 0.5 * (push[:, :, None] * diff).sum(1), 0.0, 1.0)


@register("weight", "receptor_sign")
def receptor_sign(ctx):
    """gd["receptor"] = "inverting": the postsynaptic receptor inverts the transmitter's effect (e.g. a metabotropic
    glutamate receptor that closes a cation channel), so an excitatory source inhibits this target and vice versa."""
    if ctx.gd.get("receptor") == "inverting":
        from ..pharmacology import Receptor
        sign, gain = Receptor("inverting", sign=-1).resolved(None, ctx.gd)
        ctx.w = float(sign) * ctx.w * gain
