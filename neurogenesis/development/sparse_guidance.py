"""Sparse guidance (D2): synapse formation from the guidance rules without an all-pairs matrix.

`sparse_guidance` draws, for each source cell, candidate targets within `c` x `sigma` of its guided target position
through a `CellList` (O(N k)) and applies the per-pair form of each probability rule; `exact=True` evaluates every pair as the dense legacy rule does, for tests.
"""
import numpy as np
from typing import Tuple, Any

from neurogenesis.spatial import CellList
from neurogenesis.development.rules import RULES, GuidanceContext, apply_pair_rules

def sparse_guidance(
    ctx: GuidanceContext,
    plan: Any,
    rng: np.random.Generator,
    c: float = 5.0,
    exact: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes synaptic connections using sparse candidate selection or dense exact match.

    Returns:
        pre (np.ndarray): Source indices of formed synapses.
        post (np.ndarray): Target indices of formed synapses.
        p_formed (np.ndarray): The probabilities used to form these synapses (can be used for debugging).
    """
    gd = ctx.gd
    sigma = float(gd.get("sigma", 0.1))  # defaults as in grow_axons
    p0 = float(gd.get("p0", 0.0))

    if exact:
        # EXACT MODE: Identical to dense grow.py
        d2 = ((ctx.pos_dst[None, :, :] - ctx.target[:, None, :]) ** 2).sum(-1)
        ctx.p = p0 * np.exp(-d2 / (2 * sigma ** 2))
        
        for r in plan.rules.get("probability", ()):
            RULES["probability"][r](ctx)
            
        rnd = rng.random(ctx.p.shape)
        pre, post = np.nonzero(rnd < ctx.p)
        return pre, post, ctx.p[pre, post]
    
    # SPARSE MODE
    radius = c * sigma
    cl = CellList(ctx.pos_dst, cutoff=radius)
    # Query targets within radius of each ctx.target
    pre, post, dists = cl.query_radius(ctx.target, radius, return_distances=True)
    
    if len(pre) == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0, dtype=float)
        
    p_sparse = p0 * np.exp(-(dists ** 2) / (2 * sigma ** 2))
    
    pre, post, p_sparse = apply_pair_rules(plan.rules.get("probability", ()), ctx, pre, post, p_sparse)

    # Independent pair evaluation
    formed = rng.random(len(p_sparse)) < p_sparse
    pre = pre[formed]
    post = post[formed]
    p_sparse = p_sparse[formed]
    
    return pre, post, p_sparse
