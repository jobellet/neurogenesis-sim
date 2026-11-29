"""The `ligand_matching` target rule: receptor–ligand countergradients with competition for target space (C8)."""
import numpy as np
import pytest

from neurogenesis.development.rules import RULES, GuidanceContext
from neurogenesis.params import Const
from neurogenesis.stages.base import Stage
from neurogenesis.tissue import Tissue

RULE = RULES["target"]["ligand_matching"]
N_SIDE = 20
NAMES = ["EphA", "EphA3", "ephrinA"]
LIGAND = {"profile": "exp", "rate": 2.0}


def _grid():
    g = (np.arange(N_SIDE) + 0.5) / N_SIDE
    return np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)


def _ctx(R, ki=None, spec=None, pos_dst=None, expr_dst=None, n=None):
    """Guidance context for sources at the grid positions with endogenous EphA R and knock-in EphA3 ki."""
    xy = _grid()
    n = len(xy) if n is None else n
    pos_src = np.c_[xy, np.zeros(len(xy))][:n]
    pos_dst = np.c_[xy, np.full(len(xy), 0.5)] if pos_dst is None else pos_dst
    expr = np.zeros((n, 3))
    expr[:, 0] = R[:n]
    if ki is not None:
        expr[:, 1] = ki[:n]
    ctx = GuidanceContext("ret", "sc", pos_src, pos_dst, np.zeros(n, bool), None,
                          {"ligand_matching": spec or {"receptor": ["EphA", "EphA3"], "ligand": LIGAND, "axis": 0}},
                          shift=np.zeros(3), target=np.full((n, 3), 0.5))
    ctx.expression_src = expr
    ctx.expression_names = list(NAMES)
    if expr_dst is not None:
        ctx.expression_dst = expr_dst
    return ctx


def _endogenous(x, steep=3.0):
    """EphA rising nasal -> temporal, exponential (steeper at high x), as in the mouse retina."""
    return 0.1 * np.exp(steep * x)


def _x():
    return _grid()[:, 0]


def _targets(ctx):
    RULE(ctx)
    return ctx.target[:, 0]


def test_wild_type_map_is_ordered_and_repulsive():
    x = _x()
    t = _targets(_ctx(_endogenous(x)))
    assert np.corrcoef(x, t)[0, 1] < -0.99          # high EphA (temporal) -> low ephrin-A (anterior)
    assert t.min() < 0.1 and t.max() > 0.9           # the whole target is used
    attract = _targets(_ctx(_endogenous(x), spec={"receptor": "EphA", "ligand": LIGAND, "axis": 0, "sign": "attract"}))
    assert np.allclose(attract, 1.0 - t, atol=0.06)


def test_each_target_cell_gets_an_equal_share():
    """Relative matching shares the target cells: half the axons land on each half of the target cells, whatever the
    ligand's shape."""
    x = _x()
    for lig in (LIGAND, {"profile": "linear"}, {"profile": "exp", "rate": 6.0}):
        t = _targets(_ctx(_endogenous(x), spec={"receptor": "EphA", "ligand": lig, "axis": 0}))
        assert abs(np.mean(t < 0.5) - 0.5) < 0.03


def test_large_knock_in_duplicates_the_map():
    """Isl2-EphA3 knock-in (Brown et al. 2000, Cell): extra EphA3 in an interspersed half of the axons, larger than
    the endogenous range, sends knock-in axons to the anterior half and the others to the posterior half, each in
    retinal order: a duplicated map."""
    x = _x()
    R = _endogenous(x)
    ki_mask = (np.arange(len(x)) % 2) == 0
    t = _targets(_ctx(R, ki=np.where(ki_mask, R.max() * 1.5, 0.0)))
    assert t[ki_mask].max() < 0.52 and t[~ki_mask].min() > 0.48
    for m in (ki_mask, ~ki_mask):
        assert np.corrcoef(x[m], t[m])[0, 1] < -0.99


def test_small_knock_in_collapses_where_endogenous_is_steep():
    """With a knock-in smaller than the endogenous range, knock-in and wild-type axons from the same retinal x are far
    apart where EphA is shallow (nasal) and close where it is steep (temporal): the map collapses temporally
    (Reber et al. 2004, Nature)."""
    x = _x()
    R = _endogenous(x)
    ki_mask = (np.arange(len(x)) % 2) == 0
    t = _targets(_ctx(R, ki=np.where(ki_mask, 0.3 * np.ptp(R), 0.0)))
    xs = np.unique(np.round(x, 6))
    gap = np.array([t[(np.round(x, 6) == v) & ~ki_mask].mean() - t[(np.round(x, 6) == v) & ki_mask].mean()
                    for v in xs])
    assert np.all(gap > -1e-9)                       # knock-in axons are always more anterior
    assert gap[:10].min() > 0.25                     # nasal half: two separate maps
    assert gap[-1] <= 1.0 / N_SIDE + 1e-9            # temporal edge: within one target row, the maps merge
    assert gap[-4:].max() <= 0.5 * gap[:10].min() + 1e-9


def test_competition_moves_wild_type_axons_absolute_does_not():
    x = _x()
    R = _endogenous(x)
    ki = np.where((np.arange(len(x)) % 2) == 0, R.max(), 0.0)
    wt = ki == 0
    for c, moved in ((1.0, True), (0.0, False)):
        spec = {"receptor": ["EphA", "EphA3"], "ligand": LIGAND, "axis": 0, "competition": c,
                "set_point": float(np.median(R)) * np.exp(-1.0)}
        base = _targets(_ctx(R, spec=dict(spec)))
        knock = _targets(_ctx(R, ki=ki, spec=dict(spec)))
        shift = np.abs(knock[wt] - base[wt]).mean()
        assert (shift > 0.1) if moved else (shift < 1e-12)


def test_absolute_balances_receptor_and_ligand():
    """c = 0: R L(t) = s0 wherever the solution lies inside the target."""
    x = _x()
    R = _endogenous(x, steep=1.0)
    s0 = 0.1
    t = _targets(_ctx(R, spec={"receptor": "EphA", "ligand": LIGAND, "axis": 0, "competition": 0.0, "set_point": s0}))
    L = np.exp(2.0 * (t - 1.0))
    xd = _grid()[:, 0]
    inside = (t > xd.min() + 1e-6) & (t < xd.max() - 1e-6)    # inside the target cells' span: not clipped
    assert inside.sum() > 0.5 * len(t)
    assert np.allclose(R[inside] * L[inside], s0, rtol=1e-6)


def test_ligand_read_from_target_expression_matches_the_profile():
    xy = _grid()
    pos_dst = np.c_[xy, np.full(len(xy), 0.5)]
    expr_dst = np.zeros((len(xy), 3))
    expr_dst[:, 2] = np.exp(2.0 * (xy[:, 0] - 1.0))
    x = _x()
    analytic = _targets(_ctx(_endogenous(x)))
    measured = _targets(_ctx(_endogenous(x), pos_dst=pos_dst, expr_dst=expr_dst,
                             spec={"receptor": "EphA", "ligand": "ephrinA", "axis": 0}))
    assert np.abs(measured - analytic).max() < 0.05
    rev = expr_dst.copy()
    rev[:, 2] = rev[::-1, 2]                          # decreasing along x: the map flips
    flipped = _targets(_ctx(_endogenous(x), pos_dst=pos_dst, expr_dst=rev,
                            spec={"receptor": "EphA", "ligand": "ephrinA", "axis": 0}))
    assert np.corrcoef(x, flipped)[0, 1] > 0.99


def test_chunked_sources_rank_against_the_whole_projection():
    """Streamed growth passes one chunk with expression_src_all: the chunk's targets equal the unchunked ones."""
    x = _x()
    R = _endogenous(x)
    ki = np.where((np.arange(len(x)) % 2) == 0, 0.5, 0.0)
    full = _targets(_ctx(R, ki=ki))
    whole = _ctx(R, ki=ki).expression_src
    for lo, hi in ((0, 37), (37, 300), (300, len(x))):
        ctx = _ctx(R[lo:hi], ki=ki[lo:hi], n=hi - lo)
        ctx.pos_src = np.c_[_grid(), np.zeros(len(x))][lo:hi]
        ctx.expression_src_all = whole
        assert np.array_equal(_targets(ctx), full[lo:hi])


def test_other_axes_untouched_and_no_gene_no_change():
    x = _x()
    ctx = _ctx(_endogenous(x))
    RULE(ctx)
    assert np.all(ctx.target[:, 1:] == 0.5)
    ctx = _ctx(_endogenous(x))
    ctx.gd = {}
    before = ctx.target.copy()
    RULE(ctx)
    assert np.array_equal(ctx.target, before)


def test_errors():
    x = _x()
    with pytest.raises(ValueError, match="Robo"):
        RULE(_ctx(_endogenous(x), spec={"receptor": "Robo", "ligand": LIGAND, "axis": 0}))
    with pytest.raises(ValueError, match="set_point"):
        RULE(_ctx(_endogenous(x), spec={"receptor": "EphA", "ligand": LIGAND, "axis": 0, "competition": 0.5}))
    with pytest.raises(ValueError, match="constant"):
        RULE(_ctx(_endogenous(x), expr_dst=np.ones((N_SIDE ** 2, 3)),
                  spec={"receptor": "EphA", "ligand": "ephrinA", "axis": 0}))
    with pytest.raises(ValueError, match="target expression"):
        RULE(_ctx(_endogenous(x), spec={"receptor": "EphA", "ligand": "ephrinA", "axis": 0}))
    with pytest.raises(ValueError, match="profile"):
        RULE(_ctx(_endogenous(x), spec={"receptor": "EphA", "ligand": {"profile": "step"}, "axis": 0}))
    ctx = _ctx(_endogenous(x))
    ctx.expression_src = np.zeros((len(x), 0))
    with pytest.raises(ValueError, match="express"):
        RULE(ctx)


# --- through the grow_axons stage -------------------------------------------------------------------------------------

def _tissue(ki_amount=0.0):
    xy = _grid()
    n = len(xy)
    pos = np.concatenate([np.c_[xy, np.zeros(n)], np.c_[xy, np.full(n, 10.0)]])
    t = Tissue.empty()
    t.add_cells(2 * n, positions=pos, K=3, region=np.repeat([0, 1], n))
    t.expression[:n, 0] = _endogenous(xy[:, 0])
    t.expression[:n, 1] = np.where(np.arange(n) % 2 == 0, ki_amount, 0.0)
    t.expression_names = list(NAMES)
    return t


def _grow(t, gd, seed=0, rules=("ligand_matching",)):
    params = dict(projections=["0->1"], exact=True, rules_target=list(rules),
                  bounds_min={"0": [0, 0, 0], "1": [0, 0, 9.5]}, bounds_size={"0": [1, 1, 1], "1": [1, 1, 1]},
                  guidance={"0->1": dict(dict(B=np.diag([0.0, 1.0, 0.0]).tolist(), sigma=0.06, p0=0.9), **gd)})
    return Stage(name="g", operator="grow_axons", params={k: Const(v) for k, v in params.items()}).run(
        t, {}, {}, np.random.default_rng(seed))


def _centroid_x(t):
    c = t.connectivity
    n = N_SIDE * N_SIDE
    cnt = np.bincount(c.pre, minlength=n).astype(float)
    return np.bincount(c.pre, t.positions[c.post, 0], n) / np.maximum(cnt, 1), cnt > 0


GD = {"ligand_matching": {"receptor": ["EphA", "EphA3"], "ligand": LIGAND, "axis": 0}}


def test_grow_axons_builds_the_map_and_the_duplication():
    x = _grid()[:, 0]
    cen, has = _centroid_x(_grow(_tissue(), GD))
    assert has.mean() > 0.95 and np.corrcoef(x[has], cen[has])[0, 1] < -0.95
    cen, has = _centroid_x(_grow(_tissue(ki_amount=3.0), GD))
    ki = np.arange(len(x)) % 2 == 0
    assert cen[has & ki].mean() < 0.3 and cen[has & ~ki].mean() > 0.7


def test_grow_axons_neutral_and_deterministic():
    a = _grow(_tissue(), GD, seed=3)
    b = _grow(_tissue(), GD, seed=3)
    assert np.array_equal(a.connectivity.pre, b.connectivity.pre)
    assert np.array_equal(a.connectivity.weight, b.connectivity.weight)
    listed = _grow(_tissue(), {}, seed=1)                  # rule listed, gene absent: same as no rule
    unlisted = _grow(_tissue(), {}, seed=1, rules=())
    assert np.array_equal(listed.connectivity.pre, unlisted.connectivity.pre)
    assert np.array_equal(listed.connectivity.post, unlisted.connectivity.post)


# --- reverse signalling -----------------------------------------------------------------------------------------------

def _ctx_rev(R, A, ki=None, weight=1.0, competition=1.0):
    ctx = _ctx(R, ki=ki, spec={"receptor": ["EphA", "EphA3"], "ligand": LIGAND, "axis": 0, "competition": competition,
                               "set_point": 0.1, "reverse": {"ligand": "ephrinA", "weight": weight}})
    ctx.expression_src[:, 2] = A
    return ctx


def test_reverse_keeps_a_monotone_order_and_narrows_a_knock_in_gap():
    """With a countergradient (A falls where R rises) the wild-type order, hence the map, is unchanged; a fixed knock-in
    is smaller relative to the stretched score range, so knock-in and wild-type axons of one position come closer."""
    x = _x()
    R, A = _endogenous(x), 2.0 * np.exp(-3.0 * x)
    base = _targets(_ctx(R))
    assert np.array_equal(_targets(_ctx_rev(R, A, weight=0.0)), base)
    assert np.array_equal(_targets(_ctx_rev(R, A, weight=1.0)), base)
    ki_mask = (np.arange(len(x)) % 2) == 0
    ki = np.where(ki_mask, 0.3 * np.ptp(R), 0.0)
    nasal = x < 0.3
    def gap(t):
        return t[nasal & ~ki_mask].mean() - t[nasal & ki_mask].mean()
    g0 = gap(_targets(_ctx(R, ki=ki)))
    g1 = gap(_targets(_ctx_rev(R, A, ki=ki, weight=1.0)))
    assert g0 > 0.25 and 0 <= g1 < 0.5 * g0


def test_reverse_errors():
    x = _x()
    with pytest.raises(ValueError, match="relative"):
        RULE(_ctx_rev(_endogenous(x), np.ones(len(x)), competition=0.5))
    with pytest.raises(ValueError, match=">= 0"):
        RULE(_ctx_rev(_endogenous(x), np.ones(len(x)), weight=-1.0))
    with pytest.raises(ValueError, match="Robo"):
        ctx = _ctx_rev(_endogenous(x), np.ones(len(x)))
        ctx.gd["ligand_matching"]["reverse"]["ligand"] = "Robo"
        RULE(ctx)
