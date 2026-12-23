"""The `stochastic_wiring` stage: a Markov chain over synapse units (chemistry, competition, correlated activity)."""
import tracemalloc

import numpy as np
import pytest

import neurogenesis.stages.stochastic_wiring as SW
from neurogenesis.params import Const
from neurogenesis.stages.base import STAGE_REGISTRY, Stage
from neurogenesis.tissue import SparseConnectivity, Tissue

FRAME = dict(bounds_min={"0": [0, 0, 0], "1": [0, 0, 9.5]}, bounds_size={"0": [1, 1, 1], "1": [1, 1, 1]})


def _tissue(n=10, extra=0):
    """Two n x n sheets (region 0 at z = 0, region 1 at z = 10); sources express R = exp(x), targets L = exp(x - 1),
    and `extra` unrelated cells in region 2."""
    g = (np.arange(n) + 0.5) / n
    xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    N = len(xy)
    t = Tissue.empty()
    pos = np.concatenate([np.c_[xy, np.zeros(N)], np.c_[xy, np.full(N, 10.0)], np.full((extra, 3), 50.0)])
    t.add_cells(2 * N + extra, positions=pos, K=2, region=np.repeat([0, 1, 2], [N, N, extra]))
    t.expression[:N, 0] = np.exp(xy[:, 0])
    t.expression[N:2 * N, 1] = np.exp(xy[:, 0] - 1.0)
    t.expression_names = ["R", "L"]
    return t


def _run(t, seed=0, **kw):
    params = dict(dict(projection="0->1", steps_per_target=200, chemistry=[dict(src="R", dst="L", alpha=30.0)]),
                  **FRAME)
    params.update(kw)
    return Stage(name="w", operator="stochastic_wiring", params={k: Const(v) for k, v in params.items()}).run(
        t, {}, {}, np.random.default_rng(seed))


def _centroids(t, n_src, axis=0):
    c = t.connectivity
    m = (t.region[c.pre] == 0) & (t.region[c.post] == 1)
    w = np.abs(c.weight[m]).astype(float)
    cnt = np.bincount(c.pre[m], w, n_src)
    cen = np.bincount(c.pre[m], w * t.positions[c.post[m], axis], n_src) / np.maximum(cnt, 1e-12)
    return cen, cnt > 0


def test_neutral_default_is_a_no_op():
    t = _tissue()
    t.connectivity = SparseConnectivity(np.array([0], np.int32), np.array([150], np.int32), np.array([7], np.int32),
                                        np.array([2], np.int32))
    out = _run(t, steps_per_target=0)
    assert np.array_equal(out.connectivity.weight, [7]) and np.array_equal(out.connectivity.post, [150])


def test_chemistry_builds_an_ordered_map_repulsion_and_attraction():
    n = 10
    x = _tissue(n).positions[:n * n, 0]
    cen, has = _centroids(_run(_tissue(n)), n * n)
    assert has.mean() > 0.9 and np.corrcoef(x[has], cen[has])[0, 1] < -0.8         # high R -> low L (repulsion)
    cen, has = _centroids(_run(_tissue(n), chemistry=[dict(src="R", dst="L", alpha=-30.0)]), n * n)
    assert np.corrcoef(x[has], cen[has])[0, 1] > 0.8                                 # attraction: high R -> high L


def test_deterministic_and_independent_of_numba():
    a, b = _run(_tissue(), seed=3), _run(_tissue(), seed=3)
    for k in ("pre", "post", "weight", "delay"):
        assert np.array_equal(getattr(a.connectivity, k), getattr(b.connectivity, k))
    c = _run(_tissue(), seed=4)
    assert not (len(c.connectivity.pre) == len(a.connectivity.pre)
                and np.array_equal(c.connectivity.post, a.connectivity.post))
    fast = SW._chain_fast
    try:
        SW._chain_fast = SW._chain                                                   # pure Python kernel
        p = _run(_tissue(6), seed=1, steps_per_target=60, activity=dict(gamma=0.01, b=0.2, a=0.2))
    finally:
        SW._chain_fast = fast
    q = _run(_tissue(6), seed=1, steps_per_target=60, activity=dict(gamma=0.01, b=0.2, a=0.2))
    for k in ("pre", "post", "weight"):
        assert np.array_equal(getattr(p.connectivity, k), getattr(q.connectivity, k))


def test_activity_keeps_neighbours_together_without_a_label():
    """No label on y: chemistry orders x only. Correlated activity of neighbouring sources (C(i, k) = exp(-d / b))
    makes y-neighbours share targets, so the targets' y spread per source shrinks."""
    n = 10
    def y_spread(t):
        c = t.connectivity
        m = (t.region[c.pre] == 0) & (t.region[c.post] == 1)
        pre, yy = c.pre[m], t.positions[c.post[m], 1]
        src_y = t.positions[pre, 1]
        return float(np.abs(yy - src_y).mean())
    without = y_spread(_run(_tissue(n), seed=2, steps_per_target=400))
    with_act = y_spread(_run(_tissue(n), seed=2, steps_per_target=400, activity=dict(gamma=0.05, b=0.1, a=0.1)))
    assert with_act < 0.8 * without


def test_competition_limits_units_per_target():
    few = _run(_tissue(), seed=0, competition=dict(D=5.0))
    many = _run(_tissue(), seed=0, competition=dict(D=0.2))
    assert np.abs(few.connectivity.weight).sum() < 0.7 * np.abs(many.connectivity.weight).sum()


def test_other_synapses_kept_projection_replaced():
    t = _tissue(6, extra=2)
    N = 36
    t.connectivity = SparseConnectivity(np.array([72, 0], np.int32), np.array([73, N], np.int32),
                                        np.array([5, 9], np.int32), np.array([3, 3], np.int32))
    out = _run(t, steps_per_target=100, weight_unit=50)
    c = out.connectivity
    other = (c.pre == 72) & (c.post == 73)
    assert other.sum() == 1 and c.weight[other][0] == 5
    proj = (out.region[c.pre] == 0) & (out.region[c.post] == 1)
    assert proj.sum() > N and np.all(c.weight[proj] % 50 == 0) and np.all(c.delay[proj] >= 1)


def test_errors():
    with pytest.raises(ValueError, match="src->dst"):
        _run(_tissue(), projection="0to1")
    with pytest.raises(ValueError, match="Robo"):
        _run(_tissue(), chemistry=[dict(src="Robo", dst="L", alpha=1.0)])
    old = SW._DENSE_MAX_SRC
    try:
        SW._DENSE_MAX_SRC = 50
        with pytest.raises(ValueError, match="dense"):
            _run(_tissue(), activity=dict(gamma=0.01, b=0.1, a=0.1))
    finally:
        SW._DENSE_MAX_SRC = old


def test_cost_within_factor_three():
    n = 30                                                         # 900 sources, 900 targets
    t = _tissue(n)
    params = dict(steps_per_target=20, activity=dict(gamma=0.01, b=0.1, a=0.05))
    tracemalloc.start()
    _run(t, **params)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    declared, ops = STAGE_REGISTRY["stochastic_wiring"].cost(2 * n * n, 0, params)
    assert declared / 3 <= peak <= declared * 3, (declared, peak)
    assert ops >= 20 * n * n


def _jump_distances(t, radius, n=10):
    """Per source with several targets: the largest gap of its targets when linked at `radius` (1 group = local)."""
    c = t.connectivity
    m = (t.region[c.pre] == 0) & (t.region[c.post] == 1)
    groups = []
    for i in np.unique(c.pre[m]):
        xy = t.positions[c.post[m & (c.pre == i)], :2]
        near = np.linalg.norm(xy[:, None] - xy[None], axis=2) <= radius + 1e-9
        seen, todo = {0}, [0]
        while todo:
            for j in np.flatnonzero(near[todo.pop()]):
                if j not in seen:
                    seen.add(int(j))
                    todo.append(int(j))
        groups.append(len(seen) == len(xy))
    return float(np.mean(groups))


def test_jump_radius_keeps_axons_local():
    kw = dict(chemistry=[], steps_per_target=20, competition=dict(A=-100.0, B=0.5))
    free, local = _run(_tissue(), **kw), _run(_tissue(), jump_radius=0.15, **kw)
    off = _run(_tissue(), jump_radius=0.0, **kw)
    assert np.array_equal(off.connectivity.pre, free.connectivity.pre)                      # 0 is the old model
    assert len(local.connectivity.pre) > 100
    assert _jump_distances(local, 0.3) > 0.8 > 0.3 > _jump_distances(free, 0.3)
    wide = _run(_tissue(), jump_radius=2.0, **kw)                      # everything is within reach: no restriction
    assert np.array_equal(wide.connectivity.pre, free.connectivity.pre)
    assert np.array_equal(wide.connectivity.post, free.connectivity.post)


def test_label_noise_blurs_the_map_and_is_drawn_once_per_label():
    n = 10
    x = _tissue(n).positions[:n * n, 0]

    def order(**kw):
        cen, has = _centroids(_run(_tissue(n), **kw), n * n)
        return abs(np.corrcoef(x[has], cen[has])[0, 1])
    clean = _run(_tissue(n))
    zero = _run(_tissue(n), label_noise=0.0)
    assert np.array_equal(clean.connectivity.pre, zero.connectivity.pre)
    assert order() > order(label_noise=0.3) + 0.05 > order(label_noise=2.0) + 0.1
    # one label used in two pairs of half the strength carries the same error as in one pair
    one = _run(_tissue(n), label_noise=0.3, chemistry=[dict(src="R", dst="L", alpha=32.0)])
    two = _run(_tissue(n), label_noise=0.3, chemistry=[dict(src="R", dst="L", alpha=16.0)] * 2)
    assert np.array_equal(one.connectivity.pre, two.connectivity.pre)
    with pytest.raises(ValueError, match="label_noise"):
        _run(_tissue(n), label_noise=-0.1)
    with pytest.raises(ValueError, match="jump_radius"):
        _run(_tissue(n), jump_radius=-0.1)


def test_new_options_are_independent_of_numba():
    kw = dict(seed=1, steps_per_target=40, jump_radius=0.3, label_noise=0.2, activity=dict(gamma=0.01, b=0.2, a=0.2))
    fast = SW._chain_fast
    try:
        SW._chain_fast = SW._chain
        p = _run(_tissue(6), **kw)
    finally:
        SW._chain_fast = fast
    q = _run(_tissue(6), **kw)
    for k in ("pre", "post", "weight"):
        assert np.array_equal(getattr(p.connectivity, k), getattr(q.connectivity, k))
