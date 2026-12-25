"""C20: `gap_junction_couple`, the spike-only approximation of early gap junctions."""
import tracemalloc

import numpy as np
import pytest

import neurogenesis.stages  # noqa: F401
from neurogenesis.spiking.reference import IntegerSNNSimulator
from neurogenesis.stages.base import STAGE_REGISTRY
from neurogenesis.tissue import Tissue


def _sheet(n=12, spacing=1.0, ages=None):
    t = Tissue.empty()
    g = np.arange(n) * spacing
    pos = np.stack([*(a.ravel() for a in np.meshgrid(g, g)), np.zeros(n * n)], 1)
    t.add_cells(n * n, positions=pos, cell_type=np.zeros(n * n, np.int32))
    if ages is not None:
        t.birth_time[:] = -np.asarray(ages, np.float32)
    return t


def _run(t, seed=0, **params):
    return STAGE_REGISTRY["gap_junction_couple"]().run(t, params, {}, {}, np.random.default_rng(seed))


def test_reciprocal_neighbours_neutral_and_deterministic():
    c = _run(_sheet(), radius=1.1).connectivity
    pairs = set(zip(c.pre.tolist(), c.post.tolist()))
    assert len(pairs) == len(c.pre) == 4 * 12 * 11 and all((b, a) in pairs for a, b in pairs)       # the grid's edges, both ways
    assert np.all(c.weight == 100) and np.all(c.delay == 1) and c.coupling.all() and not c.plastic.any()
    assert len(_run(_sheet()).connectivity.pre) == 0                                               # radius 0 = no-op
    half = [_run(_sheet(), seed=s, radius=1.1, probability=0.5).connectivity for s in (1, 1, 2)]
    np.testing.assert_array_equal(half[0].pre, half[1].pre)
    assert not np.array_equal(half[0].pre, half[2].pre) and 200 < len(half[0].pre) < 330
    with pytest.raises(ValueError, match="weight must be > 0"):
        _run(_sheet(), radius=1.1, weight=-5)


def test_types_partners_and_window():
    t = _sheet()
    t.cell_type[:] = np.arange(144) % 2                                                             # stripes
    c = _run(t, radius=1.1).connectivity
    assert np.all(t.cell_type[c.pre] == t.cell_type[c.post]) and len(c.pre) == 2 * 12 * 11
    c = _run(_sheet(), radius=2.5, max_partners=3).connectivity
    assert np.bincount(c.pre, minlength=144).max() == 3
    ages = np.where(np.arange(144) < 72, 2.0, 9.0)
    ages[0] = 0.0                                                                                   # the youngest cell sets `now`
    c = _run(_sheet(ages=ages), radius=1.1, open=1.0, close=5.0).connectivity
    assert set(np.unique(c.pre)) == set(range(1, 72))


def test_a_later_call_closes_the_window_and_keeps_chemical_synapses():
    t = _sheet()
    t.connectivity = t.connectivity.append([0, 5], [7, 9], [30, -40], [3, 4])
    t = _run(t, radius=1.1, open=0.0, close=5.0, now=1.0)
    n = len(t.connectivity.pre)
    assert n == 2 + 4 * 12 * 11 and t.connectivity.plastic[:2].all()
    assert len(_run(t, radius=1.1, open=0.0, close=5.0, now=1.0).connectivity.pre) == n             # no duplicates
    t = _run(t, radius=1.1, open=0.0, close=5.0, now=10.0)
    assert t.connectivity.weight.tolist() == [30, -40] and not t.connectivity.coupling.any()


def test_a_wave_spreads_through_the_coupled_sheet():
    """One spike in a corner reaches the far corner through the couplings; without them it stays where it is."""
    def cells_reached(t):
        net = t.to_network()
        for k, n in enumerate(net.neurons):
            n.mode, n.refractory = 0, 60
        net.neurons[0].mode, net.neurons[0].burst_period, net.neurons[0].burst_duty = 2, 200, 4
        sim = IntegerSNNSimulator(net, seed=1)
        sim.run(350)
        return {i for _, i in sim.spike_history}
    assert cells_reached(_sheet()) == {0}
    assert len(cells_reached(_run(_sheet(), radius=1.1, weight=1500))) == 144


def test_declared_memory_within_factor_three():
    t, p = _sheet(60), dict(radius=2.1)
    tracemalloc.start()
    _run(t, **p)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    declared = STAGE_REGISTRY["gap_junction_couple"].cost(3600, 0, p)[0]
    assert declared / 3 <= peak <= declared * 3, (declared, peak)
