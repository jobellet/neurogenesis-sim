"""C26: development and simulation in turns. Old cells must not notice what they are not connected to."""
import copy

import numpy as np
import pytest

from neurogenesis.lifelong import LivingNetwork, live
from neurogenesis.spiking import jax_backend
from neurogenesis.spiking.morphology import MorphogeneticEngine
from neurogenesis.tissue import SparseConnectivity, Tissue


def _tissue(n=60, seed=1):
    return Tissue.from_network(MorphogeneticEngine.generate_cortical_column(n, seed=seed, weight_scale=0.25, refractory=3))


def _reference(tissue, ticks, seed=12345):
    arr = jax_backend.pack(tissue.to_network())
    return np.asarray(jax_backend.run(arr, jax_backend.init_state(arr, seed), ticks)[1]).astype(np.uint8)


def _chain(n, weight=4000, delay=2):
    """Cells 0 -> 1 -> 2 ..., each spike passes on."""
    t = Tissue.empty()
    t.add_cells(n, positions=np.stack([np.arange(n), np.zeros(n), np.zeros(n)], 1), threshold=np.full(n, 512))
    t.connectivity = SparseConnectivity(np.arange(n - 1), np.arange(1, n), np.full(n - 1, weight), np.full(n - 1, delay))
    return t


@pytest.mark.parametrize("max_delay", [None, 100])
def test_blocks_without_development_equal_one_run(max_delay):
    want = _reference(_tissue(), 300)
    living, spikes = live(_tissue(), [], blocks=3, ticks=100, max_delay=max_delay)
    assert want.sum() > 0 and np.array_equal(np.concatenate(spikes), want)
    assert living.compilations == 1 and living.block == 2 and np.array_equal(living.slots, np.arange(60))


def test_new_cells_take_new_slots_and_leave_the_others_alone():
    want = _reference(_tissue(), 200)
    living = LivingNetwork(_tissue())
    a = living.run(100)
    living.develop([{"operator": "seed_cells", "params": {"N": 7, "position": [500.0, 0, 0]}}], seed=3)
    b = living.run(100)
    assert b.shape == (100, 67) and np.array_equal(np.concatenate([a, b[:, :60]]), want) and b[:, 60:].sum() == 0
    assert living.compilations == 1 and living.born.tolist() == [0] * 60 + [1] * 7


def test_cells_that_die_keep_a_silent_slot():
    """Slots stay although the stage renumbers the tissue; the rest runs as if the synapses of the dead had weight 0."""
    living = LivingNetwork(_chain(6))
    pulse = np.zeros((40, 6), np.int32)
    pulse[0, 0] = 1 << 14
    assert (living.run(40, pulse).sum(0) >= 1).all()
    living.develop([{"operator": "apoptosis", "params": {"min_outputs": 1}}])          # cell 5 projects to nobody
    assert len(living.tissue.alive) == 5 and living.died.tolist() == [-1] * 5 + [1]
    living.tissue.kill(living.tissue.cell_id == 2)
    living.refresh()
    assert living.slots.tolist() == [0, 1, 3, 4] and living.tissue.alive.tolist() == [True, True, False, True, True]
    pulse = np.zeros((40, 4), np.int32)
    pulse[0, [0, 2]] = 1 << 14                                                          # cells 0 and 3
    s = living.run(40, pulse).sum(0)
    assert s[0] >= 1 and s[1] >= 1 and s[2] == 0 and s[3] >= 1 and s[4] >= 1 and s[5] == 0
    assert living.network.num_synapses == 5 and (living.network.synapse_arrays["weight"] != 0).tolist() == \
        [True, False, False, True, False]
    # a cell that is added now gets a slot of its own, not that of a dead one
    living.develop([{"operator": "seed_cells", "params": {"N": 1, "position": [0, 0, 0]}}])
    assert living.slots.tolist() == [0, 1, 3, 4, 6]


def test_spikes_on_the_way_survive_a_block_boundary_and_longer_delays():
    """A spike travels for 20 ticks across the boundary, where a synapse of 90 ticks (more history words) is added."""
    t = _chain(3, delay=20)
    pulse = np.zeros((10, 3), np.int32)
    pulse[0, 0] = 1 << 14
    living = LivingNetwork(t)
    first = int(np.flatnonzero(living.run(10, pulse)[:, 0])[0])
    living.tissue.connectivity = living.tissue.connectivity.concat(
        [living.tissue.connectivity, SparseConnectivity([0], [2], [4000], [90])])
    living.develop([])
    s = living.run(200)
    assert living.capacity["words"] == 3 and living.compilations == 2
    second = int(np.flatnonzero(s[:, 1])[0]) + 10
    assert 20 <= second - first <= 24 and s[:, 2].sum() >= 1
    # the reserve made in advance: the same spikes, compiled once
    t = _chain(3, delay=20)
    again = LivingNetwork(t, max_delay=100)
    again.run(10, pulse)
    again.tissue.connectivity = again.tissue.connectivity.concat(
        [again.tissue.connectivity, SparseConnectivity([0], [2], [4000], [90])])
    again.develop([])
    assert np.array_equal(again.run(200), s)


def test_learned_weights_parallel_synapses_and_freeze():
    t = _chain(5)
    t.connectivity = t.connectivity.concat([t.connectivity, SparseConnectivity([0, 0], [1, 1], [7, 8], [2, 2])])
    living = LivingNetwork(t)
    assert living.network.num_synapses == 6
    living.tissue.connectivity.weight[4] = 70                                           # the second of three parallel ones
    living.refresh()
    assert living.network.synapse_arrays["weight"].tolist() == [4000] * 4 + [70, 8]
    living.run(5)
    living.tissue.kill(living.tissue.cell_id == 1)
    living.develop([])
    v = np.asarray(living.state["v"])[:5].copy()
    new = living.freeze()
    assert new.tolist() == [0, -1, 1, 2, 3] and living.network.num_neurons == 4 and living.network.num_synapses == 2
    assert np.array_equal(np.asarray(living.state["v"])[:4], v[[0, 2, 3, 4]]) and (living.died == -1).all()


@pytest.mark.parametrize("model", ["two_compartment", "hh"])
def test_other_neuron_models_continue_exactly(model):
    t = _chain(4)
    ext = np.zeros((60, 4), np.float32)
    ext[5:, 0] = 20.0
    whole = LivingNetwork(copy.deepcopy(t), model=model).run(60, ext)
    living = LivingNetwork(copy.deepcopy(t), model=model)
    a = living.run(30, ext[:30])
    living.develop([{"operator": "seed_cells", "params": {"N": 2, "position": [0, 0, 0]}}])
    b = living.run(30, np.pad(ext[30:], ((0, 0), (0, 2))))
    assert whole.sum() > 0 and np.array_equal(np.concatenate([a, b[:, :4]]), whole) and b[:, 4:].sum() == 0


def test_a_niche_adds_cells_that_connect_and_survive_by_activity():
    """Stem cells divide between blocks; daughters receive synapses from the old cells, and those that stay silent die."""
    t = Tissue.empty()
    rng = np.random.default_rng(0)
    t.add_cells(20, positions=rng.uniform(0, 1, (20, 3)), cell_type=np.ones(20, int), mode=np.ones(20, int),
                poisson_hz=np.full(20, 80.0), cycling=np.zeros(20, bool), threshold=np.full(20, 512))
    t.add_cells(4, positions=rng.uniform(0, 1, (4, 3)), cell_type=np.zeros(4, int), threshold=np.full(4, 512))
    stages = [
        {"name": "divide", "operator": "proliferate", "params": {"prob": {"type": "Expr", "formula": "1.0*(cell_type==0)"},
                                                                "asymmetric_prob": 1.0, "daughter_type": 2, "jitter": 0.1}},
        {"name": "wire", "operator": "connect_by_hand", "params": {"rules": [
            {"pre": {"cell_type": 1}, "post": {"cell_type": 2}, "prob": 0.15, "weight": 900, "delay": 1}]},
         "when": "rep == 0"},
    ]
    runs = [live(copy.deepcopy(t), stages, blocks=4, ticks=200, seed=5, rate_channel="rate", cells=64) for _ in range(2)]
    living, spikes = runs[0]
    assert living.compilations <= 2 and len(living.cell_id) > 24 and living.born.max() == 3
    young = living.born > 0
    assert spikes[-1][:, young].sum() > 0
    assert living.tissue.expression_names[-1] == "rate"
    assert np.allclose(living.tissue.expression[:, -1], spikes[-1][:, living.slots].mean(0) * 1000)
    assert all(np.array_equal(a, b) for a, b in zip(spikes, runs[1][1]))                # reproducible


def test_wrong_inputs_are_refused():
    living = LivingNetwork(_chain(3))
    with pytest.raises(ValueError, match="shape"):
        living.run(10, np.zeros(4))
    living.tissue.cell_id[:] = 1
    with pytest.raises(ValueError, match="unique"):
        living.develop([])
