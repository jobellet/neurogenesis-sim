import numpy as np
import pytest

from neurogenesis.tissue import Tissue, SparseConnectivity
from neurogenesis.stages.base import Stage
from neurogenesis.params import Const

def test_cluster_boutons_stage():
    t = Tissue.empty()
    t.add_cells(4, cell_type=np.array([1, 1, 2, 2]))

    t.connectivity = SparseConnectivity(
        pre=np.array([0, 0, 2, 2]),
        post=np.array([1, 2, 0, 3]),
        weight=np.array([10, 10, 10, 10]),
        delay=np.array([1, 1, 1, 1])
    )

    contacts_param = {
        (1, 1): 5,
        (1, 2): {"type": "truncated_poisson", "mean": 3.0},
        (2, 1): [0.0, 0.0, 0.5, 0.5], # 50% 2 contacts, 50% 3 contacts
    }

    stage = Stage(name="cluster", operator="cluster_boutons", params={"contacts": Const(contacts_param)})

    rng = np.random.default_rng(42)
    t2 = stage.run(t, {}, {}, rng)

    assert t2.connectivity.contacts is not None
    assert t2.connectivity.contacts[0] == 5 # 1->1
    assert t2.connectivity.contacts[1] >= 1 # 1->2 truncated poisson
    assert t2.connectivity.contacts[2] in [2, 3] # 2->1 list
    assert t2.connectivity.contacts[3] == 1 # 2->2 unmapped default

    # Check weights scaled
    assert t2.connectivity.weight[0] == 50
    assert t2.connectivity.weight[1] == 10 * t2.connectivity.contacts[1]
    assert t2.connectivity.weight[2] == 10 * t2.connectivity.contacts[2]
    assert t2.connectivity.weight[3] == 10

def test_cluster_boutons_empty_tissue():
    t = Tissue.empty()
    stage = Stage(name="cluster", operator="cluster_boutons", params={})
    t2 = stage.run(t, {}, {}, np.random.default_rng(0))
    assert len(t2.alive) == 0

def test_cluster_boutons_no_contacts():
    t = Tissue.empty()
    t.add_cells(2, cell_type=np.array([1, 2]))
    t.connectivity = SparseConnectivity(
        pre=np.array([0]), post=np.array([1]), weight=np.array([10]), delay=np.array([1])
    )
    stage = Stage(name="cluster", operator="cluster_boutons", params={})
    t2 = stage.run(t, {}, {}, np.random.default_rng(0))
    assert getattr(t2.connectivity, "contacts", None) is None

def test_cluster_boutons_weight_clipping():
    t = Tissue.empty()
    t.add_cells(2, cell_type=np.array([1, 2]))

    t.connectivity = SparseConnectivity(
        pre=np.array([0]),
        post=np.array([1]),
        weight=np.array([500]),
        delay=np.array([1])
    )

    contacts_param = {
        (1, 2): 10,
    }

    # Normally weights are clipped to bounds like [-wc, wc]
    # cluster_boutons implements linear scaling. This is a linear scaling rule,
    # not a biological placement rule that applies clipping, as requested in docs.
    stage = Stage(name="cluster", operator="cluster_boutons", params={"contacts": Const(contacts_param)})

    rng = np.random.default_rng(42)
    t2 = stage.run(t, {}, {}, rng)

    assert t2.connectivity.weight[0] == 512


# Placement on compartments -------------------------------------------------------------------------------------------
def _with_arbors(n_pre, n_post, ais=True):
    """n_pre point cells (type 0) and n_post cells (type 1): soma, a dendrite of 10 segments of length 10, and a labelled
    initial segment of 4 nodes (compartment 10); every pre cell contacts every post cell."""
    from neurogenesis.arbors import DENDRITE, SOMA, ArborStore
    t = Tissue.empty()
    t.add_cells(n_pre + n_post, cell_type=np.repeat([0, 1], [n_pre, n_post]))
    xyz, parent, comp, cell = [], [], [], []
    for k in range(n_post):
        base = len(xyz)
        xyz += [(0, 0, 0)] + [(10 * i, 0, 0) for i in range(1, 11)] + ([(0, 5 * i, 0) for i in range(1, 5)] if ais else [])
        parent += [-1] + [base + i for i in range(10)] + ([base] + [base + 10 + i for i in range(1, 4)] if ais else [])
        comp += [SOMA] + [DENDRITE] * 10 + ([10] * 4 if ais else [])
        cell += [n_pre + k] * (15 if ais else 11)
    t.morphology = ArborStore(np.array(xyz), np.ones(len(xyz)), np.array(parent), np.array(comp), np.array(cell),
                              {10: "initial_segment"} if ais else {})
    pre, post = np.meshgrid(np.arange(n_pre), n_pre + np.arange(n_post), indexing="ij")
    E = pre.size
    t.connectivity = SparseConnectivity(pre.ravel(), post.ravel(), np.full(E, 10), np.ones(E, int))
    return t


def _cluster(t, seed=0, **params):
    return Stage(name="c", operator="cluster_boutons", params={k: Const(v) for k, v in params.items()}).run(
        t, {}, {}, np.random.default_rng(seed))


def test_split_contacts_follow_the_compartment_fractions():
    t = _with_arbors(20, 50)
    out = _cluster(t, contacts={"0->1": {"type": "truncated_poisson", "mean": 10}}, split=True, placement={
        "0->1": [{"compartment": "soma", "fraction": 0.30}, {"compartment": "dendrite", "fraction": 0.35, "max_distance": 30},
                 {"compartment": "dendrite", "fraction": 0.35, "min_distance": 40}]})
    c, m = out.connectivity, out.morphology
    n = len(c.pre)
    assert abs(n / 1000 - 10) < 0.5 and np.all(c.contacts == 1) and np.all(c.weight == 10)
    assert np.all(m.cell[c.post_node] == c.post)                       # every contact lies on its own postsynaptic cell
    soma = np.mean(m.compartment[c.post_node] == 1)
    proximal = np.mean((m.compartment[c.post_node] == 3) & (c.dendritic_distance <= 30))
    assert abs(soma - 0.30) < 0.02 and abs(proximal - 0.35) < 0.02
    assert not np.any((c.dendritic_distance > 30) & (c.dendritic_distance < 40))


def test_contacts_per_labelled_initial_segment():
    """3-5 converging cells with 8-14 contacts each, all on the initial segment: about 40 contacts per target cell."""
    t = _with_arbors(4, 200)
    out = _cluster(t, contacts={(0, 1): [0] * 8 + [1] * 7}, split=True, placement={(0, 1): {"initial_segment": 1.0}})
    c = out.connectivity
    assert np.all(out.morphology.compartment[c.post_node] == 10)
    per_cell = np.bincount(c.post, minlength=204)[4:]
    assert 38 < per_cell.mean() < 50 and per_cell.min() >= 32 and per_cell.max() <= 56


def test_one_place_per_synapse_missing_compartments_and_no_arbors():
    out = _cluster(_with_arbors(2, 3), contacts={(0, 1): 5}, placement={(0, 1): {"dendrite": 1.0}})
    assert len(out.connectivity.pre) == 6 and np.all(out.connectivity.weight == 50) and np.all(out.connectivity.post_node >= 0)
    # the cell lacks the initial segment: the other listed compartment takes its share
    t = _with_arbors(2, 3, ais=False)
    out = _cluster(t, placement={(0, 1): [{"compartment": 10, "fraction": 0.9}, {"compartment": "soma", "fraction": 0.1}]})
    assert np.all(out.morphology.compartment[out.connectivity.post_node] == 1) and np.all(out.connectivity.weight == 10)
    with pytest.warns(UserWarning, match="6 contacts have no listed compartment"):
        out = _cluster(_with_arbors(2, 3, ais=False), placement={(0, 1): {10: 1.0}})
    assert np.all(out.connectivity.post_node == -1)
    with pytest.raises(ValueError, match="unknown compartment"):
        _cluster(_with_arbors(1, 1), placement={(0, 1): {"spine": 1.0}})
    t = _with_arbors(2, 3)
    t.morphology = None
    assert _cluster(t, placement={(0, 1): {"dendrite": 1.0}}).connectivity.post_node is None
