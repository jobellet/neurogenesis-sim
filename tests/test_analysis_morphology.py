"""N6 morphometry: known answers on hand-made trees, grown arbors, degenerate inputs."""
import numpy as np
import pytest

from neurogenesis.analysis import morphology as mo
from neurogenesis.arbors import ArborStore


def _y_tree(cell=0, offset=(0.0, 0.0, 0.0)):
    xyz = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 4], [1, 0, 2]], float) + np.asarray(offset)
    return ArborStore(xyz, np.ones(5), [-1, 0, 1, 2, 2], [1, 3, 3, 3, 3], [cell] * 5)


def test_node_kinds_and_branch_order():
    s = _y_tree()
    k = mo.node_kinds(s)
    assert np.flatnonzero(k["branch_point"]).tolist() == [2]
    assert np.flatnonzero(k["tip"]).tolist() == [3, 4]
    assert np.flatnonzero(k["stem"]).tolist() == [1]
    assert mo.branch_order(s).tolist() == [0, 0, 0, 1, 1]


def test_morphometrics_known_answers():
    m = mo.morphometrics(_y_tree())
    assert m["n_nodes"][0] == 5 and m["n_tips"][0] == 2 and m["n_branch_points"][0] == 1 and m["n_stems"][0] == 1
    assert m["total_length"][0] == pytest.approx(5.0)
    assert m["max_path_length"][0] == pytest.approx(4.0)
    assert m["max_radial_distance"][0] == pytest.approx(4.0)
    assert m["mean_radial_distance"][0] == pytest.approx((4 + np.sqrt(5)) / 2)
    assert (m["width"][0], m["depth"][0], m["height"][0]) == pytest.approx((1.0, 0.0, 4.0))
    assert m["max_branch_order"][0] == 1
    assert m["n_branches"][0] == 3
    assert m["mean_branch_length"][0] == pytest.approx(5 / 3)
    assert m["median_tortuosity"][0] == pytest.approx(1.0) and m["max_tortuosity"][0] == pytest.approx(1.0)
    assert m["mean_branch_angle"][0] == pytest.approx(np.pi / 2)


def test_tortuosity_of_a_bent_branch():
    s = ArborStore([[0, 0, 0], [1, 1, 0], [2, 0, 0]], np.ones(3), [-1, 0, 1], [1, 3, 3], [0, 0, 0])
    m = mo.morphometrics(s)
    assert m["n_branches"][0] == 1
    assert m["max_tortuosity"][0] == pytest.approx(2 * np.sqrt(2) / 2)


def test_morphometrics_several_cells_and_missing_cell():
    s = ArborStore.concatenate([_y_tree(0), _y_tree(3, (5, 5, 5))])
    m = mo.morphometrics(s, cells=[0, 1, 3])
    assert m["n_nodes"].tolist() == [5, 0, 5]
    assert m["total_length"][0] == pytest.approx(m["total_length"][2])
    assert np.isnan(m["mean_branch_length"][1])


def test_sholl_profile():
    assert mo.sholl(_y_tree(), 0, [0.5, 1.5, 2.1, 3.0, 5.0]).tolist() == [1, 1, 2, 1, 0]
    assert mo.sholl(_y_tree(), 9, [1.0]).tolist() == [0]


def test_tmd_barcode_known_answer_and_one_bar_per_tip():
    bars = mo.tmd_barcodes(_y_tree())[0]
    assert np.allclose(bars, [[4.0, 0.0], [np.sqrt(5), 2.0]])
    path_bars = mo.tmd_barcodes(_y_tree(), "path")[0]
    assert np.allclose(path_bars, [[4.0, 0.0], [3.0, 2.0]])
    with pytest.raises(ValueError):
        mo.tmd_barcodes(_y_tree(), "volume")


def test_tmd_is_translation_invariant_and_lone_soma_has_no_bar():
    a = mo.tmd_barcodes(_y_tree())[0]
    b = mo.tmd_barcodes(_y_tree(offset=(3, -2, 7)))[0]
    assert np.allclose(a, b)
    lone = ArborStore([[0, 0, 0]], [1.0], [-1], [1], [0])
    assert mo.tmd_barcodes(lone)[0].shape == (0, 2)
    assert mo.tmd_barcodes(ArborStore(), cells=[0])[0].shape == (0, 2)


def test_tmd_on_grown_arbors_has_one_bar_per_tip():
    from neurogenesis.stages.base import STAGE_REGISTRY
    from neurogenesis.tissue import Tissue
    t = Tissue.empty()
    t.add_cells(4, positions=np.random.default_rng(0).random((4, 3)) * 10)
    t = STAGE_REGISTRY["grow_arbors"]().run(t, dict(steps=12, n_neurites=2, branch_prob=0.3, step_length=0.5), {}, {},
                                            np.random.default_rng(1))
    m = mo.morphometrics(t.morphology)
    bars = mo.tmd_barcodes(t.morphology)
    for k, c in enumerate(m["cell"]):
        assert len(bars[int(c)]) == m["n_tips"][k]
        assert np.all(bars[int(c)][:, 0] >= bars[int(c)][:, 1])


def test_barcode_distance():
    a = mo.tmd_barcodes(_y_tree())[0]
    assert mo.barcode_distance(a, a) == 0.0
    b = np.array([[4.0, 0.0], [3.9, 3.5], [3.8, 3.0]])
    d = mo.barcode_distance(a, b)
    assert 0 < d <= 2
    assert mo.barcode_distance(a, b) == mo.barcode_distance(b, a)
    assert mo.persistence_image(np.zeros((0, 2))).sum() == 0


def test_fit_metrics_on_a_tissue():
    from neurogenesis.fitting import METRICS
    from neurogenesis.tissue import Tissue
    t = Tissue.empty()
    t.add_cells(2, positions=np.zeros((2, 3)))
    assert METRICS["arbor"](t, {}) == 0.0
    t.morphology = ArborStore.concatenate([_y_tree(0), _y_tree(1)])
    assert METRICS["arbor"](t, {}) == pytest.approx(5.0)
    assert METRICS["arbor"](t, {"measure": "n_tips"}) == pytest.approx(2.0)
    ref = np.concatenate([mo.tmd_barcodes(_y_tree())[0]] * 2)
    assert METRICS["barcode_distance"](t, {"bars": ref.tolist()}) == pytest.approx(0.0)


# Temporal barcodes ----------------------------------------------------------------------------------------------------
def _grown(steps=12, seed=3, tissue=None, n=6, **params):
    from neurogenesis.stages.base import STAGE_REGISTRY
    from neurogenesis.tissue import Tissue
    t = tissue
    if t is None:
        t = Tissue.empty()
        t.add_cells(n, positions=np.random.default_rng(0).uniform(0, 20, (n, 3)))
    p = dict(steps=steps, n_neurites=2, step_length=1.0, angle_noise=0.3, branch_prob=0.12, stop_prob=0.02, **params)
    return STAGE_REGISTRY["grow_arbors"]().run(t, p, {}, {}, np.random.default_rng(seed))


def test_recorded_growth_gives_the_arbor_after_every_step():
    whole = _grown(record_growth=True).morphology
    plain = _grown().morphology
    assert plain.step is None and np.array_equal(whole.xyz, plain.xyz)          # recording changes nothing
    for k in (1, 5, 11):                                                        # as if growth had stopped there
        part, short = whole.at_step(k), _grown(steps=k).morphology
        assert np.array_equal(part.xyz, short.xyz) and np.array_equal(part.parent, short.parent)
    assert whole.at_step(0).n_nodes == 6 and whole.at_step(99).n_nodes == whole.n_nodes
    with pytest.raises(ValueError, match="not recorded"):
        mo.temporal_barcodes(plain)


def test_the_record_follows_the_nodes():
    t = _grown(record_growth=True)
    last = int(t.morphology.step.max())
    t = _grown(steps=4, tissue=t, compartment="axon")                           # a second growth counts on
    m = t.morphology
    assert m.step.max() == last + 4 and (m.step[m.compartment == 2] > last).all()
    t.kill(t.cell_id == 0)
    t.compact()
    assert len(t.morphology.step) == t.morphology.n_nodes == int(np.sum(m.cell != 0))
    two = ArborStore.concatenate([t.morphology, _grown().morphology])           # not recorded: present from the start
    assert two.at_step(0).n_nodes == t.morphology.at_step(0).n_nodes + _grown().morphology.n_nodes
    with pytest.raises(ValueError, match="one entry per node"):
        ArborStore(np.zeros((2, 3)), np.ones(2), [-1, 0], [1, 3], [0, 0], step=[0])


def test_temporal_barcodes_tell_growth_orders_apart():
    """A stem that branches early or late into the same final tree: equal last barcodes, different histories."""
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [1, 1, 0], [1, 2, 0]], float)
    parent = [-1, 0, 1, 2, 1, 4]
    tree = lambda step: ArborStore(xyz, np.ones(6), parent, [1, 3, 3, 3, 3, 3], np.zeros(6), step=step)
    early, late = tree([0, 1, 2, 3, 2, 3]), tree([0, 1, 2, 3, 4, 5])
    a = {k: mo.pooled_bars(b) for k, b in mo.temporal_barcodes(early).items()}
    b = {k: mo.pooled_bars(b) for k, b in mo.temporal_barcodes(late).items()}
    assert sorted(a) == [1, 2, 3] and [len(b[k]) for k in sorted(b)] == [1, 1, 1, 2, 2]
    assert np.array_equal(a[3], b[5]) and mo.barcode_distance(a[3], b[5]) == 0
    assert mo.temporal_barcode_distance(a, a) == 0 and mo.temporal_barcode_distance(a, b) > 0.1
    assert mo.temporal_barcode_distance({}, b) == 1                             # an empty image against a full one


def test_temporal_barcode_metric():
    from neurogenesis.fitting import METRICS
    t = _grown(record_growth=True)
    ref = {k: mo.pooled_bars(b).tolist() for k, b in mo.temporal_barcodes(t.morphology, [4, 8, 12]).items()}
    f = METRICS["temporal_barcode_distance"]
    assert f(t, {"bars": ref}) == 0
    assert f(_grown(record_growth=True, seed=4), {"bars": ref}) > 0
