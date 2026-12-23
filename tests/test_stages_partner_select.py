import copy

import numpy as np
import pytest

from neurogenesis.stages.partner import PartnerSelectStage
from neurogenesis.tissue import Tissue, SparseConnectivity


def _tissue(n=60, seed=0):
    t = Tissue.empty()
    t.add_cells(n, positions=np.zeros((n, 3)), cell_type=(np.arange(n) % 2).astype(np.int32))
    pre, post = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = pre != post
    pre, post = pre[keep].astype(np.int32), post[keep].astype(np.int32)
    t.connectivity = SparseConnectivity(pre, post, np.full(len(pre), 5, np.int32), np.ones(len(pre), np.int32))
    return t


def _run(t, params, seed=0):
    return PartnerSelectStage().run(t, params, {}, {}, np.random.default_rng(seed))


def test_neutral_is_noop():
    t = _tissue(10)
    out = _run(copy.deepcopy(t), {})
    assert np.array_equal(out.connectivity.pre, t.connectivity.pre)
    assert PartnerSelectStage.cost(0, 0, {}) == (0, 0)


def test_identity_matrix_keeps_only_same_channel_pairs():
    t = _tissue()
    out = _run(t, {"compat": [[1, 0], [0, 1]]})
    ct = t.cell_type
    assert len(out.connectivity.pre) > 0
    assert np.all(ct[out.connectivity.pre] == ct[out.connectivity.post])


def test_probabilities_are_respected():
    t = _tissue(80)
    n0 = len(t.connectivity.pre)
    out = _run(t, {"compat": [[0.5, 0.1], [0.9, 0.0]]})
    c = out.connectivity
    ct = t.cell_type
    frac = {(i, j): np.mean((ct[c.pre] == i) & (ct[c.post] == j)) * len(c.pre) / (n0 / 4) for i in (0, 1) for j in (0, 1)}
    assert abs(frac[(0, 0)] - 0.5) < 0.05 and abs(frac[(0, 1)] - 0.1) < 0.05
    assert abs(frac[(1, 0)] - 0.9) < 0.05 and frac[(1, 1)] == 0.0


def test_explicit_channels_expression_and_determinism():
    t = _tissue(20)
    a = _run(copy.deepcopy(t), {"compat": [[1, 0], [0, 1]], "channels": [0] * 10 + [1] * 10}, seed=3)
    b = _run(copy.deepcopy(t), {"compat": [[1, 0], [0, 1]], "channels": [0] * 10 + [1] * 10}, seed=3)
    assert np.array_equal(a.connectivity.pre, b.connectivity.pre)
    assert np.all((a.connectivity.pre < 10) == (a.connectivity.post < 10))
    out = _run(copy.deepcopy(t), {"compat": [[1, 0], [0, 1]], "channels": [5] * 20})   # outside the matrix: kept
    assert len(out.connectivity.pre) == len(t.connectivity.pre)


def test_cost_linear():
    b1, o1 = PartnerSelectStage.cost(100, 1000, {})
    b2, o2 = PartnerSelectStage.cost(200, 2000, {})
    assert b2 == 2 * b1 and o2 == 2 * o1


PROFILE = {"id": "two", "transmitters": ["glutamate", "gaba"],
           "receptors": [{"name": "classic"}, {"name": "ampa", "transmitter": "glutamate"},
                         {"name": "gaba_a", "transmitter": "gaba", "sign": -1}]}


def _with_receptors(n=60):
    """Even cells release glutamate, odd cells GABA; the first half expresses AMPA, the second half GABA-A receptors."""
    t = _tissue(n)
    t.transmitter = np.where(np.arange(n) % 2 == 0, 1, 2).astype(np.int8)
    rex = np.zeros((n, 3), np.float32)
    rex[:, 0] = 1.0                                          # the classic receptor binds no transmitter: no match
    rex[: n // 2, 1], rex[n // 2:, 2] = 0.5, 2.0
    t.receptor_expression = rex
    return t


def test_transmitter_receptor_match():
    n = 60
    c = _run(_with_receptors(n), {"profile": PROFILE}).connectivity
    all_pairs = _with_receptors(n).connectivity
    match = lambda c: (c.pre % 2 == 0) == (c.post < n // 2)
    assert np.all(match(c)) and len(c.pre) == match(all_pairs).sum()
    leaky = _run(_with_receptors(n), {"profile": PROFILE, "unmatched": 0.25}).connectivity
    assert match(leaky).sum() == match(all_pairs).sum()
    assert abs((~match(leaky)).sum() / (~match(all_pairs)).sum() - 0.25) < 0.05
    high = _run(_with_receptors(n), {"profile": PROFILE, "min_level": 1.0}).connectivity
    assert np.all((high.pre % 2 == 1) & (high.post >= n // 2))          # AMPA level 0.5 is below the minimum


def test_transmitter_receptor_match_combines_with_channels_and_checks_its_input():
    t = _with_receptors()
    c = _run(t, {"profile": PROFILE, "compat": [[1, 0], [0, 0]]}).connectivity
    assert len(c.pre) and np.all((c.pre % 2 == 0) & (c.post % 2 == 0) & (c.post < 30))
    with pytest.raises(ValueError, match="express_receptors"):
        _run(_tissue(6), {"profile": PROFILE})
    assert PartnerSelectStage.cost(10, 100, {"profile": PROFILE})[0] > PartnerSelectStage.cost(10, 100, {})[0]
