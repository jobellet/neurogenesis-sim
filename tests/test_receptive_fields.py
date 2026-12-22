"""E2: receptive-field measures with known answers, from wiring and from simulated spots."""
import numpy as np
import pytest

from neurogenesis.analysis import receptive_fields as rf
from neurogenesis.fitting import METRICS
from neurogenesis.tissue import SparseConnectivity, Tissue


def _gaussian(x, centre, sd, angle=0.0):
    u = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    d = (x - np.asarray(centre)) @ u.T / np.asarray(sd)
    return np.exp(-0.5 * np.sum(d ** 2, axis=1))


def test_moments_of_gaussian_fields():
    g = np.linspace(-10, 10, 81)
    x = np.stack([a.ravel() for a in np.meshgrid(g, g, indexing="ij")], 1)
    r = np.stack([_gaussian(x, (1, -2), (1.5, 1.5)), 7 * _gaussian(x, (0, 0), (2, 1), np.pi / 6), -np.ones(len(x))], 1)
    m = rf.field_moments(x, r)
    assert np.allclose(m["centre"][:2], [[1, -2], [0, 0]], atol=1e-3)
    assert np.allclose(m["size"][:2], [1.5, np.sqrt(2.5)], atol=1e-3)
    assert np.allclose(m["elongation"][:2], [1, 2], atol=1e-3) and m["orientation"][1] == pytest.approx(np.pi / 6, abs=1e-3)
    assert np.isnan(m["size"][2]) and m["stimuli"][2] == 0                    # only negative responses: no field
    one = rf.field_moments([0.0, 1.0, 2.0], np.array([[1.0], [2.0], [1.0]]))
    assert one["centre"][0, 0] == 1 and one["size"][0] == pytest.approx(np.sqrt(0.5)) and np.isnan(one["elongation"][0])
    with pytest.raises(ValueError, match="responses must have shape"):
        rf.field_moments(x, r[:5])


def test_topography_of_a_map_and_of_its_shuffle():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, (200, 2))
    a = np.array([[0.0, 2.0], [-1.5, 0.3]])                                   # rotated and stretched
    c = x @ a + [3, 4]
    assert rf.topography(x, c)["r2"] == pytest.approx(1)
    noisy = rf.topography(x, c + rng.normal(0, 0.5, c.shape))
    assert noisy["scatter"] == pytest.approx(0.5 * np.sqrt(2), rel=0.1)
    assert rf.topography(x, rng.permutation(c))["r2"] < 0.1
    assert np.isnan(rf.topography(x[:3], c[:3])["r2"]) and np.isnan(rf.topography(x, np.ones((200, 2)))["r2"])


def _two_sheets(sd=1.5, seed=0, weight=700):
    """A 12 x 12 input sheet and 60 cells above it, each wired to the inputs around its own place."""
    rng = np.random.default_rng(seed)
    g = np.stack([a.ravel() for a in np.meshgrid(np.arange(12.0), np.arange(12.0), indexing="ij")], 1)
    p = rng.uniform(3, 8, (60, 2))
    t = Tissue.empty()
    t.add_cells(3, positions=np.full((3, 3), 50.0), region=np.full(3, 9))     # cells apart, and a dead one, shift the rows
    t.add_cells(144, positions=np.column_stack([g, np.zeros(144)]), region=np.zeros(144, int), threshold=np.full(144, 512))
    t.add_cells(60, positions=np.column_stack([p, np.full(60, 5.0)]), region=np.ones(60, int), threshold=np.full(60, 512))
    prob = np.exp(-0.5 * np.sum((g[:, None] - p[None]) ** 2, axis=2) / sd ** 2)
    pre, post = np.nonzero(rng.random(prob.shape) < prob)
    t.connectivity = SparseConnectivity(pre + 3, post + 147, np.full(len(pre), weight), np.ones(len(pre), int))
    t.kill(t.cell_id == 1)
    return t


def _m(t, **o):
    return METRICS["receptive_field"](t, dict(pre_region=0, post_region=1, **o))


def test_metric_recovers_the_wiring_width_and_the_map():
    t = _two_sheets(1.5)
    assert _m(t) == pytest.approx(1.5, rel=0.12) and _m(_two_sheets(0.8)) == pytest.approx(0.8, rel=0.15)
    assert _m(t, measure="map_r2") > 0.8 and _m(t, measure="driven") == 1 and 1 < _m(t, measure="elongation") < 2
    shuffled = _two_sheets(1.5)
    shuffled.positions[shuffled.region == 1] = np.random.default_rng(1).permutation(shuffled.positions[shuffled.region == 1])
    assert _m(shuffled, measure="map_r2") < 0.2 and _m(shuffled) == _m(t)
    empty = Tissue.empty()
    empty.add_cells(4)
    assert _m(empty) == 0
    with pytest.raises(ValueError, match="unknown measure"):
        _m(t, measure="area")
    with pytest.raises(ValueError, match="unknown source"):
        _m(t, source="light")


def test_fields_measured_with_spots_agree_with_the_wiring():
    t = _two_sheets(1.0)
    size, order = _m(t, source="spikes", spots=12), _m(t, source="spikes", spots=12, measure="map_r2")
    assert _m(t, source="spikes", spots=12, measure="driven") > 0.9
    assert order > 0.8 and 0.7 < size / _m(t) < 2.0
    wide = _m(_two_sheets(2.0), source="spikes", spots=12)
    assert wide > 1.2 * size
