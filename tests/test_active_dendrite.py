"""C29: NMDA-like synapses and plateau potentials (`active_dendrite`), `CaptureSignal`, and plasticity driven by the cells'
own plateaus (`run_plastic`)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from neurogenesis.analysis.cells import spike_raster, step_convergence
from neurogenesis.spiking.jax_backend import pack
from neurogenesis.spiking.models import ActiveDendrite, MODELS, get_model, register_model
from neurogenesis.spiking.models.active_dendrite import magnesium_block
from neurogenesis.spiking.network import NeuronData, SNNNetwork
from neurogenesis.spiking.plasticity import BTSPRule, CaptureSignal, ConsolidationRule, run_plastic


def _net(n, synapses, threshold=1024):
    neurons = [NeuronData(id=i, x=0.0, y=0.0, z=0.0, dir_x=1.0, dir_y=0.0, dir_z=0.0, mode=0, shift_v=5, shift_s=3, base_weight=1,
                          conn_radius=0.0, conn_prob=0.0, refractory=3, threshold=threshold) for i in range(n)]
    pre, post, w, d = (np.array(v) for v in zip(*synapses))
    return SNNNetwork.from_arrays(version="1.0.0", morphology="Custom", neurons=neurons, synapse_arrays=dict(
        pre=pre.astype(np.uint32), post=post.astype(np.uint32), weight=w.astype(np.int16), delay=d.astype(np.uint8)))


def _pulses(times, n, T, amp=20000):
    """External current that makes cell i fire once at times[i]."""
    ext = np.zeros((T, n), np.int32)
    for i, t in times:
        ext[t, i] = amp
    return ext


def _trace(model, net, ext):
    """Dendritic potential and plateau events, (ticks, N) each."""
    arr = {k: jnp.asarray(v) for k, v in pack(net).items()}

    def step(st, row):
        st, _, _ = model.tick(arr, st, row)
        return st, (st["vd"], st["plateau"])
    v, ev = jax.lax.scan(step, model.init_state(arr), jnp.asarray(ext))[1]
    return np.asarray(v), np.asarray(ev)


def test_without_nmda_and_plateaus_it_is_the_two_compartment_model():
    rng = np.random.default_rng(0)
    syn = [(rng.integers(40), rng.integers(40), int(rng.integers(-300, 600)), int(rng.integers(1, 60))) for _ in range(400)]
    net, ext = _net(40, syn), rng.integers(0, 25, (400, 40)).astype(np.int32)
    register_model(ActiveDendrite(name="test_passive", nmda_ratio=0.0, plateau_threshold=None))
    try:
        a, b = spike_raster(net, "two_compartment", ext), spike_raster(net, "test_passive", ext)
    finally:
        MODELS.pop("test_passive")
    assert a.sum() > 100
    np.testing.assert_array_equal(a, b)


def test_magnesium_block_values():
    """Jahr & Stevens (1990): at 1 mM magnesium, about 6 % open at -65 mV and half open near -20 mV; no block without it."""
    assert 0.05 < float(magnesium_block(-65.0)) < 0.07
    assert abs(float(magnesium_block(-20.5)) - 0.5) < 0.02
    assert float(magnesium_block(-65.0, mg=0.0)) == 1.0


def test_nmda_makes_coincident_inputs_supralinear_and_slow():
    """The response to n coincident inputs is more than n times that to one input, and it lasts longer; without the
    magnesium block's voltage dependence (mg = 0) coincidence gives no such gain."""
    T, n = 260, 12
    net = _net(n + 1, [(i, n, 60, 1) for i in range(n)], threshold=1 << 14)                        # no output spike
    def area(model, k):
        v, _ = _trace(model, net, _pulses([(i, 5) for i in range(k)], n + 1, T))
        return float(np.sum(v[:, n] + 65.0)), float(v[125, n] + 65.0)
    on, mg0 = (ActiveDendrite(nmda_ratio=12.0, mg=m, plateau_threshold=None) for m in (1.0, 0.0))
    passive = ActiveDendrite(nmda_ratio=0.0, plateau_threshold=None)
    gain = lambda m: area(m, n)[0] / (n * area(m, 1)[0])
    assert abs(gain(passive) - 1.0) < 0.02 and gain(on) > 1.25 and gain(mg0) < 0.8
    assert area(on, n)[1] > 5 * max(area(passive, n)[1], 0.1)                                       # 120 ms after the inputs


def test_plateau_needs_coincidence_lasts_and_is_refractory():
    T, n = 700, 10
    net = _net(n + 1, [(i, n, 120, 1) for i in range(n)], threshold=1 << 14)
    m = ActiveDendrite(nmda_ratio=1.0, plateau_ms=50, plateau_refractory=200)
    together, spread = [(i, 20) for i in range(n)], [(i, 20 + 40 * i) for i in range(n)]
    v, ev = _trace(m, net, _pulses(together, n + 1, T))
    assert ev[:, n].sum() == 1 and _trace(m, net, _pulses(spread, n + 1, T))[1][:, n].sum() == 0
    t0 = int(np.argmax(ev[:, n]))
    assert v[t0 + 40, n] > -40 and v[t0 + 200, n] < -55                                             # held, then over
    again = together + [(i, t0 + 150) for i in range(n)] + [(i, t0 + 300) for i in range(n)]
    _, ev = _trace(m, net, _pulses(again, n + 1, T))
    assert np.flatnonzero(ev[:, n]).tolist() == [t0, t0 + 300 + (t0 - 20)]                         # none within 250 ticks


def test_step_size_is_small_enough():
    rng = np.random.default_rng(1)
    syn = [(rng.integers(30), rng.integers(30), int(rng.integers(-200, 300)), int(rng.integers(1, 30))) for _ in range(300)]
    r = step_convergence(_net(30, syn), "active_dendrite", rng.integers(0, 25, (400, 30)).astype(np.int32))
    assert r["spikes"] > 100 and r["rate_change"] < 0.05


def test_plateaus_of_the_cell_drive_btsp():
    """Inputs 0-9 fire together and start a plateau. Input 10, active 600 ms earlier, grows; input 11, silent, does not."""
    n = 12
    net = _net(n + 1, [(i, n, 120, 1) for i in range(10)] + [(10, n, 50, 1), (11, n, 50, 1)], threshold=1 << 14)
    ext = _pulses([(i, 700) for i in range(10)] + [(10, 100)], n + 1, 2500)
    r = run_plastic(net, ext, BTSPRule(eta=1e-3, w_max=600.0))
    assert r["plateaus"][:, n].sum() == 1 and r["weights"][10] > 100 and r["weights"][11] == 50
    none = run_plastic(net, _pulses([(i, 700 + 40 * i) for i in range(10)] + [(10, 100)], n + 1, 2500), BTSPRule(eta=1e-3, w_max=600.0))
    assert none["plateaus"].sum() == 0 and np.all(none["weights"] == [120] * 10 + [50] * 2)         # no plateau: no change
    fixed = run_plastic(net, ext, BTSPRule(eta=1e-3, w_max=600.0), plastic=np.zeros(12, bool))
    assert np.all(fixed["weights"] == [120] * 10 + [50] * 2)
    with pytest.raises(ValueError, match="no plateau"):
        run_plastic(net, ext, BTSPRule(eta=1e-3), model="two_compartment")


def test_capture_signal_gates_consolidation():
    """A labile change fades alone; it lasts when the cell makes the capture signal, which needs the modulator."""
    n = 11
    net = _net(n + 1, [(i, n, 120, 1) for i in range(10)] + [(10, n, 50, 1)], threshold=1 << 14)
    ext = _pulses([(i, 700) for i in range(10)] + [(10, 400)], n + 1, 6000)
    btsp = BTSPRule(eta=1e-3, tau_et=500.0, tau_is=300.0, w_max=600.0)
    kw = dict(consolidation=ConsolidationRule(tau_fast=700.0, rate=0.01))
    lost = run_plastic(net, ext, btsp, capture=CaptureSignal(rate=0.0), **kw)["weights"][10]
    kept = run_plastic(net, ext, btsp, capture=CaptureSignal(rate=0.8), **kw)["weights"][10]
    no_mod = run_plastic(net, ext, btsp, capture=CaptureSignal(rate=0.8), modulator=0.0, **kw)["weights"][10]
    assert abs(lost - 50) < 2 and kept > 90 and no_mod == lost
    c = CaptureSignal(rate=0.5, tau=60_000.0)
    p = c.step(c.init_state(2), jnp.asarray([1.0, 0.0]))
    assert p.tolist() == [0.5, 0.0]
    for _ in range(1000):
        p = c.step(p, jnp.zeros(2))
    assert abs(float(p[0]) - 0.5 * np.exp(-1000 / 60_000)) < 1e-3                                   # slow
