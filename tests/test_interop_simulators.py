"""PyNN (J4) and NeuroML 2 (J5) export, and the statistics of the cross-simulator comparison (J6)."""
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from neurogenesis.interop import export_network, formats
from neurogenesis.interop.compare import compare, raster, spike_statistics
from neurogenesis.interop.dynamics import lif_params
from neurogenesis.interop.flat import burst_times, flatten
from neurogenesis.spiking.network import NeuronData, SNNNetwork, SynapseData
from neurogenesis.spiking.reference import IntegerSNNSimulator


def _neuron(i, **kw):
    return NeuronData(id=i, x=float(i), y=2.0, z=0.5, dir_x=1.0, dir_y=0.0, dir_z=0.0, **{"mode": 0, **kw})


def _network(seed=0, n=30, drivers=8):
    """`drivers` Poisson neurons and two bursters drive a random network; one of the bursters also has an input."""
    rng = np.random.default_rng(seed)
    neurons = [_neuron(i, mode=1 if i < drivers else 2 if i < drivers + 2 else 0, poisson_hz=60.0, refractory=2 + i % 2,
                       shift_v=4 + i % 2, shift_s=3, burst_period=100, burst_duty=20) for i in range(n)]
    synapses = [SynapseData(pre=int(p), post=post, weight=int(rng.integers(150, 350)), delay=int(rng.integers(0, 40)))
                for post in range(drivers + 2, n) for p in rng.choice(drivers + 2, 5, replace=False)]
    synapses += [SynapseData(pre=n - 1, post=n - 2, weight=-120, delay=3), SynapseData(pre=n - 2, post=drivers, weight=90, delay=7)]
    return SNNNetwork(neurons=neurons, synapses=synapses)


def _spikes(net, ticks, seed=5):
    sim = IntegerSNNSimulator(net, seed=seed)
    for _ in range(ticks):
        sim.step()
    out = np.zeros((ticks, net.num_neurons), np.int32)
    for t, i in sim.spike_history:
        out[t, i] = 1
    return out


def test_formats_are_registered():
    assert {"pynn", "neuroml"} <= set(formats())


def test_burst_times_equal_the_kernel():
    for period, duty, refractory in ((200, 24, 0), (100, 20, 3), (50, 30, 6), (0, 0, 2)):
        net = SNNNetwork(neurons=[_neuron(0, mode=2, burst_period=period, burst_duty=duty, refractory=refractory)])
        ticks = np.flatnonzero(_spikes(net, 500)[:, 0])
        assert len(ticks) and np.array_equal(burst_times(period, duty, refractory, 500), ticks + 1.0)


def test_flat_network_units_and_split_drivers():
    net = _network()
    f = flatten(net)
    burster = 8
    assert f.split == 1 and f.silent == 0 and f.neuron.tolist() == list(range(30)) + [burster]
    assert burster in f.cells and 30 in f.trains and 9 in f.trains and burster not in f.trains
    assert np.array_equal(f.poisson, np.arange(8))
    assert np.allclose(f.rate_hz, 1000 * 0.06 / (1 + 0.06 * np.array([2, 3] * 4)))
    own = np.sum(f.pre == burster), np.sum(f.pre == 30)              # both parts have the outgoing synapses
    assert own[0] == own[1] == sum(s.pre == burster for s in net.synapses)
    s = net.synapses[0]
    p = lif_params(net.neurons[s.post])
    assert f.weight[0] == pytest.approx(p.psc_amplitude(s.weight) / 1000) and f.delay[0] == s.delay + 1
    assert f.params["cm"][0] == pytest.approx(0.25)

    replay = _spikes(net, 200)
    g = flatten(net, replay=replay)
    assert g.split == 0 and g.silent == 1 and len(g.poisson) == 0 and set(g.trains) == set(range(10))
    assert all(np.array_equal(g.trains[i], np.flatnonzero(replay[:, i]) + 1.0) for i in g.trains)
    with pytest.raises(ValueError, match="raster"):
        flatten(net, replay=replay[:, :5])


def test_poisson_rate_of_the_kernel():
    """The refractory period of a Poisson driver lowers its rate as the export assumes."""
    net = SNNNetwork(neurons=[_neuron(i, mode=1, poisson_hz=150.0, refractory=5) for i in range(20)])
    rate = _spikes(net, 4000).mean() * 1000
    assert rate == pytest.approx(flatten(net).rate_hz[0], rel=0.05)


def test_empty_networks_export(tmp_path):
    for k, net in enumerate((SNNNetwork(), SNNNetwork(neurons=[_neuron(0)]), SNNNetwork(neurons=[_neuron(0, mode=1, poisson_hz=0.0)]))):
        assert export_network(net, "pynn", tmp_path / f"p{k}").counts["synapses"] == 0
        if k == 1:
            assert export_network(net, "neuroml", tmp_path / f"n{k}").counts["synapses"] == 0
        else:                                                   # NeuroML has no network without a population
            with pytest.raises(ValueError, match="at least one cell"):
                export_network(net, "neuroml", tmp_path / f"n{k}")


def test_pynn_script_reproduces_the_kernel_in_brian2(tmp_path):
    net = _network()
    ms = 300
    spikes = _spikes(net, ms)
    r = export_network(net, "pynn", tmp_path / "out", replay=spikes)
    assert r.counts == dict(cells=20, poisson_sources=0, spike_trains=10, synapses=101)
    assert "synapses onto drivers" in r.dropped and not r.lossless
    run = subprocess.run([sys.executable, "run_pynn.py", "brian2", "--ms", str(ms), "--out", "s.npz"], cwd=tmp_path / "out",
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    with np.load(tmp_path / "out" / "s.npz") as f:
        other = raster(f["neuron"], f["time_ms"], net.num_neurons, ms)
    assert np.array_equal(other[:-1, :10], spikes[:-1, :10])                           # the drivers are replayed exactly
    c = compare(spikes, other, np.arange(10, 30))
    assert spikes[:, 10:].sum() > 100
    assert c["rate"]["within"] and c["rate_agreement"]["other"] > 0.9


def test_neuroml_is_valid_and_complete(tmp_path):
    net = _network()
    r = export_network(net, "neuroml", tmp_path, ticks=250)                              # validated against the schema
    assert r.counts["synapses"] == 102 + sum(s.pre == 8 for s in net.synapses)
    root = ET.parse(tmp_path / "network.net.nml").getroot()
    ns = {"n": "http://www.neuroml.org/schema/neuroml2"}
    connections = root.findall(".//n:connectionWD", ns)
    assert len(connections) == r.counts["synapses"]
    f = flatten(net, ticks=250)
    assert sorted(round(float(c.get("weight")), 9) for c in connections) == sorted(np.round(f.weight, 9).tolist())
    cells = root.findall(".//n:IF_curr_exp", ns)
    assert len(cells) == len({(x.shift_v, x.refractory) for x in net.neurons[10:]} | {(net.neurons[8].shift_v, net.neurons[8].refractory)})
    sizes = {p.get("id"): int(p.get("size")) for p in root.findall(".//n:population", ns)}
    assert sum(sizes.values()) == len(f.neuron)
    lems = ET.parse(tmp_path / "LEMS_network.xml").getroot()
    selected = lems.findall(".//EventSelection")
    assert sorted(int(e.get("id")) for e in selected) == list(range(len(f.neuron)))
    assert all(int(e.get("select").split("/")[1]) < sizes[e.get("select").split("/")[0]] for e in selected)


def test_spike_statistics():
    regular = np.zeros((1000, 2), int)
    regular[::20, 0] = 1
    s = spike_statistics(regular)
    assert s["rates"].tolist() == [50.0, 0.0] and s["cv"] == 0.0 and np.isnan(s["pair_correlation"])
    rng = np.random.default_rng(0)
    shared = rng.random((20000, 1)) < 0.02
    noise = (rng.random((20000, 6)) < 0.02).astype(int)
    assert spike_statistics(noise)["cv"] == pytest.approx(1.0, abs=0.08)
    assert abs(spike_statistics(noise)["pair_correlation"]) < 0.03
    assert spike_statistics(np.maximum(noise, shared))["pair_correlation"] == pytest.approx(0.5, abs=0.08)


def test_compare_flags_what_is_outside():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.06, 40)
    a, b = (rng.random((5000, 40)) < p).astype(int), (rng.random((5000, 40)) < p).astype(int)
    assert all(v["within"] for v in compare(a, b).values())
    c = compare(a, (rng.random((5000, 40)) < 1.4 * p).astype(int))
    assert not c["rate"]["within"] and c["rate"]["difference"] == pytest.approx(0.4, abs=0.08) and c["rate_agreement"]["within"]
    assert not compare(a, b[:, ::-1])["rate_agreement"]["within"]


def test_raster_bins_exported_times():
    spikes = _spikes(_network(), 100)
    t, i = np.nonzero(spikes)
    assert np.array_equal(raster(i, t + 1.0, 30, 100), spikes)
    assert raster([0, 0], [0.0, 99.99], 1, 100)[[0, 99], 0].tolist() == [1, 1]
