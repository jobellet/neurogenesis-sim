"""Interop core (J1): format registry, export reports and the shared dynamics mapping."""
import math

import numpy as np
import pytest

from neurogenesis.arbors import AXON, DENDRITE, SOMA, ArborStore
from neurogenesis.cli import main
from neurogenesis.interop import (ExportReport, NotSimpleError, delay_ms, delay_ticks, export_network, formats, import_network,
                                  lif_params, register_format, shift_from_tau, tau_ms)
from neurogenesis.spiking.network import NeuronData, SNNNetwork, SynapseData
from neurogenesis.spiking.reference import IntegerSNNSimulator
from neurogenesis.stages.freeze import develop
from neurogenesis.tissue import Tissue


def test_tau_matches_the_kernel_decay_factor():
    for s in range(1, 9):
        assert math.isclose(math.exp(-1.0 / tau_ms(s)), 1.0 - 2.0 ** -s, rel_tol=1e-12)
    with pytest.raises(ValueError):
        tau_ms(0)


def test_leak_of_the_integer_kernel_follows_tau_m():
    """A neuron charged once decays with the exported tau_m, up to integer rounding."""
    n = NeuronData(id=0, x=0, y=0, z=0, dir_x=1, dir_y=0, dir_z=0, mode=0, shift_v=4, shift_s=1, threshold=2048)
    sim = IntegerSNNSimulator(SNNNetwork(neurons=[n]), seed=0)
    sim.v_mem[0] = 2000
    trace = []
    for _ in range(30):
        sim.step()
        trace.append(int(sim.v_mem[0]))
    expected = 2000 * np.exp(-np.arange(1, 31) / tau_ms(4))
    assert np.max(np.abs(np.asarray(trace) - expected)) <= 30          # rounding error grows by < 1 unit per tick


def _neuron(i, **kw):
    return NeuronData(id=i, x=0, y=0, z=0, dir_x=1, dir_y=0, dir_z=0, mode=0, **kw)


def test_lif_params_units_and_inverses():
    p = lif_params(_neuron(0, shift_v=5, shift_s=4, threshold=1024, refractory=3))
    assert math.isclose(p.V_th, -50.0) and math.isclose(p.V_reset, -68.75) and p.t_ref == 3.0
    a = 2.0 ** -4
    # total charge: W * tau_syn / C_m (mV ms) equals s * w (1 - a) / (4 a), the sum of the kernel's v increments
    assert math.isclose(p.psc_amplitude(100) * p.tau_syn / p.C_m, p.mV_per_unit * 100 * (1 - a) / (4 * a))
    assert math.isclose(p.weight_units(p.psc_amplitude(-37)), -37)
    assert all(shift_from_tau(tau_ms(k)) == k for k in range(1, 12))
    assert all(delay_ticks(delay_ms(d)) == d for d in range(32))
    assert set(p.nest()) == {"C_m", "tau_m", "tau_syn_ex", "tau_syn_in", "t_ref", "E_L", "V_reset", "V_th", "I_e"}


def test_kernel_latency_is_delay_plus_one_tick():
    """A spike at tick t through a synapse of delay d first moves the target's v at tick t + d + 1."""
    for d in (0, 1, 5):
        net = SNNNetwork(neurons=[_neuron(0), _neuron(1, threshold=2048)],
                         synapses=[SynapseData(pre=0, post=1, weight=400, delay=d)])
        sim = IntegerSNNSimulator(net, seed=0)
        sim.v_mem[0] = 2000                                   # neuron 0 spikes at tick 0
        first = None
        for t in range(12):
            sim.step()
            if first is None and sim.v_mem[1] != 0:
                first = t
        assert first == d + 1 == delay_ms(d)


def test_registry_and_report(tmp_path):
    seen = {}

    def write(net, path, **opts):
        seen["n"] = net.num_neurons
        path.write_text("x")
        return ExportReport("toy", str(path), exact=["neurons"], dropped={"synapses": "toy format"})

    register_format("toy", export=write, description="test format")
    assert "toy" in formats() and "sonata" in formats()
    net = SNNNetwork(neurons=[NeuronData(id=0, x=0, y=0, z=0, dir_x=1, dir_y=0, dir_z=0, mode=0)])
    rep = export_network(net, "toy", tmp_path / "out.txt")
    assert seen["n"] == 1 and not rep.lossless and rep.to_dict()["dropped"] == {"synapses": "toy format"}
    with pytest.raises(ValueError, match="cannot be read"):
        import_network("toy", tmp_path / "out.txt")
    with pytest.raises(ValueError, match="unknown format"):
        export_network(net, "nope", tmp_path / "x")


# ---------------------------------------------------------------------------------------------------------------------
# only simple spiking networks are exported


def _pair(**arrays):
    base = dict(pre=np.array([0], np.uint32), post=np.array([1], np.uint32), weight=np.array([80], np.int16), delay=np.array([1], np.uint8))
    return SNNNetwork.from_arrays("1.0.0", "pair", [_neuron(0), _neuron(1)], {**base, **arrays})


def _tissue(compartment):
    """Two point cells and a synapse, with a small tree on cell 1."""
    t = Tissue.from_network(_pair())
    t.morphology = ArborStore(xyz=[[0, 0, 0], [0, 0, 1]], radius=[1, 1], parent=[-1, 0], compartment=[SOMA, compartment], cell=[1, 1])
    return t


SPECIAL = {
    "conductance synapses": lambda: _pair(e_rev=np.array([-70.0], np.float32)),
    "receptor kinetics": lambda: _pair(tau_decay=np.array([100.0], np.float32)),
    "synapse channels": lambda: _pair(channel=np.array([1], np.int32)),
    "3D dendrites": lambda: _tissue(DENDRITE).to_network(),
    "neuron model": lambda: develop({**PROJECT, "neuron_model": "hh"}, {}, seed=0),
    "h-current": lambda: _marked("h-current"),
}
PROJECT = {"version": "1.2.0", "geometry": {"box": {"type": "Box", "center": [0, 0, 0], "size": [1, 1, 1]}}, "fields": {}, "genome": {},
           "schedule": [{"name": "seed", "operator": "seed_cells", "params": {"N": 2, "geometry": "box"}}]}


def _marked(name):
    net = _pair()
    net.special[name] = "added in the simulation loop (spiking.currents.recovery_current)"
    return net


@pytest.mark.parametrize("name", SPECIAL)
def test_networks_with_special_features_are_not_exported(name, tmp_path, monkeypatch):
    net = SPECIAL[name]()
    assert set(net.special_features()) == {name}
    for fmt in ("pynn", "sonata", "neuroml", "nir"):
        with pytest.raises(NotSimpleError, match=name):
            export_network(net, fmt, tmp_path / fmt)
    # a file of the network still says so, although it does not hold the arbors or conductances
    net.save_json(tmp_path / "net.json")
    net.save_npz(tmp_path / "net.npz")
    for back in (SNNNetwork.load_json(tmp_path / "net.json"), SNNNetwork.load_npz(tmp_path / "net.npz")):
        assert set(back.special_features()) == {name}
    monkeypatch.setattr("sys.argv", ["neurogenesis", "export", str(tmp_path / "net.json"), "--format", "pynn", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match=name):
        main()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["net.json", "net.npz"]             # nothing else was written


def test_direct_exporters_refuse_too(tmp_path):
    from neurogenesis.interop.neuroml import export_neuroml
    from neurogenesis.interop.nir import export_nir
    from neurogenesis.interop.pynn import export_pynn
    from neurogenesis.interop.sonata import export_sonata
    for export in (export_neuroml, export_nir, export_pynn, export_sonata):
        with pytest.raises(NotSimpleError):
            export(_marked("h-current"), tmp_path / "x")
    assert not list(tmp_path.iterdir())


def test_simple_networks_stay_simple():
    """Axons, unset conductances and the usual model do not count as special, and the file of a simple network is unchanged."""
    for net in (_pair(), _pair(e_rev=np.array([np.nan], np.float32)), _tissue(AXON).to_network(), develop(PROJECT, {}, seed=0)):
        assert net.special_features() == {} and "special" not in net.to_dict()


def test_dendrites_of_dead_cells_do_not_count():
    t = _tissue(DENDRITE)
    t.alive[1] = False
    assert t.to_network().special_features() == {}
    t.alive[1] = True
    t.connectivity.dendritic_distance = np.array([3.0], np.float32)
    assert set(t.to_network().special_features()) == {"3D dendrites", "synapse positions on dendrites"}
