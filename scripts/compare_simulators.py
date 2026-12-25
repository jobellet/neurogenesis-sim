"""Runs exported networks in other simulators and compares their spikes with `lif_int` (roadmap task J6; report only).

    pip install pynn brian2 nest-simulator neuron pyneuroml h5py       # what is missing is skipped and named
    python scripts/compare_simulators.py --out example_out/simulators

Three reference networks: `column` (100 cells) and `balanced` (240 cells, delays up to 20 ticks) with the drivers' spikes of
`lif_int` replayed, and `free` (the same network, each simulator with its own Poisson input). Every network goes through
the PyNN export (Brian 2, NEST, NEURON), the NeuroML 2 export (jNeuroML, needs Java) and the SONATA export (read by
PyNN, run in NEST). Writes `report.json` and `report.md`: mean rate, CV of the inter-spike intervals, pairwise correlation and the
agreement of the rates neuron by neuron, with the tolerances of `neurogenesis.interop.compare`. For PyNN with NEURON, run
`nrnivmodl` once in the folder `pyNN/neuron/nmodl` of the installation. `--python` names another interpreter that has the
simulators.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from neurogenesis.interop import export_network  # noqa: E402
from neurogenesis.interop.compare import compare, raster  # noqa: E402
from neurogenesis.spiking import jax_backend  # noqa: E402
from neurogenesis.spiking.morphology import MorphogeneticEngine  # noqa: E402
from neurogenesis.spiking.network import NeuronData, SNNNetwork, SynapseData  # noqa: E402

NEST_SONATA = '''
import sys
from pathlib import Path
import numpy as np
import pyNN.nest as sim
from pyNN.serialization import import_from_sonata
import nest
ms, out = float(sys.argv[1]), sys.argv[2]
types = Path("network/edge_types.csv")            # PyNN wants a prefix that BMTK and NEST's own reader do not have
types.write_text(types.read_text().replace(" static_synapse ", " nest:static_synapse "))
sim.setup(timestep=0.1, min_delay=0.1, max_delay=300.0)
cells = import_from_sonata("circuit_config.json", sim).populations
nodes = nest.NodeCollection(sorted(int(i) for p in cells for i in p.all_cells))
nodes.V_m = nodes.E_L
with np.load("drivers.npz") as f:
    driver, time = f["neuron"], f["time_ms"]
for i in np.unique(driver):                       # drivers are plain cells in SONATA: a sharp pulse makes each spike
    nodes[int(i)].set(tau_syn_ex=0.05, tau_syn_in=0.05, t_ref=0.5)
    source = nest.Create("spike_generator", params={"spike_times": np.round(time[driver == i], 1)})
    nest.Connect(source, nodes[int(i)], syn_spec={"weight": 1e6, "delay": 0.1})
recorder = nest.Create("spike_recorder")
nest.Connect(nodes, recorder)
nest.Simulate(ms)
e = recorder.events
np.savez(out, neuron=np.asarray(e["senders"]) - nodes[0].global_id, time_ms=np.asarray(e["times"]))
'''


def balanced(seed: int = 0) -> SNNNetwork:
    """40 Poisson drivers, 160 excitatory and 40 inhibitory cells, random connections, delays 1 to 20 ticks."""
    rng = np.random.default_rng(seed)
    n, drivers, inhibitory = 240, 40, 40
    kinds = np.repeat([1, 0, 0], [drivers, n - drivers - inhibitory, inhibitory])
    neurons = [NeuronData(id=i, x=float(i), y=0.0, z=0.0, dir_x=1.0, dir_y=0.0, dir_z=0.0, mode=int(kinds[i]), poisson_hz=30.0,
                          refractory=3, shift_v=5, shift_s=2 + i % 2) for i in range(n)]
    synapses = []
    for post in range(drivers, n):
        for lo, hi, k, w in ((0, drivers, 8, 260), (drivers, n - inhibitory, 12, 45), (n - inhibitory, n, 6, -150)):
            for pre in rng.choice(np.arange(lo, hi), k, replace=False):
                synapses.append(SynapseData(pre=int(pre), post=post, weight=int(w * rng.uniform(0.5, 1.5)),
                                            delay=int(rng.integers(1, 21))))
    return SNNNetwork(neurons=neurons, synapses=synapses)


def simulate(net: SNNNetwork, ms: int, seed: int = 3) -> np.ndarray:
    arrays = jax_backend.pack(net)
    return np.asarray(jax_backend.run(arrays, jax_backend.init_state(arrays, seed), ms)[1]).astype(np.int32)


def run(command, folder: Path, log: str):
    """Runs one simulator; returns "" or the reason why it did not run."""
    try:
        r = subprocess.run([str(c) for c in command], cwd=folder, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"{type(e).__name__}: {e}"[:200]
    (folder / log).write_text(r.stdout + r.stderr)
    lines = [x for x in (r.stderr + "\n" + r.stdout).splitlines() if "Error" in x or "Exception" in x]
    return "" if r.returncode == 0 else (lines[-1].strip()[:200] if lines else f"exit code {r.returncode}, see {log}")


def main():
    ap = argparse.ArgumentParser(description="Compare exported networks across simulators (report only).")
    ap.add_argument("--out", default="example_out/simulators")
    ap.add_argument("--ms", type=int, default=1000)
    ap.add_argument("--python", default=sys.executable, help="interpreter with the simulators installed")
    ap.add_argument("--networks", default="column,balanced,free")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    make = dict(column=lambda: MorphogeneticEngine.generate_cortical_column(100, seed=1, weight_scale=1.0, refractory=3),
                balanced=balanced, free=balanced)
    tasks, spikes = [], {}
    for name in a.networks.split(","):
        net = make[name]()
        spikes[name] = simulate(net, a.ms)
        replay = None if name == "free" else spikes[name]
        folder = out / name
        export_network(net, "pynn", folder / "pynn", replay=replay, ticks=a.ms)
        for simulator in ("brian2", "nest", "neuron"):
            tasks.append((name, f"PyNN / {simulator}", [a.python, "run_pynn.py", simulator, "--ms", a.ms], folder / "pynn",
                          f"spikes_{simulator}.npz"))
        try:
            export_network(net, "neuroml", folder / "neuroml", replay=replay, ticks=a.ms)
            tasks.append((name, "NeuroML / jNeuroML", [Path(a.python).parent / "pynml", "LEMS_network.xml", "-nogui"],
                          folder / "neuroml", "network.spikes"))
        except ImportError as e:
            print(f"NeuroML left out: {e}")
        if replay is not None:
            export_network(net, "sonata", folder / "sonata")
            drivers = np.asarray([x.mode != 0 for x in net.neurons])
            t, i = np.nonzero(replay * drivers)
            np.savez(folder / "sonata" / "drivers.npz", neuron=i, time_ms=t + 0.8)      # 0.2 ms for the pulse to act
            (folder / "sonata" / "run_nest.py").write_text(NEST_SONATA)
            tasks.append((name, "SONATA / NEST", [a.python, "run_nest.py", a.ms, "spikes.npz"], folder / "sonata",
                          "spikes.npz"))
    with ThreadPoolExecutor(a.jobs) as pool:
        errors = list(pool.map(lambda t: run(t[2], t[3], t[4] + ".log"), tasks))

    rows = []
    for (name, route, _, folder, file), error in zip(tasks, errors):
        n = spikes[name].shape[1]
        if error or not (folder / file).exists():
            rows.append(dict(network=name, route=route, error=error or "no spikes written"))
            continue
        with np.load(make_npz(folder / file)) as f:
            other = raster(f["neuron"], f["time_ms"], n, a.ms)
        with np.load(out / name / "pynn" / "network.npz") as f:
            cells = np.setdiff1d(np.arange(n), f["neuron"][np.concatenate([f["poisson"], f["trains"]])])
        rows.append(dict(network=name, route=route, statistics=compare(spikes[name], other, cells)))
    (out / "report.json").write_text(json.dumps(rows, indent=1) + "\n")
    names = dict(rate="rate (Hz)", cv="CV of intervals", pair_correlation="pair correlation", rate_agreement="agreement of rates")
    lines = ["| network | route | " + " | ".join(names.values()) + " |", "|---" * 6 + "|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['network']} | {r['route']} | not run: {r['error']} | | | |")
            continue
        cell = [f"{s['other']:.3g} ({s['reference']:.3g})" if k != "rate_agreement" else f"{s['other']:.3f}"
                for k, s in r["statistics"].items()]
        flag = ["" if s["within"] else " outside" for s in r["statistics"].values()]
        lines.append(f"| {r['network']} | {r['route']} | " + " | ".join(c + f for c, f in zip(cell, flag)) + " |")
    text = "\n".join(lines) + "\n\nIn brackets: `lif_int`. \"outside\": beyond the tolerance of `neurogenesis.interop.compare`.\n"
    (out / "report.md").write_text(text)
    print(text)


def make_npz(path: Path) -> Path:
    """The spike file of jNeuroML (time in s, unit) as `.npz`; other files as they are."""
    if path.suffix == ".npz":
        return path
    d = np.loadtxt(path, ndmin=2).reshape(-1, 2)
    with np.load(path.parent.parent / "pynn" / "network.npz") as f:
        neuron = f["neuron"][d[:, 1].astype(int)]
    np.savez(path.with_suffix(".npz"), neuron=neuron, time_ms=d[:, 0] * 1000.0)
    return path.with_suffix(".npz")


if __name__ == "__main__":
    main()
