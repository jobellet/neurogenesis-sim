# Running grown networks in other simulators

The toolbox's own kernels are deliberately simple and fast (integer LIF with bit-identical spikes across
implementations). For detailed or large-scale simulation, grown networks are handed to established simulators through
interchange formats (roadmap phase J).

## What can be exported: simple spiking networks
An export is possible only when the network is **point LIF neurons, Poisson or burster drivers, and synapses with one signed
weight and one delay**. Anything else is a function of this toolbox that the other simulators do not have in the same form.
A file without it would be another model under the same name, so the export stops with `NotSimpleError`, names the features, and
writes nothing.

| Feature | Exported? | How the network knows it |
|---|---|---|
| integer LIF neurons, drivers, signed weights, delays | yes | |
| axons that were grown in 3D | yes | their effect is in the delays |
| spike-only gap junctions (`gap_junction_couple`) | yes | they are synapses with a delay of 1 tick |
| 3D dendrites (`dendrite` or `neurite` nodes), synapse positions on them | no | set by `tissue.to_network()` |
| conductance synapses, own decay times, several synapse channels | no | the arrays `e_rev`, `tau_decay`, `channel` |
| neuron models other than `lif_int` (`two_compartment`, `active_dendrite`, `hh`, ...) | no | set by `develop(project, ...)` from the project's `neuron_model` |
| h-current (HCN), T-current, adaptation (`neurogenesis.spiking.currents`) | no | you mark it (below) |
| plasticity rules | no | an argument of the simulation, not a part of the network: exported weights are constant |

`net.special_features()` lists what a network has beyond a simple one; `{}` means that it can be exported. JSON and NPZ files keep
this list. NGB1 files do not. Extra currents and a neuron model that you choose only in the call of the simulation are not
visible in the network, so name them yourself:
```python
net.special["h-current"] = "recovery_current, kappa 0.3, tau 50 ms"      # now no exporter accepts this network
```

## SONATA (available)
```bash
python -m neurogenesis export network.json --format sonata --out circuit/    # prints an export report
python -m neurogenesis import circuit/ --format sonata --out back.json       # back.json == network.json
```
```python
from neurogenesis.interop import export_network, import_network
report = export_network(net, "sonata", "circuit")    # needs: pip install "neurogenesis-sim[sonata]" (h5py)
print(report)                                         # exact / approximated / dropped, as JSON
net2 = import_network("sonata", "circuit")
```
The directory holds `circuit_config.json`, `network/nodes.h5`, `network/edges.h5`, the node and edge type tables and
NEST `iaf_psc_exp` parameter files: the layout of the SONATA format (Dai et al. 2020), read by BMTK (which runs NEST and
NEURON), libsonata and Connectome-Manipulator. PyNN (`pyNN.serialization.import_from_sonata`) reads it when
`static_synapse` in `network/edge_types.csv` is written `nest:static_synapse`, a prefix the other readers do not accept. Every toolbox field is
also stored raw, so reading the circuit back gives the same network bit for bit (tested), and the edge indices are
checked with libsonata.

## How the integer neuron is translated
All exporters share one translation (`neurogenesis.interop.dynamics`), into a current-based exponential LIF
(NEST `iaf_psc_exp`, PyNN `IF_curr_exp`):

| Toolbox | Exported | Exact? |
|---|---|---|
| `shift_v`, `shift_s` | `tau_m`, `tau_syn = −1 / ln(1 − 2^−shift)` ms | per-tick decay exact; rounding not |
| voltage units, `threshold`, reset −256 | `V = E_L + s·v`: `V_th`, `V_reset` (default `E_L` −65 mV, `s` 15/1024 mV) | exact (a free scale) |
| weight `w` | `W = C_m·s·w·(1 − a)/(4a·τ_syn)` pA, `a = 2^−shift_s` | total charge matched; PSP shape approximate |
| delay `d` ticks | `d + 1` ms | the kernel's extra tick of latency included |
| `refractory` ticks | `t_ref` ms | close |
| Poisson and burster drivers | SONATA, NIR: nodes with their rates as attributes; PyNN, NeuroML: spike sources (below) | SONATA, NIR: their spontaneous spikes are not generated elsewhere (reported) |
| integer rounding, minimum decrement, ±2048 clamp | — | not represented |

So spike times in another simulator are close to the toolbox's, not identical. The export report says this every
time.

## PyNN: NEST, NEURON, Brian 2, SpiNNaker (available)
```bash
python -m neurogenesis export network.json --format pynn --out out/    # run_pynn.py and network.npz; needs no PyNN
pip install "neurogenesis-sim[pynn]"                                   # PyNN and Brian 2
python out/run_pynn.py brian2 --ms 1000                                # or nest, neuron
```
The script does not need this toolbox. It builds `IF_curr_exp` cells, spike sources and `FromListConnector` projections,
runs, and writes `spikes_<simulator>.npz` (index in the network and time in ms of every spike). PyNN: Davison et al. 2009.
Run with Brian 2, NEST and NEURON; the SpiNNaker interface is the same but was not run. For NEURON, run `nrnivmodl` once in
the folder `pyNN/neuron/nmodl` of the installation.

## NeuroML 2: jNeuroML, NEURON, NetPyNE, Open Source Brain (available)
```bash
pip install "neurogenesis-sim[neuroml]" pyneuroml                      # libNeuroML; pyNeuroML brings jNeuroML (needs Java)
python -m neurogenesis export network.json --format neuroml --out out/
pynml out/LEMS_network.xml -nogui                                      # writes network.spikes: time (s), unit
```
`network.net.nml` is checked with libNeuroML's validator when it is written. Cells are the `IF_curr_exp` type of the
NeuroML core with `expCurrSynapse` synapses. Run with jNeuroML; its translations to other simulators were not run. XML
takes about 150 bytes per synapse: for large networks use SONATA.

**Drivers in both formats.** A Poisson driver becomes a Poisson source with the same mean rate, a burster the list of its
spikes (`ticks` long). A driver that also receives synapses becomes a cell and a source with the same targets.
`export_network(net, "pynn", "out", replay=raster)` replaces all drivers by their spikes in a raster (ticks, neurons) of the
toolbox, so that both simulators get the same input.

## NIR — Neuromorphic Intermediate Representation (available)
```bash
python -m neurogenesis export network.json --format nir --out circuit.nir
python -m neurogenesis import circuit.nir --format nir --out back.json
```
```python
from neurogenesis.interop import export_network, import_network
report = export_network(net, "nir", "circuit.nir", drivers="keep")   # needs: pip install "neurogenesis-sim[nir]"
print(report)
net2 = import_network("nir", "circuit.nir")
```
`neurogenesis.interop.nir` maps integer LIF networks ($N \le 2{,}048$) into NIR `CubaLIF` nodes with dense `Linear`
recurrent weights (Pedersen et al. 2024). Driver neurons (`mode != 0`) can be kept (`drivers="keep"`), dropped
(`"drop"`), or converted into external input channels (`"input"`). Toolbox neuron and synapse fields are stored in
node metadata so `import_network("nir", ...)` reconstructs the `SNNNetwork` with identical neuron and synapse counts.

## Other targets
| Simulator / toolchain | Route | Status |
|---|---|---|
| NEST (Gewaltig & Diesmann 2007) | PyNN; SONATA through PyNN or BMTK PointNet | available (J2, J4); BMTK not run |
| NEURON (Hines & Carnevale 1997) | PyNN; NeuroML 2; SONATA through BMTK | available (J4, J5) |
| Brian 2 (Stimberg et al. 2019) | PyNN | available (J4) |
| Arbor (Abi Akar et al. 2019) | NeuroML 2 / morphologies (phase N) | planned |
| SpiNNaker (sPyNNaker, Rhodes et al. 2018) | PyNN | same script, not run |
| snnTorch, Norse, Lava-DL, SpiNNaker2 | NIR (Pedersen et al. 2024): `CubaLIF` + dense `Linear` ($N \le 2048$, no per-synapse delays) | available (J3) |

## Comparison across simulators (J6)
`scripts/compare_simulators.py` exports three networks, runs them in every simulator that is installed and compares their
spikes with `lif_int` over 1 s. In `column` (95 cells of the preset column) and `balanced` (200 cells, delays up to 20
ticks) the drivers' spikes are the same in all simulators; in `free` (the network `balanced`) each simulator draws its own
Poisson input. One network of each kind and one run each (December 2026; NEST 3.11, NEURON 9.0.2, Brian 2 2.11, jNeuroML
0.14); `lif_int` in brackets:

| Network | Route | Rate (Hz) | CV of intervals | Pair correlation (20 ms) | Agreement of rates |
|---|---|---|---|---|---|
| `column` | PyNN / Brian 2 | 50.2 (46.1) | 0.369 (0.358) | 0.231 (0.211) | 0.999 |
| `column` | PyNN / NEST | 49.4 (46.1) | 0.375 (0.358) | 0.223 (0.211) | 0.999 |
| `column` | PyNN / NEURON | 49 (46.1) | 0.374 (0.358) | 0.226 (0.211) | 0.999 |
| `column` | NeuroML / jNeuroML | 48.6 (46.1) | 0.376 (0.358) | 0.223 (0.211) | 0.999 |
| `column` | SONATA / NEST | 50.2 (46.1) | 0.387 (0.358) | 0.208 (0.211) | 0.999 |
| `balanced` | PyNN / Brian 2 | 27 (27.2) | 0.531 (0.51) | 0.0719 (0.0658) | 0.999 |
| `balanced` | PyNN / NEST | 26.9 (27.2) | 0.525 (0.51) | 0.0679 (0.0658) | 0.998 |
| `balanced` | PyNN / NEURON | 27.1 (27.2) | 0.522 (0.51) | 0.0738 (0.0658) | 0.999 |
| `balanced` | NeuroML / jNeuroML | 26.8 (27.2) | 0.525 (0.51) | 0.0694 (0.0658) | 0.999 |
| `balanced` | SONATA / NEST | 27.2 (27.2) | 0.526 (0.51) | 0.0725 (0.0658) | 0.997 |
| `free` | PyNN / Brian 2 | 28.4 (27.2) | 0.547 (0.51) | 0.0763 (0.0658) | 0.966 |
| `free` | PyNN / NEST | 26.1 (27.2) | 0.571 (0.51) | 0.0716 (0.0658) | 0.969 |
| `free` | PyNN / NEURON | 27.8 (27.2) | 0.589 (0.51) | 0.0866 (0.0658) | 0.964 |
| `free` | NeuroML / jNeuroML | 28.4 (27.2) | 0.544 (0.51) | 0.079 (0.0658) | 0.974 |

"Agreement of rates" is the Pearson correlation, over cells, of the rates in the two simulators. All values are inside the
tolerances of `neurogenesis.interop.compare`: 15 % for the mean rate, 0.15 for the CV, 0.05 for the pair correlation, at
least 0.95 for the agreement. The exported cells fire 5 to 9 % more in `column`; a likely cause, not tested, is the integer
kernel, whose rounding and minimum decrement add a small leak. This is a report, not a proof of equivalence: check a new network the same way.

## Continuous-ODE comparison
Every exporter reports exact, approximated, and dropped attributes in an `ExportReport`. For the 200-neuron column
(`1,149` synapses), `export_network(..., "nir", ...)` marks `neurons` and `synapses` as **exact**, `neuron dynamics`,
`delays`, and `refractory` as **approximated**, and `integer arithmetic` / `drivers` as **dropped**.

Using `neurogenesis.interop.dynamics.lif_params`, default integer parameters (`shift_v=5`, `shift_s=4`,
`threshold=1024`, `refractory=3`) translate to continuous-time exponential LIF parameters
`tau_m = 31.50 ms`, `tau_syn = 15.49 ms`, `C_m = 250 pF`, `E_L = -65.0 mV`, `V_reset = -68.75 mV`, `V_th = -50.0 mV`,
and `t_ref = 3.0 ms`. Driving a target neuron with an identical 80 Hz Poisson spike train (`delay = 1` tick $\to 2$ ms
latency, 5,000 ticks) gives close firing rates between the 1-ms integer kernel and a continuous Euler ODE integration
(`dt = 0.05 ms`), with the small offset coming from integer bit-shift rounding:

| Synaptic weight $w$ | Translated PSC jump $W$ (pA) | `lif_int` rate (Hz) | Continuous exp-LIF ODE rate (Hz) |
|---|---|---|---|
| 80 | 70.9 | 3.80 | 3.00 |
| 120 | 106.4 | 12.40 | 10.60 |
| 200 | 177.3 | 27.00 | 25.60 |
