# Third-party software and prior work

Licences were read from the installed packages. This repository is under the MIT licence (`LICENSE`). Update this file
when a dependency, a copied snippet or a key reference is added.

## Code copied or adapted from elsewhere
None identified. The integer kernel, the viewer and the development engine were written for this project; the browser
sandbox has no attribution or licence header from another project.

## Software used at run time
| Package | Licence | Use |
|---|---|---|
| numpy | BSD-3-Clause | arrays, development |
| jax, jaxlib | Apache-2.0 | kernel on CPU / GPU, batching |
| matplotlib | Matplotlib licence (PSF-based) | rasters in the reference simulator |
| three (viewer) | MIT | 3D rendering (WebGL) |
| vite, typescript, esbuild, rollup and their small dependencies (build only) | MIT / Apache-2.0 / ISC / BSD-3-Clause | building the viewer |
| pytest, jsonschema (tests) | MIT | tests |
| h5py (optional extra `sonata`) | BSD-3-Clause | SONATA export / import (`neurogenesis.interop`) |
| libsonata (tests only) | LGPL-3.0 | reference SONATA reader in the tests; never vendored |
| PyNN, brian2 (optional extra `pynn`; tests) | CeCILL-2.1 | running the script of the PyNN export; never vendored |
| libNeuroML (optional extra `neuroml`; tests) | BSD-2-Clause | NeuroML 2 export and validation |
| NeuroM, MorphIO (optional extra `morphology`; tests) | BSD-3-Clause, Apache-2.0 | reading morphologies |
| pynwb, neo (optional extra `recordings`; tests) | BSD-3-Clause | reading recordings |
| navis (tests; only if installed by the user) | GPL-3.0 | reading and exchanging skeletons (`neurogenesis.data.morphologies`); never vendored, in no extra but `test` |
| NEST, NEURON, pyNeuroML with jNeuroML | GPL-2.0-or-later, BSD-3-Clause, LGPL-3.0 | only if installed: `scripts/compare_simulators.py`; never vendored |
| sphinx, sphinx-rtd-theme, myst-parser, sphinx-copybutton (documentation build only) | BSD-2-Clause / MIT | the documentation site |
| GitHub Actions: actions/* (checkout, setup-python, setup-node, upload/download-artifact, upload-pages-artifact, deploy-pages), dorny/paths-filter, dawidd6/action-download-artifact | MIT | CI only, not distributed |

**Desktop app releases.** The embedded runtime (`desktop/common/runtime`, task H4) bundles a CPython build from
python-build-standalone (CPython: PSF License; its bundled libraries such as OpenSSL, SQLite, libffi and zlib keep
their own licences) and the Python packages above. Release bundles must ship those licence files (checked in H7).
The Windows / Linux app (Avalonia, CommunityToolkit.Mvvm, Silk.NET; MIT) lists its NuGet dependencies in
`desktop/avalonia/`.

The viewer loads the Inter and JetBrains Mono fonts from Google Fonts (SIL Open Font License 1.1); opening it sends a
request to Google's servers.

## Data fetched by examples (never copied into the repository)
| Dataset | Licence | Use |
|---|---|---|
| Allen Developing Mouse Brain Reference Atlas, P4 (`examples/datasets/allen-devmouse-p4.json`) | Allen Institute terms of use | relay shape in `examples/retinothalamic.py` |
| Allen Cell Types Database, human neuron reconstructions (`examples/datasets/allen-human-morphologies.json`) | Allen Institute Terms of Use | dendritic trees of human neurons for `examples/meg_human_neurons.py` |
| fsaverage brain and BEM, through MNE-Python (`mne.datasets.fetch_fsaverage`) | FreeSurfer licence / MNE (BSD-3-Clause) | realistic head model for `examples/meg_human_neurons.py` |

## Methods implemented from the literature
| Mechanism | Source |
|---|---|
| Leaky integrate-and-fire neurons | Lapicque L (1907); Gerstner W, Kistler WM, Naud R, Paninski L (2014). *Neuronal Dynamics* |
| Positional chemoaffinity (axons find targets from graded molecular labels) | Sperry RW (1963). *PNAS*; Eph / ephrin gradients reviewed in McLaughlin T, O'Leary DDM (2005). *Annu Rev Neurosci* |
| Receptor–ligand matching with competition (`ligand_matching` rule) | Gierer A (1983). *Proc R Soc Lond B*; Brown A et al. (2000). *Cell*; Reber M, Burrola P, Lemke G (2004). *Nature* |
| Lateral-inhibition differentiation (Notch–Delta) | Collier JR, Monk NAM, Maini PK, Lewis JH (1996). *J Theor Biol* |
| Laminar targeting of axons | Xiao T, Staub W, Robles E, Gosse NJ, Cole GJ, Baier H (2011). *Cell*; Robles E, Filosa A, Baier H (2013). *J Neurosci* |
| Island-model evolution | Whitley D, Rana S, Heckendorn RB (1999). *J Comput Inf Technol* |
