# Related work and literature

neurogenesis-sim sits between four lines of work: models of neural development, developmental (indirect) encodings
in neuroevolution, spiking network simulators, and connectome-constrained modelling. This page lists the work the
toolbox builds on or should be compared with.

```{admonition} Note on references
:class: note
This list was compiled with the help of an AI assistant. References with a DOI were checked against Crossref,
DataCite or Europe PMC on 2026-11-02; the others come from well-known publications. Check each reference against the
publisher's record before citing it.
```

## How the toolbox relates to existing tools

| Tool | Focus | Difference from neurogenesis-sim |
|---|---|---|
| Cx3D / BioDynaMo | physics of growing cells and neurites, agent-based | detailed mechanics; no evolution of genomes for function, no spiking kernel tied to development |
| NETMORPH, TREES toolbox | statistical or optimal-wiring growth of neuronal morphologies | morphology-centred; networks are not grown from evolvable genomes for a task |
| NeuroDevSim | phenomenological growth, migration and pruning of neurons in a tissue (Python, parallel) | the closest Python peer for growth stages; no evolvable genome, no integrated spiking kernel |
| DevNCA | neural cellular automata co-evolving developmental patterns and plasticity rules for spiking networks | the closest conceptual neighbour (development + spiking + evolution); no biological geometry, cell types or data interchange |
| NEST, Brian 2, NEURON, GeNN, Arbor | simulating spiking networks | networks are specified, not developed; neurogenesis-sim exports to them (SONATA now; PyNN and NeuroML 2 planned, roadmap phase J) |
| SONATA, NeuroML 2, PyNN, NIR | describing networks independently of a simulator | interchange formats, not development; targets of the exporters |
| Connectome-Manipulator | rewiring, fitting and transplanting connectomes of SONATA circuits | operates on given circuits; can serve as a baseline for, and manipulate, grown circuits written as SONATA |
| NEAT, HyperNEAT, ES-HyperNEAT, NDPs | evolving networks through (indirect) encodings | abstract encodings; no biological geometry, cell types, stages or spiking biophysics |
| GENESIS, MOOSE | detailed compartmental neurons, networks and chemical signalling, built from scripted objects; GENESIS was one of the first systems made for sharing model components (Wilson et al. 1989; Bower & Beeman 1998; Cornelis et al. 2012; Ray & Bhalla 2008) | networks are specified, not developed; shared parts are model code, not grown circuits with a genome and validation. Code: [genesis-sim/genesis-2.4](https://github.com/genesis-sim/genesis-2.4), [BhallaLab/moose-core](https://github.com/BhallaLab/moose-core) |
| Neurosim | teaching cellular and small-network electrophysiology: Hodgkin–Huxley, single channels, cables, small circuits, Wilson–Cowan populations (Heitler 2022) | hand-built circuits for teaching; no development, genomes or export; commercial Windows program |
| Neurosphere Simulator | teaching stem-cell-driven tissue growth with a 2D stochastic cellular automaton (Sipahi & Zupanc 2018; Zupanc et al. 2021) | growth only (division, death, resting stem cells, contact inhibition); no neurons, wiring or spikes |
| Connectome-constrained models | simulating measured wiring diagrams | wiring taken as given; neurogenesis-sim asks how development could produce its statistics |

## Models of neural development
- Turing AM (1952). The chemical basis of morphogenesis. *Philosophical Transactions of the Royal Society B* 237:37–72.
- Wolpert L (1969). Positional information and the spatial pattern of cellular differentiation. *Journal of
  Theoretical Biology* 25:1–47.
- Gierer A, Meinhardt H (1972). A theory of biological pattern formation. *Kybernetik* 12:30–39.
- Sperry RW (1963). Chemoaffinity in the orderly growth of nerve fiber patterns and connections. *PNAS* 50:703–710.
- Willshaw DJ, von der Malsburg C (1976). How patterned neural connections can be set up by self-organization.
  *Proceedings of the Royal Society B* 194:431–445.
- Swindale NV (1996). The development of topography in the visual cortex: a review of models. *Network* 7:161–247.
- Collier JR, Monk NAM, Maini PK, Lewis JH (1996). Pattern formation by lateral inhibition with feedback: a
  mathematical model of Delta–Notch intercellular signalling. *Journal of Theoretical Biology* 183:429–446.
- Brown A, Yates PA, Burrola P, Ortuño D, Vaidya A, Jessell TM, Pfaff SL, O'Leary DDM, Lemke G (2000). Topographic
  mapping from the retina to the midbrain is controlled by relative but not absolute levels of EphA receptor
  signaling. *Cell* 102:77–88.
- Gierer A (1983). Model for the retino-tectal projection. *Proceedings of the Royal Society of London B* 218:77–93.
- McLaughlin T, O'Leary DDM (2005). Molecular gradients and development of retinotopic maps. *Annual Review of
  Neuroscience* 28:327–355.
- Reber M, Burrola P, Lemke G (2004). A relative signalling model for the formation of a topographic neural map.
  *Nature* 431:847–853.
- Simpson HD, Mortimer D, Goodhill GJ (2009). Theoretical models of neural circuit development. *Current Topics in
  Developmental Biology* 87:1–51.
- van Ooyen A (2011). Using theoretical models to analyse neural development. *Nature Reviews Neuroscience*
  12:311–326.
- Goodhill GJ (2016). Can molecular gradients wire the brain? *Trends in Neurosciences* 39:202–211.

## Developmental and growth simulators
- Zubler F, Douglas R (2009). A framework for modeling the growth and development of neurons and networks.
  *Frontiers in Computational Neuroscience* 3:25. (Cx3D)
- Koene RA, Tijms B, van Hees P, et al. (2009). NETMORPH: a framework for the stochastic generation of large scale
  neuronal networks with realistic neuron morphologies. *Neuroinformatics* 7:195–210.
- Cuntz H, Forstner F, Borst A, Häusser M (2010). One rule to grow them all: a general theory of neuronal branching
  and its practical application. *PLoS Computational Biology* 6:e1000877. (TREES toolbox)
- Breitwieser L, Hesam A, de Montigny J, et al. (2022). BioDynaMo: a modular platform for high-performance
  agent-based simulation. *Bioinformatics* 38:453–460.
- De Schutter E (2023). Efficient simulation of neural development using shared memory parallelization. *Frontiers
  in Neuroinformatics* 17:1212384. doi:10.3389/fninf.2023.1212384 (NeuroDevSim)
- Sipahi R, Zupanc GKH (2018). Stochastic cellular automata model of neurosphere growth: roles of proliferative
  potential, contact inhibition, cell death, and phagocytosis. *Journal of Theoretical Biology* 445:151–165.
- Zupanc GKH, Lehotzky D, Tripp IP (2021). The Neurosphere Simulator: an educational online tool for modeling neural
  stem cell behavior and tissue growth. *Developmental Biology* 469:80–85. doi:10.1016/j.ydbio.2020.09.016

## Activity-dependent development
- Wong ROL (1999). Retinal waves and visual system development. *Annual Review of Neuroscience* 22:29–47.
- Ben-Ari Y (2002). Excitatory actions of GABA during development: the nature of the nurture. *Nature Reviews
  Neuroscience* 3:728–739.
- Khazipov R, Sirota A, Leinekugel X, et al. (2004). Early motor activity drives spindle bursts in the developing
  somatosensory cortex. *Nature* 432:758–761.
- Bi GQ, Poo MM (1998). Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic
  strength, and postsynaptic cell type. *Journal of Neuroscience* 18:10464–10472.
- Frémaux N, Gerstner W (2016). Neuromodulated spike-timing-dependent plasticity, and theory of three-factor learning
  rules. *Frontiers in Neural Circuits* 9:85.

## Developmental encodings and neuroevolution
- Kitano H (1990). Designing neural networks using genetic algorithms with graph generation system. *Complex Systems*
  4:461–476.
- Gruau F (1994). *Neural network synthesis using cellular encoding and the genetic algorithm.* PhD thesis, École
  Normale Supérieure de Lyon.
- Whitley D, Rana S, Heckendorn RB (1999). The island model genetic algorithm: on separability, population size and
  convergence. *Journal of Computing and Information Technology* 7:33–47.
- Stanley KO, Miikkulainen R (2002). Evolving neural networks through augmenting topologies. *Evolutionary
  Computation* 10:99–127.
- Stanley KO (2007). Compositional pattern producing networks: a novel abstraction of development. *Genetic
  Programming and Evolvable Machines* 8:131–162.
- Stanley KO, D'Ambrosio DB, Gauci J (2009). A hypercube-based encoding for evolving large-scale neural networks.
  *Artificial Life* 15:185–212.
- Risi S, Stanley KO (2012). An enhanced hypercube-based encoding for evolving the placement, density, and
  connectivity of neurons. *Artificial Life* 18:331–363.
- Zador AM (2019). A critique of pure learning and what artificial neural networks can learn from animal brains.
  *Nature Communications* 10:3770.
- Najarro E, Sudhakaran S, Risi S (2023). Towards self-assembling artificial neural networks through neural
  developmental programs. *Proceedings of the Artificial Life Conference (ALIFE 2023)*. doi:10.1162/isal_a_00697
- Gaskin B, et al. (2025). DevNCA: co-evolving developmental patterns and plasticity rules for self-organising spiking
  neural networks. *Proceedings of the Artificial Life Conference (ALIFE 2025)*. doi:10.1162/ISAL.a.840 (full author
  list not verified)
- Shuvaev S, Lachi D, Koulakov A, Zador A (2024). Encoding innate ability through a genomic bottleneck. *PNAS*
  121:e2409160121.

## Neuron models and spiking simulators
- Lapicque L (1907). Recherches quantitatives sur l'excitation électrique des nerfs traitée comme une polarisation.
  *Journal de Physiologie et de Pathologie Générale* 9:620–635.
- Hodgkin AL, Huxley AF (1952). A quantitative description of membrane current and its application to conduction and
  excitation in nerve. *Journal of Physiology* 117:500–544.
- Izhikevich EM (2003). Simple model of spiking neurons. *IEEE Transactions on Neural Networks* 14:1569–1572.
- Gerstner W, Kistler WM, Naud R, Paninski L (2014). *Neuronal Dynamics.* Cambridge University Press.
- Hines ML, Carnevale NT (1997). The NEURON simulation environment. *Neural Computation* 9:1179–1209.
- Wilson MA, Bhalla US, Uhley JD, Bower JM (1989). GENESIS: a system for simulating neural networks. *Advances in
  Neural Information Processing Systems* 1:485–492.
- Bower JM, Beeman D (1998). *The Book of GENESIS: Exploring Realistic Neural Models with the GEneral NEural
  SImulation System*, 2nd ed. Springer, New York.
- Ray S, Bhalla US (2008). PyMOOSE: interoperable scripting in Python for MOOSE. *Frontiers in Neuroinformatics*
  2:6. doi:10.3389/neuro.11.006.2008
- Cornelis H, Rodriguez AL, Coop AD, Bower JM (2012). Python as a federation tool for GENESIS 3.0. *PLoS ONE*
  7:e29018. doi:10.1371/journal.pone.0029018
- Brette R, Rudolph M, Carnevale T, et al. (2007). Simulation of networks of spiking neurons: a review of tools and
  strategies. *Journal of Computational Neuroscience* 23:349–398. doi:10.1007/s10827-007-0038-6
- Gewaltig MO, Diesmann M (2007). NEST (NEural Simulation Tool). *Scholarpedia* 2:1430.
- Davison AP, Brüderle D, Eppler J, et al. (2009). PyNN: a common interface for neuronal network simulators.
  *Frontiers in Neuroinformatics* 2:11. doi:10.3389/neuro.11.011.2008 (online 2008)
- Gleeson P, Crook S, Cannon RC, et al. (2010). NeuroML: a language for describing data driven models of neurons and
  networks with a high degree of biological detail. *PLoS Computational Biology* 6:e1000815.
- Yavuz E, Turner J, Nowotny T (2016). GeNN: a code generation framework for accelerated brain simulations.
  *Scientific Reports* 6:18854.
- Stimberg M, Brette R, Goodman DFM (2019). Brian 2, an intuitive and efficient neural simulator. *eLife* 8:e47314.
- Dai K, Hernando J, Billeh YN, et al. (2020). The SONATA data format for efficient description of large-scale
  network models. *PLoS Computational Biology* 16:e1007696.
- Eshraghian JK, Ward M, Neftci EO, et al. (2023). Training spiking neural networks using lessons from deep learning.
  *Proceedings of the IEEE* 111:1016–1054.

## Teaching with simulations
- de Jong T, Linn MC, Zacharia ZC (2013). Physical and virtual laboratories in science and engineering education.
  *Science* 340:305–308.
- Heitler B (2022). Neurosim: some thoughts on using computer simulation in teaching electrophysiology. *Journal of
  Undergraduate Neuroscience Education* 20:A284–A291. doi:10.59390/JGIP5297

## Connectomes and connectome-constrained models
- Peters A, Feldman ML (1976). The projection of the lateral geniculate nucleus to area 17 of the rat cerebral
  cortex. I. General description. *Journal of Neurocytology* 5:63–84. (origin of "Peters' rule")
- Hill SL, Wang Y, Riachi I, Schürmann F, Markram H (2012). Statistical connectivity provides a sufficient foundation
  for specific functional connectivity in neocortical neural microcircuits. *PNAS* 109:E2885–E2894.
- Markram H, Muller E, Ramaswamy S, et al. (2015). Reconstruction and simulation of neocortical microcircuitry.
  *Cell* 163:456–492.
- Billeh YN, Cai B, Gratiy SL, et al. (2020). Systematic integration of structural and functional data into
  multi-scale models of mouse primary visual cortex. *Neuron* 106:388–403.
- Scheffer LK, Xu CS, Januszewski M, et al. (2020). A connectome and analysis of the adult *Drosophila* central
  brain. *eLife* 9:e57443.
- Dorkenwald S, Matsliah A, Sterling AR, et al. (2024). Neuronal wiring diagram of an adult brain. *Nature*
  634:124–138.
- Schlegel P, Yin Y, Bates AS, et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*.
  *Nature* 634:139–152.
- Lappalainen JK, Tschopp FD, Prakhya S, et al. (2024). Connectome-constrained networks predict neural activity across
  the fly visual system. *Nature* 634:1132–1140.
- Shiu PK, Sterne GR, Spiller N, et al. (2024). A *Drosophila* computational brain model reveals sensorimotor
  processing. *Nature* 634:210–219.
- Berg S, Beckett IR, Costa M, Schlegel P, Januszewski M, Marin EC, et al. (2026). Sexual dimorphism in the complete
  *Drosophila* male central nervous system connectome. *Cell* 189:5504–5526.e15. doi:10.1016/j.cell.2026.08.015
  (FlyEM male CNS v1.0; preprint bioRxiv 10.1101/2025.10.09.680999). Data under CC-BY 4.0.
- Matsliah A, Yu S-c, Kruk K, et al. (2024). Neuronal parts list and wiring diagram for a visual system. *Nature*
  634:166–180. doi:10.1038/s41586-024-07981-1
- Nern A, Loesche F, Takemura S-y, et al. (2025). Connectome-driven neural inventory of a complete visual system.
  *Nature* 641:1225–1237. doi:10.1038/s41586-025-08746-0
- The MICrONS Consortium, Bae JA, Baptiste M, et al. (2025). Functional connectomics spanning multiple areas of mouse
  visual cortex. *Nature* 640:435–447. doi:10.1038/s41586-025-08790-w
- Reimann MW, Gevaert M, Shi Y, Lu H, Markram H, Muller E (2019). A null model of the mouse whole-neocortex
  micro-connectome. *Nature Communications* 10:3903. doi:10.1038/s41467-019-11630-x (statistical connectivity rules
  instantiated into a SONATA circuit)
- Pokorny C, Awile O, Isbister JB, Kurban K, Wolf M, Reimann MW (2025). A connectome manipulation framework for the
  systematic and reproducible study of structure–function relationships through simulations. *Network Neuroscience*
  9:207–236. doi:10.1162/netn_a_00429 (Connectome-Manipulator)

## Interchange formats, data standards and tools
Formats and libraries that neurogenesis-sim reads or writes, or plans to (roadmap phase J).
- Dai K, Hernando J, Billeh YN, Gratiy SL, Planas J, Davison AP, et al. (2020). The SONATA data format for efficient
  description of large-scale network models. *PLoS Computational Biology* 16:e1007696. doi:10.1371/journal.pcbi.1007696
- Dai K, Gratiy SL, Billeh YN, Xu R, Cai B, Cain N, et al. (2020). Brain Modeling ToolKit: an open source software
  suite for multiscale modeling of brain circuits. *PLoS Computational Biology* 16:e1008386.
  doi:10.1371/journal.pcbi.1008386 (BMTK)
- Pedersen JE, Abreu S, Jobst M, Lenz G, Fra V, Bauer FC, et al. (2024). Neuromorphic intermediate representation: a
  unified instruction set for interoperable brain-inspired computing. *Nature Communications* 15:8122.
  doi:10.1038/s41467-024-52259-9 (NIR)
- Cannon RC, Gleeson P, Crook S, Ganapathy G, Marin B, Piasini E, et al. (2014). LEMS: a language for expressing
  complex biological models in concise and hierarchical form and its use in underpinning NeuroML 2. *Frontiers in
  Neuroinformatics* 8:79. doi:10.3389/fninf.2014.00079
- Vella M, Cannon RC, Crook S, Davison AP, Ganapathy G, Robinson HPC, et al. (2014). libNeuroML and PyLEMS: using
  Python to combine procedural and declarative modeling approaches in computational neuroscience. *Frontiers in
  Neuroinformatics* 8:38. doi:10.3389/fninf.2014.00038
- Sinha A, Gleeson P, Marin B, Dura-Bernal S, Panagiotou S, Crook S, et al. (2025). The NeuroML ecosystem for
  standardized multi-scale modeling in neuroscience. *eLife* 13:RP95135. doi:10.7554/eLife.95135
- Gleeson P, Cantarelli M, Marin B, Quintana A, Earnshaw M, Sadeh S, et al. (2019). Open Source Brain: a collaborative
  resource for visualizing, analyzing, simulating, and developing standardized models of neurons and circuits.
  *Neuron* 103:395–411.e5. doi:10.1016/j.neuron.2019.05.019
- Abi Akar N, Cumming B, Karakasis V, et al. (2019). Arbor — a morphologically-detailed neural network simulation
  library for contemporary high-performance computing architectures. *27th Euromicro PDP*, 274–282.
  doi:10.1109/EMPDP.2019.8671560
- Rhodes O, Bogdan PA, Brenninkmeijer C, et al. (2018). sPyNNaker: a software package for running PyNN simulations on
  SpiNNaker. *Frontiers in Neuroscience* 12:816. doi:10.3389/fnins.2018.00816
- Pehle C-G, Pedersen JE (2021). Norse — a deep learning library for spiking neural networks. Zenodo.
  doi:10.5281/zenodo.4422025
- Cannon RC, Turner DA, Pyapali GK, Wheal HV (1998). An on-line archive of reconstructed hippocampal neurons. *Journal
  of Neuroscience Methods* 84:49–54. doi:10.1016/S0165-0270(98)00091-0 (origin of the SWC format)
- Thompson CL, Ng L, Menon V, Martinez S, Lee C-K, Glattfelder K, et al. (2014). A high-resolution spatiotemporal
  atlas of gene expression of the developing mouse brain. *Neuron* 83:309–323. doi:10.1016/j.neuron.2014.05.033
  (Allen Developing Mouse Brain Atlas; research and non-commercial use)
- Rübel O, Tritt A, Ly R, Dichter BK, Ghosh S, Niu L, et al. (2022). The Neurodata Without Borders ecosystem for
  neurophysiological data science. *eLife* 11:e78362. doi:10.7554/eLife.78362
- Garcia S, Guarino D, Jaillet F, Jennings T, Pröpper R, Rautenberg PL, et al. (2014). Neo: an object model for
  handling electrophysiology data in multiple formats. *Frontiers in Neuroinformatics* 8:10.
  doi:10.3389/fninf.2014.00010
- Smith AM, Niemeyer KE, Katz DS, Barba LA, Githinji G, Gymrek M, et al. (2018). Journal of Open Source Software
  (JOSS): design and first-year review. *PeerJ Computer Science* 4:e147. doi:10.7717/peerj-cs.147

Licences: these tools keep their own licences (several are GPL, LGPL or CeCILL, and the Allen data are
non-commercial). neurogenesis-sim uses them only as optional dependencies or as test references, never copies their
code, and never redistributes their data; see {doc}`../development/third-party`.

## Mapping classical mechanisms onto toolbox stages and `Param`s

| Mechanism / paper | Toolbox stage, rule, or `Param` | Key parameter mapping |
|---|---|---|
| Positional information (Wolpert 1969); morphogens (Turing 1952; Gierer & Meinhardt 1972) | `express`, `differentiate`, `AnalyticField`, `GridField` | `morphogens` weighted onto `K` expression channels; `condition` thresholds on `expr[k]` and `field_<name>` |
| Notch–Delta lateral inhibition (Collier et al. 1996) | `express` (`radius > 0`, `neighbor_weights < 0`) | Contact-radius neighbour sum suppresses `expr[0]` in adjacent cells (`examples/retinothalamic.py`) |
| Inside-out laminar neurogenesis (Angevine & Sidman 1961; Rakic 1972) | `cell_cycle_clock`, `temporal_competence`, `proliferate`, `migrate` | Exit cycle freezes competence; `migrate` stops at `target_layer` in `LayerStackField` (`examples/layered_sheet.py`) |
| Chemoaffinity gradients (Sperry 1963; McLaughlin & O'Leary 2005) | `grow_axons`, `expression_gradient`, `topographic` | `target = sigmoid(4 B (pos - 0.5) + c)` or graded `Expr` receptor levels |
| Receptor–ligand countergradients, absolute (Gierer 1983) or relative signalling (Brown et al. 2000; Reber et al. 2004) | `grow_axons` target rule `ligand_matching` | receptor `Expr` columns summed; ligand from target `Expr` or an analytic profile; `competition` blends set-point balance `R L = s0` with rank matching |
| Activity-dependent refinement & retinal waves (Willshaw & von der Malsburg 1976; Wong 1999) | `refine_by_activity` (`waves`), `competitive_elimination`, `prune` | Travelling wave currents + `STDPRule` / coactivity competition per target cell |
| Developmental GABA polarity switch (Ben-Ari 2002; Rivera et al. 1999) | `pharmacology`, `transporter_switch` | Context (`"immature"` vs `"mature"`) or age-driven NKCC1→KCC2 `e_rev` shift |
| STDP & three-factor learning (Bi & Poo 1998; Frémaux & Gerstner 2016) | `STDPRule`, `ThreeFactorRule`, `neuromodulate` | Exponential pre/post traces (`tau_plus`, `tau_minus`) and eligibility $\times$ volume-transmitted modulator |
| Peters' rule & morphology (Peters & Feldman 1976) | `grow_arbors`, `arbor_synapses`, `dendritic_attenuate` | Axonal–dendritic proximity via `CellList`, path-length delays, exponential dendritic attenuation |
| Island-model neuroevolution (Whitley et al. 1999) | `neurogenesis.evolution.islands.evolve`, `evolve_es`, `evolve_qd` | Isolated islands evaluated on fresh `seeds_of(island, gen, n)` each generation |

## Measured growth and simulation times on reference circuits
Timings measured on a single CPU (`JAX_PLATFORMS=cpu`, `docs/_scripts` benchmark):

| Circuit / workload | Size ($N$ cells, $E$ synapses) | Growth time | 1 s simulation (1,000 ticks) |
|---|---|---|---|
| `examples/topographic_map.py` (seed 0) | 236, 124 | 20.4 ms | 5.7 ms (`lif_int`, JAX CPU) |
| `examples/layered_sheet.py` (15 stages) | 112, 686 | 1.68 s | 10.4 ms (`lif_int`, JAX CPU) |
| `examples/retinothalamic.py` (WT, 4 waves) | 423, 760 | 3.01 s | 19.5 ms (`lif_int`, JAX CPU) |
| Cortical column (`generate --neurons 1000`) | 1,000, 28,670 | — | 62.1 ms (`numba_backend`), 178.3 ms (`lif_int` JAX), 280.3 ms (`two_compartment`), 1.199 s (`hh`), 74.26 s (Python `reference`) |

Simulators such as Cx3D / BioDynaMo solve continuous 3D physical forces between neurites, whereas Brian 2 and NEST
target biophysical conductance / network simulation without an integrated evolvable developmental schedule; grown
networks can be handed to NEST, NEURON, or Brian 2 via {doc}`../integration/other-simulators`.

## BibTeX file
All references listed above are available in BibTeX format: {download}`references.bib <../_static/references.bib>`.
