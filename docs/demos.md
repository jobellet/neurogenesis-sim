# Interactive Foraging & Development Demos

Explore how compact developmental genomes grow spiking neural circuits and adapt online during foraging — directly in your browser (zero install) or at native speed via the standalone Rust CLI.

## Browser simulations (interactive HTML)

Both demos are standalone single-file web apps bundled with pre-evolved genomes, a live 3D/2D brain development inspector, and real-time spiking + dopamine diffusion views:

- <a href="_static/demos/whisker_treadmill_1d.html" target="_blank" rel="noopener"><strong>1D Whisker Treadmill &amp; Brain Development Demo</strong></a> — Interactive 1D patch-foraging treadmill with live developmental stage playback, cell-type/synapse inspector, and online three-factor dopamine learning.
- <a href="_static/demos/whisker_orchard.html" target="_blank" rel="noopener"><strong>2D Whisker Orchard Ecology Demo</strong></a> — Open 2D multi-agent foraging and predator-prey orchard with real-time neural development, speciation, and environmental rules.

## Fast standalone Rust simulator

The identical world and developmental-brain rules are also available as a multithreaded Rust binary in [`examples/foraging_demo_rust/`](https://github.com/jobellet/neurogenesis-sim/tree/main/examples/foraging_demo_rust) for large-scale sweeps and laboratory probes:

```bash
git clone https://github.com/jobellet/neurogenesis-sim.git
cd neurogenesis-sim/examples/foraging_demo_rust
cargo test
cargo build --release

# Run a 600 s 2D orchard simulation and open the snapshot timeline viewer
./target/release/whisker-orchard run --seed 7 --duration 600 --out ./run_out
./target/release/whisker-orchard view --dir ./run_out --port 8080
```

See [examples/foraging_demo_rust/README.md](https://github.com/jobellet/neurogenesis-sim/blob/main/examples/foraging_demo_rust/README.md) for hidden-cycles presets (`presets/hidden_cycles.json`), the 3-tree timing/anticipation `probe` battery, and evolutionary `ga` / `micro` commands.
