# Whisker Orchard — Fast Standalone Rust Simulation

High-speed multithreaded Rust simulator for 1D and 2D foraging agents whose spiking neural networks develop from compact morphogenetic genomes and learn online via local eligibility traces and diffusing dopamine.

This standalone crate mirrors the browser simulations ([1D Whisker Treadmill](../../docs/_static/demos/whisker_treadmill_1d.html) and [2D Whisker Orchard](../../docs/_static/demos/whisker_orchard.html)) at native compiled speed using `rayon`.

## Build and test

```bash
cd examples/foraging_demo_rust
cargo test
cargo build --release
```

The release binary is created at `target/release/whisker-orchard`.

## Quick start

Run a 600-second 2D foraging simulation with snapshot timeline saving and a browser viewer:

```bash
./target/release/whisker-orchard run --seed 7 --duration 600 --out ./run_out
./target/release/whisker-orchard view --dir ./run_out --port 8080
```

Then open <http://127.0.0.1:8080> in your browser to scrub through the saved timeline.

## Useful commands

- **Start from un-evolved designed programs (`--designed`):**
  ```bash
  ./target/release/whisker-orchard run --designed --duration 300 --out ./run_designed
  ```
- **Run a hidden-cycles regime where trees ripen asynchronously:**
  ```bash
  ./target/release/whisker-orchard run --params presets/hidden_cycles.json --duration 600 --out ./run_hidden
  ```
- **Run the 3-tree timing / anticipation laboratory probe:**
  ```bash
  ./target/release/whisker-orchard probe --lives 16 --seconds 600 --out probe.json
  ```
- **Inspect developmental reproducibility across seeds:**
  ```bash
  ./target/release/whisker-orchard devtest --seeds 5
  ```
- **See all CLI options and genetic algorithm (`ga`) / microworld (`micro`) subcommands:**
  ```bash
  ./target/release/whisker-orchard --help
  ```
