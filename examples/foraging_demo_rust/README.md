# Whisker Orchard: fast foraging simulator in Rust

Foraging animals whose spiking networks develop from genes and learn online with local eligibility traces and diffusing dopamine. The same source files run on the command line and, compiled to WebAssembly, in the two [demo pages](../../docs/demos.md).

## The two worlds of hidden rules

**Ring** (`src/ow.rs`, `worlds/ring_*.json`): a ring of 180 trees. Eight kinds of rules lie side by side: a map from smells to food and traps, new smells with one jackpot, a dark stretch that flips the map, a signpost, a repeated smell, what follows a smell, what follows a repeat, every n-th tree.

**Endless orchard** (`src/ow2.rs`, `worlds/orchard_nested.json`): trees on a hexagonal grid without borders. The rules are nested:

| depth | rule |
|---|---|
| 1 | a plane in the space of smells separates food from traps; some smells are special |
| 2 | dark groves flip the map, food and harm × 2 |
| 3 | fog groves flip it or not; the signpost tells; food and harm × 3; drawn again every 60 s |
| 4 | an event hides a ripe fruit on the grey tree on one side |
| 5 | the next hidden fruit is one step further, with the same turn each time; the k-th pays 80 + 20 k |
| 6 | every n1-th turn is different |
| 7, 8, … | every n1·n2-th turn is different again, and so on without a last level |

All rules are drawn again for each life, so genes cannot store the answers. `results/orchard_payoff.json` holds what scripted animals earn at each depth.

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
- **Run a grown brain in a world of hidden rules (one JSON line per genome):**
  ```bash
  ./target/release/whisker-orchard micro --founders genomes/ring_forager.json --params worlds/ring_all.json --seconds 400
  ./target/release/whisker-orchard micro --founders genomes/orchard_start.json --params worlds/orchard_nested.json --seconds 400
  ```
- **Measure what each depth of the orchard's rules pays (about a minute on 4 cores):**
  ```bash
  ./target/release/whisker-orchard ow2-payoff --params worlds/orchard_nested.json --out results/orchard_payoff.json
  ```
- **See all CLI options and genetic algorithm (`ga`) / microworld (`micro`) subcommands:**
  ```bash
  ./target/release/whisker-orchard --help
  ```

## The demo pages

`web/` compiles the simulator to WebAssembly without any extra tool, and `build_web.py` puts it, the worlds, the genomes and the page sources of `web/pages/` into two single files:

```bash
rustup target add wasm32-unknown-unknown
python build_web.py --out ../../docs/_static/demos
node web/check_parity.mjs web/target/wasm32-unknown-unknown/release/whisker_web.wasm target/release/whisker-orchard
```

The last command checks that the browser and the command line give the same lives. Rebuild the pages after any change of the simulator, the worlds or the page sources: `tests/test_demo_pages.py` fails when a page is older than its source.
