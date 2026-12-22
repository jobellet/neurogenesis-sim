# Interactive foraging demos

Two pages run a grown spiking brain in a world of hidden rules. Each page is one file, needs no install, and holds the simulator itself (Rust, compiled to WebAssembly).

- <a href="_static/demos/whisker_treadmill_1d.html" target="_blank" rel="noopener"><strong>Ring of hidden rules (1D)</strong></a>: an evolved brain walks a ring of 180 trees next to a second animal: the same brain with learning off, a rule without memory, an animal told all rules, or you. Eight kinds of rules, mixed or one at a time, are drawn again for each life. The page shows every cell and its spikes.
- <a href="_static/demos/whisker_orchard.html" target="_blank" rel="noopener"><strong>Endless orchard (2D)</strong></a>: rules nested without end. Each rule is hidden in the exceptions of the one above it and pays more. Play it yourself, or watch scripted learners and the grown brain.

## What the pages show

| world | animal | energy per life |
|---|---|---|
| ring, 24 new lives of 400 s | brain, learning on | 2 824 ± 803 |
| | brain, learning stops at 40 s | 1 380 |
| | brain, learning off | −1 020 |
| | best rule without memory | 1 041 |
| | told all rules | 10 680 |
| orchard, 96 lives of 600 s | best rule without memory (mouth shut) | 0 |
| | told rules 1 to 3 / 1 to 8 | 13 697 ± 368 / 180 495 ± 22 777 |
| | scripted learner that remembers steps | 16 146 ± 2 184 |
| | scripted learner that infers rules | 64 024 ± 12 528 |

± is a 95 % interval over lives. The brain was designed by hand, then varied by 30 generations of evolution on the ring. It learns which smells are food; it does not yet use the rules that predict a tree *before* the animal arrives. In the orchard it loses energy (−2 745 ± 884 in 400 s; −9 509 ± 840 without learning): it was never selected there.

## The same simulator on the command line

[`examples/foraging_demo_rust/`](https://github.com/jobellet/neurogenesis-sim/tree/main/examples/foraging_demo_rust) holds the source of the pages. The browser and the command line give the same lives.

```bash
git clone https://github.com/jobellet/neurogenesis-sim.git
cd neurogenesis-sim/examples/foraging_demo_rust
cargo test --release
cargo build --release

# The evolved brain on the ring: 8 lives of 400 s, with and without learning
./target/release/whisker-orchard micro --founders genomes/ring_forager.json --params worlds/ring_all.json --seconds 400
./target/release/whisker-orchard micro --founders genomes/ring_forager.json --params worlds/ring_all.json --seconds 400 --learning-off

# What each depth of the orchard's rules pays
./target/release/whisker-orchard ow2-payoff --params worlds/orchard_nested.json
```

Its [README](https://github.com/jobellet/neurogenesis-sim/blob/main/examples/foraging_demo_rust/README.md) explains the rules, the open 2D ecology (`run`, `view`), the evolution command (`ga`) and how to rebuild the pages.
