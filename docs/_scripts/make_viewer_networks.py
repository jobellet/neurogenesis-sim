"""Networks that the documentation opens in the 3D viewer (`_static/viewer/index.html?network=../networks/<name>.json`).

Runs the examples and writes the network each one grows to docs/_static/networks/, without spaces, with an input or a
refractory period where the bare network would be silent or saturated (`prepare`). The files are committed;
`tests/test_docs_viewer_networks.py` grows them again and fails when an example no longer gives the committed network.
Run from the repository root after changing an example (about 10 s):

    python docs/_scripts/make_viewer_networks.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_static" / "networks"
EXAMPLES = ("topographic_map", "layered_sheet", "hand_drawn_column", "hand_built_network")
INPUT = 1                      # role of input cells in a saved network
POISSON = 1                    # neuron mode of a Poisson driver


def drive(neurons, hz: float) -> None:
    for n in neurons:
        n["mode"], n["poissonHz"] = POISSON, hz


def prepare(name: str, net: dict) -> dict:
    """What the viewer needs to show activity; the wiring is untouched. Said on the pages that link to the networks."""
    neurons = net["neurons"]
    if name == "topographic_map":                               # the sensor sheet is driven from outside in the example
        drive([n for n in neurons if n["role"] == INPUT], 20.0)
    elif name == "hand_drawn_column":                           # 20 excitatory cells as drivers, as in the example's `simulate`
        exc = [n for n in neurons if n["baseWeight"] > 0]
        drive([exc[i] for i in np.random.default_rng(0).choice(len(exc), 20, replace=False)], 40.0)
    if name != "topographic_map":                               # recurrent excitation without a refractory period saturates
        for n in neurons:
            n["refractory"] = 5 if name == "hand_drawn_column" else 10
    return net


def grow(name: str) -> str:
    """The network of `examples/<name>.py` as compact JSON text."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "examples" / f"{name}.py"), "--cpu", "--out", tmp], check=True, cwd=ROOT,
                       stdout=subprocess.DEVNULL)
        net = json.loads((Path(tmp) / "network.json").read_text())
    return json.dumps(prepare(name, net), separators=(",", ":")) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in EXAMPLES:
        text = grow(name)
        (OUT / f"{name}.json").write_text(text)
        print(f"{name}: {len(text) // 1024} KB")


if __name__ == "__main__":
    main()
