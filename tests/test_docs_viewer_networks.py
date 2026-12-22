"""J12: every network that a docs page opens in the 3D viewer exists and is the one its example grows today."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_viewer_networks", ROOT / "docs" / "_scripts" / "make_viewer_networks.py")
maker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maker)


@pytest.mark.parametrize("name", maker.EXAMPLES)
def test_committed_network_is_what_the_example_grows(name):
    old, new = json.loads((maker.OUT / f"{name}.json").read_text()), json.loads(maker.grow(name))
    hint = "run: python docs/_scripts/make_viewer_networks.py"
    assert old["synapses"] == new["synapses"], hint
    assert len(old["neurons"]) == len(new["neurons"]), hint
    for a, b in zip(old["neurons"], new["neurons"]):
        assert a.keys() == b.keys()
        assert all(a[k] == pytest.approx(b[k], abs=0.011) for k in a), hint          # coordinates are saved with 2 decimals


def test_links_of_the_docs_point_to_these_networks():
    linked = set()
    for page in (ROOT / "docs").rglob("*.md"):
        for target, name in re.findall(r"\(([^()\s]*viewer/index\.html)\?network=\.\./networks/(\w+)\.json", page.read_text()):
            assert (page.parent / target).resolve() == ROOT / "docs" / "_static" / "viewer" / "index.html", page
            linked.add(name)
    assert linked == set(maker.EXAMPLES) == {p.stem for p in maker.OUT.glob("*.json")}
