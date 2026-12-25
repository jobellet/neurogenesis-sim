"""The demo pages in the documentation are built files: they must match the sources in examples/foraging_demo_rust."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "foraging_demo_rust"
OUT = ROOT / "docs" / "_static" / "demos"

spec = importlib.util.spec_from_file_location("build_web", DEMO / "build_web.py")
build_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_web)


@pytest.mark.parametrize("name, file, data", build_web.pages(), ids=lambda v: v if isinstance(v, str) else "")
def test_page_is_built_from_current_sources(name, file, data):
    html = (OUT / file).read_text(encoding="utf-8")
    wasm = re.search(r'id="wasm">([^<]*)<', html).group(1)
    assert len(wasm) > 100_000
    assert html == build_web.page(name, data, wasm, build_web.source_hash()), "rebuild with examples/foraging_demo_rust/build_web.py"


def test_docs_link_every_page():
    text = (ROOT / "docs" / "demos.md").read_text(encoding="utf-8")
    assert {p.name for p in OUT.glob("*.html")} == set(re.findall(r"_static/demos/([\w.]+)", text))
