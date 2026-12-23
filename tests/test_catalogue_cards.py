"""Automated validation tests for community catalogue circuit cards (Track 3).

Every card in catalogue/ must:
1. Conform to the neurogenesis-card/1 schema (validate_card).
2. Name its authors; an ORCID or a DOI is optional, and valid when it is there.
3. Re-grow deterministically on validation seeds [1000, 1001, 1002] reproducing stored metrics.
4. Support the pull -> perturb -> grow remix loop.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import pytest
import numpy as np

from neurogenesis.data.catalogue import (
    CARD_FORMAT,
    CardError,
    load_card,
    pull,
    validate_card,
)
from neurogenesis.data.targets import TARGETS
from neurogenesis.stages.base import run_schedule

CATALOGUE_DIR = Path(__file__).resolve().parents[1] / "catalogue"


def get_catalogue_cards():
    if not CATALOGUE_DIR.exists():
        return []
    cards = []
    seen_ids = set()
    for p in sorted(CATALOGUE_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("format") == CARD_FORMAT:
                cid = data.get("id")
                # Deduplicate if both kebab-case and snake_case files exist for same card id
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    cards.append(p)
        except Exception:
            cards.append(p)
    return cards


@pytest.mark.parametrize("card_path", get_catalogue_cards())
def test_catalogue_card_schema_and_determinism(card_path):
    """Test that each catalogue card validates and deterministically reproduces recorded target metrics."""
    card = load_card(card_path)
    validate_card(card)

    assert card["format"] == CARD_FORMAT
    assert "id" in card and card["id"]
    assert "version" in card

    # Validate provenance
    authors = card["provenance"]["authors"]
    assert len(authors) > 0
    for a in authors:
        assert a["name"]

    # Validate compute cost declaration
    cost = card["compute_cost"]
    assert cost["memory_bytes"] > 0
    assert cost["ops_per_tick"] > 0
    assert isinstance(cost["verdict"], str)

    # Re-grow on validation seeds and check deterministic target metric reproduction
    val = card["validation"]
    seeds = val["seeds"]
    assert set(seeds) >= {1000, 1001, 1002}
    stored_scores = val["scores"]

    project_data = card["project"]
    genome = card["genome"]
    targets = card.get("targets", [])

    for idx, s in enumerate(seeds):
        tissue = run_schedule(project_data, genome, seed=s)
        assert len(tissue.alive) > 0

        # Evaluate targets and check reproducibility against stored values
        if idx < len(stored_scores):
            expected = stored_scores[idx]
            for tgt in targets:
                metric = tgt.get("metric")
                if metric in expected:
                    if metric in TARGETS:
                        actual = TARGETS[metric](tissue, tgt)
                    elif metric == "cell_count":
                        actual = float(len(tissue.alive))
                    else:
                        continue
                    np.testing.assert_allclose(actual, expected[metric], rtol=1e-3, atol=1e-3,
                                               err_msg=f"Seed {s} metric {metric} diverged")


@pytest.mark.parametrize("card_path", get_catalogue_cards())
def test_catalogue_card_remix_loop(card_path):
    """Test the one-line loader pull() and remix loop on each catalogue card."""
    card = load_card(card_path)
    proj = pull(card["id"])

    assert proj.metadata.get("card") == card["id"]
    assert proj.version == "1.2.0"

    # Perturb genome
    if "drugs" in proj.genome and isinstance(proj.genome["drugs"], dict):
        orig_dose = proj.genome["drugs"].get("dose", 1.0)
        proj.genome["drugs"]["dose"] = orig_dose * 2.0
    else:
        proj.genome["drug_dose"] = 2.5

    # Re-grow perturbed tissue
    tissue = run_schedule(proj.to_dict(), proj.genome, seed=1000)
    assert len(tissue.alive) > 0


def orcid_is_valid(orcid):
    """The check digit of an ORCID (ISO 7064 mod 11-2)."""
    total = 0
    for c in orcid.replace("-", "")[:-1]:
        total = (total + int(c)) * 2
    return "0123456789X"[(12 - total % 11) % 11] == orcid[-1]


EXAMPLE_ORCID = "0000-0002-1825-0097"                        # the example number of orcid.org, nobody's own


def test_the_page_lists_the_cards_that_exist():
    """Every circuit on the catalogue page is a file in catalogue/, and every file is on the page, with its own numbers."""
    text = (Path(__file__).resolve().parents[1] / "docs" / "catalogue.md").read_text(encoding="utf-8")
    cards = [json.loads(p.read_text(encoding="utf-8")) for p in get_catalogue_cards()]
    ids = {c["id"] for c in cards}
    assert set(re.findall(r'class="catalogue-card-title">([^<]+)<', text)) == ids
    assert set(re.findall(r"""pull\(["']([^"']+)["']\)""", text)) <= ids
    for card in cards:
        for target in card["targets"]:
            values = ", ".join(f"{s[target['metric']]:g}" for s in card["validation"]["scores"])
            assert f"| `{target['metric']}` | {target['value']:g} | {values} |" in text


def test_author_numbers_are_real():
    """No ORCID with a wrong check digit, and no example number, on the page or in a card."""
    root = Path(__file__).resolve().parents[1]
    for path in [root / "docs" / "catalogue.md", *get_catalogue_cards()]:
        for orcid in re.findall(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b", path.read_text(encoding="utf-8")):
            assert orcid_is_valid(orcid) and orcid != EXAMPLE_ORCID, (path.name, orcid)
    assert orcid_is_valid(EXAMPLE_ORCID) and not orcid_is_valid("0000-0001-9234-5678")


def test_viewer_static_redirect_and_bundle():
    """Verify that docs/_static/viewer.html redirect shim exists and forwards query params to viewer/index.html."""
    repo_root = Path(__file__).resolve().parents[1]
    viewer_html = repo_root / "docs" / "_static" / "viewer.html"
    assert viewer_html.exists(), "docs/_static/viewer.html redirect shim must exist"
    viewer_content = viewer_html.read_text(encoding="utf-8")
    assert "viewer/index.html" in viewer_content
    assert "window.location.search" in viewer_content

    viewer_index = repo_root / "docs" / "_static" / "viewer" / "index.html"
    assert viewer_index.exists(), "docs/_static/viewer/index.html must exist"

    # Verify presets are chunked and present in assets
    assets_dir = repo_root / "docs" / "_static" / "viewer" / "assets"
    assert assets_dir.exists()
    preset_chunks = list(assets_dir.glob("microcircuit_100-*.js"))
    assert len(preset_chunks) > 0, "microcircuit_100 chunk must be present in viewer/assets"

