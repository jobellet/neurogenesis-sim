"""Synthetic data of the example study `division_rounds`: a tissue whose progenitors divide with probability 0.6 in the
first round and 0.3 in the second. The study's model has one probability for both rounds, so its held-out test must fail.

    python examples/studies/division_rounds/make_data.py          # writes held_out.json, prints the fit target and the hash
"""
import copy
import hashlib
import json
from pathlib import Path

from neurogenesis.fitting import evaluate

HERE = Path(__file__).resolve().parent
SEEDS = range(900, 920)                       # 20 tissues, on seeds that the study does not use
TRUTH = {"round1": 0.6, "round2": 0.3}


def measure():
    """Mean cell count of the synthetic tissue in each condition of the study."""
    study = json.loads((HERE / "study.json").read_text())
    project = copy.deepcopy(json.loads((HERE / "project.json").read_text()))
    for stage in project["schedule"]:
        if stage["name"] in TRUTH:
            stage["params"]["prob"] = TRUTH[stage["name"]]
    names = [None, *study["conditions"]]
    targets = [dict(metric="cell_count", value=0, **({"condition": c} if c else {})) for c in names]
    _, values = evaluate(project, {}, targets, SEEDS, study["conditions"])
    return {c: round(sum(v[i] for v in values) / len(values), 1) for i, c in enumerate(names)}


if __name__ == "__main__":
    counts = measure()
    held_out = [{"name": f"cells, {c.replace('_', ' ')}", "metric": "cell_count", "condition": c, "value": n, "scale": 6}
                for c, n in counts.items() if c]
    text = json.dumps({"targets": held_out}, indent=1) + "\n"
    (HERE / "held_out.json").write_text(text)
    print(f"fit target: cell_count {counts[None]}")
    print(f"held_out.json: sha256 {hashlib.sha256(text.encode()).hexdigest()}")
