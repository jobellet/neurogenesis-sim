# Circuit catalogue

Circuit cards are JSON files in the folder `catalogue/` of the repository. A card holds a project, its genome, its targets, the
values measured on three development seeds, a cost estimate and its authors. The test suite grows every card again and
compares the values. One line loads a card, to change it or evolve it further.

There is one card now.

```{raw} html
<div class="catalogue-container">
  <div class="catalogue-grid">
    <div class="catalogue-card" data-category="Example">
      <div class="catalogue-card-body">
        <div class="catalogue-card-header">
          <h3 class="catalogue-card-title">cortical-alpha-microcircuit</h3>
          <span class="catalogue-card-category">Example</span>
        </div>
        <div class="catalogue-target-desc">
          A small example of the format: excitatory and inhibitory cells in a box, joined by growing axons. It has no drivers, so it
          is silent without input. The name is only a name: no alpha rhythm was measured in it.
        </div>
        <div class="catalogue-metrics-row">
          <div class="catalogue-metric-item">
            <span class="catalogue-metric-val">60</span>
            <span class="catalogue-metric-label">Neurons</span>
          </div>
          <div class="catalogue-metric-item">
            <span class="catalogue-metric-val">27&ndash;31</span>
            <span class="catalogue-metric-label">Synapses</span>
          </div>
        </div>
        <div class="catalogue-cost-specs">
          <span><strong>Memory:</strong> 4.6 kB</span>
          <span><strong>Speed:</strong> 0.01 s / sim sec</span>
        </div>
        <div class="catalogue-card-footer">
          <div class="catalogue-code-row">
            <code>from neurogenesis.data.catalogue import pull; proj = pull("cortical-alpha-microcircuit")</code>
            <button class="catalogue-copy-btn" data-snippet="from neurogenesis.data.catalogue import pull; proj = pull('cortical-alpha-microcircuit')">Copy</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>
```

| Measure | Target | Seeds 1000, 1001, 1002 | Reached |
|---|---|---|---|
| `cell_count` | 60 | 60, 60, 60 | yes |
| `modularity` | 0.25 | 0.4928, 0.4756, 0.4789 | no |
| `within_group_fraction` | 0.5 | 1, 1, 1 | no |

## Using Catalogue Microcircuits

Any catalogued microcircuit can be pulled with a single Python command, perturbed with pharmacological agents or genetic mutations, and simulated or re-evolved:

```python
from neurogenesis.data.catalogue import pull
from neurogenesis.pharmacology import apply_drug, Profile, Receptor
from neurogenesis.stages.base import run_schedule

# 1. Pull the card
project = pull("cortical-alpha-microcircuit")

# 2. Grow the microcircuit
tissue = run_schedule(project.to_dict(), project.genome, seed=1000)

# 3. Perturb in place with pharmacology
profile = Profile("gaba_ampa", receptors=[Receptor("ampa", sign=1), Receptor("gabaa", sign=-1)])
apply_drug(
    tissue,
    profile,
    drug="diazepam",
    dose=0.5,
    effect="modulator",
    receptor="gabaa",
)

# 4. Measure readouts
print(f"Loaded circuit with {len(tissue.alive)} cells and {len(tissue.connectivity.pre)} synapses.")
```

To make a card of your own circuit, use the CLI. Give your real ORCID: the format of the number is checked, its owner is not.

```bash
python -m neurogenesis share --project my_experiment.json --targets targets.json \
  --author "Your Name" --orcid "xxxx-xxxx-xxxx-xxxx" --out catalogue/my-circuit.json
```

On this page, list only cards that are in the folder, with the numbers of their files.
