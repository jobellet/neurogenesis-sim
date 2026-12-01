# Use cases

| Use case | Workflow | Status |
|---|---|---|
| {doc}`topographic-map` | unsupervised (genes) | runs today (`examples/topographic_map.py`) |
| {doc}`shared-modules` | supervised + genetic, shared as modules | runs today (`Module`, `compose`, `validate_module`) |
| {doc}`layered-sheet` | semi-supervised (hand-made layers + stages) | runs today (`examples/layered_sheet.py`) |
| {doc}`connectome-constrained` | supervised import + semi-supervised fitting to connectome statistics | runs today (`examples/optic_lobe_column.py`) |
| {doc}`developmental-hypotheses` | knockouts, timing changes, activity manipulations | runs today (`knockout`, stage schedules, `pharmacology`) |
| {doc}`retinothalamic` | genes + activity, four conditions with pre-registered hypotheses | runs today (`examples/retinothalamic.py`) |
| {doc}`retinocollicular-knockin` | measured gradients, knock-in phenotypes compared with mouse data (Hjorth et al. 2015) | runs today (`examples/retinocollicular_knockin.py`, data by manifest) |
| {doc}`meg-laminar-human-neurons` | what laminar MEG measures: 156 human neurons, a realistic head, four controls | runs today (`examples/meg_human_neurons.py`, data by manifest) |
| {doc}`meg-from-circuits` | expected MEG of circuits: laminar depth of inputs, cancellation over folded sheets (checks of published claims) | runs today (`examples/meg_laminar_depth.py`, `examples/meg_folded_sheet.py`) |
| {doc}`teaching` | interactive exploration in the browser playground and 3D viewer | available |

```{toctree}
:hidden:

topographic-map
shared-modules
layered-sheet
connectome-constrained
developmental-hypotheses
retinothalamic
retinocollicular-knockin
meg-laminar-human-neurons
meg-from-circuits
teaching
```
