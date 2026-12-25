# Tutorial 14 — Studies: a plan, a held-out test, a log

A study uses a model to answer a question about data. Two mistakes make its answer worthless without anybody noticing:
the test data were used while the model was built, or the plan was changed after the result was seen. The module
`neurogenesis.study` makes both visible. It is the software part of the {doc}`../development/research-protocol`, which is
still a draft.

The example `examples/studies/division_rounds` runs in seconds. Its data are synthetic (`make_data.py`): progenitors divide
with probability 0.6 in a first round and 0.3 in a second one. The question is whether one probability for both rounds
explains the cell counts. The answer should be no.

## The plan
The plan is a JSON file next to the project. Its parts:

| Entry | Content |
|---|---|
| `question`, `decision` | the question, and which result answers it either way |
| `processes` | the inventory: every process known to act in the system, its `source`, `included` or not, the `reason` if not |
| `project` | a Project file (or the project itself) |
| `parameters` | the provenance of every number of the project |
| `datasets` | `source`, `licence`, and for a file its `path` and `sha256`; `held_out` when only the test may open it |
| `conditions` | experimental conditions: `genome` entries merged over the genome, stages left out (`skip`) |
| `fit` | `targets` (as in {doc}`fitting-validation`), `seeds`, `iterations`, `optimiser_seed` |
| `test` | the held-out `targets` and other `seeds` |
| `pilots` | the pilot runs, by number, each with a note |
| `version`, `date`, `changes` | from version 2 on: the date, the reason, and the results that were already seen |

**Parameters.** A key is `<stage>.<param>`, or a path that starts with `geometry.`, `fields.` or `genome.`; `*` stands for
several. An entry is written as in a parameter profile ({doc}`../reference/profiles`): `measured`, `derived`, `assumed` or
`free`, with its quantity and source, or `"profile:<id>#<key>"` to take the entry of a profile. A `Fit` param has the status
`fitted`. A number without an entry stops the study.

**The held-out targets** are best kept in their own file, so that the plan shows its hash and not its values:
```json
"test": {"targets": {"file": "held_out.json", "sha256": "16141314..."}, "seeds": [100, 101, 102]}
```
Each has a `value` and a `scale` (the outcome holds when the mean over the seeds is within `scale` of `value`) or a `gate`
with `min` and `max`.

## Run it
Copy the example into a git repository of your own, then:
```bash
python -m neurogenesis study check study.json              # problems stop every run; notes are for the reader
python -m neurogenesis study pilot study.json --seeds 50   # try the fit, on seeds that are not used later
git add . && git commit -m "Plan of the study"             # first list the pilot in the plan
python -m neurogenesis study fit study.json
python -m neurogenesis study test study.json
```
The test prints every outcome:
```
division_rounds, version 1: confirmatory
question: Does one division probability, the same in both rounds, explain the number of cells?
  NOT HELD  cells, first round only: model 146.2 ± 3.82 (SD over 10 seeds), data 159.3
  NOT HELD  cells, second round only: model 146.1 ± 5.78 (SD over 10 seeds), data 128.9
```
One probability fits the count after both rounds, and misses both held-out counts: the answer is no.

## What is refused, and what is only marked
| Situation | What happens |
|---|---|
| the plan has a problem (no provenance, a seed or a target in both sets, a wrong hash, a pilot that is not listed) | nothing runs |
| the plan is not committed | refused, or marked exploratory with `--exploratory` |
| a target marked `"held_out": true` reaches `fit` or `jacobian`, also outside a study | `HeldOutError` |
| the plan changed after a fit or a test | refused until `version` goes up, with an entry in `changes` |
| a second test of the same version | refused |
| a test of a later version | allowed, marked exploratory: the held-out set has been seen |

The software cannot know what a person looked at outside it, and anybody can edit a file. It shows an honest reader what
came first; it does not stop a dishonest one. It also cannot judge the inventory: `study check` notes when nobody is named
under `inventory_checked_by` and `approved_by`.

## The log
Each run writes two lines to `<study>_runs/log.jsonl`, one at its start and one at its end, and its files to
`<study>_runs/<number>/`. The lines hold the time, the command, the commit, the hash and the commit time of the plan, the
versions of the toolbox, Python and NumPy, the seeds, the settings, and the hash of every output. A failed run keeps its error,
and a run without an end line was interrupted. Commit the folder with the results. `python -m neurogenesis study log
study.json` lists the runs.

Your own code can use the same log and the same lock on the data:
```python
from neurogenesis.study import Study

study = Study.load("study.json")
with study.run("analysis", seeds=[7], settings={"window": 20}) as r:
    (r["folder"] / "table.csv").write_text("...")
    r["result"]["effect"] = 0.3
study.data("mutant counts")          # HeldOutError when the dataset is held out
```
