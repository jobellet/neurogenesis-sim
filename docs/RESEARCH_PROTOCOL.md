# Research protocol for simulation studies (DRAFT, to be approved by the maintainer)

> **Status: draft written by an AI agent on 2026-11-29 for the maintainer to correct and approve.** Until it is
> approved, it is a proposal. Agents must not change this file on their own; they propose changes in a pull request.

This protocol is for **studies** done with the toolbox: using a model to answer a question about biology, for example
"does what we know about map formation predict this mutant's phenotype?". It is separate from `AGENTS.md`, which is
about writing code. It applies in the same way whether a person or an AI agent runs the study.

## 1. Roles
- **The researcher** decides the question, which processes go into the model, which data are used for fitting and
  which are kept for testing, and which conclusions are drawn. The researcher approves every plan before it runs.
- **An agent** (AI or person helping) proposes, implements, runs and reports. An agent never decides on its own which
  data are held out, never changes a plan after seeing results, and never edits this protocol.

## 2. Before running anything
1. **The question**, in one or two sentences, and what result would answer it either way.
2. **Inventory of known processes.** A table of every process known to act in the system, each with its source (first
   author, year, journal), and whether the model includes it. Missing processes are listed with the reason. The
   researcher checks this table: an agent cannot be trusted to know every relevant process. (In the first
   retinocollicular study, the agent left out retinal waves and the strength of the target gradient at first; a
   checked inventory would have caught it.)
3. **Parameter provenance.** Every parameter is one of:
   - *measured*: value and source;
   - *derived*: computed from measured values, with the formula;
   - *assumed*: a choice, with the reason;
   - *fitted*: estimated in this study, from the fit set only.

   The toolbox's parameter profiles (`neurogenesis.profiles`: `measured`, `derived`, `assumed`, `free`) are the
   place for this.
4. **Data registry.** Every dataset with its source, licence and checksum (a manifest in `examples/datasets/`). Data
   under licences that do not allow copying (for example GPL into this MIT repository) are fetched, never committed;
   committed results hold model outputs only.
5. **Fit set and test set.** Which data or phenotypes may be used for fitting and model choice, and which are held
   out. The held-out data are not run, plotted or looked at until the test.
6. **Metrics and decision rules.** How agreement is measured (for example RMSE of termination zones, a collapse point)
   and how the fitted candidate is chosen, including ties.
7. **Seeds.** Separate seeds for fitting and for the test.
8. **Pilots.** Pilots may use only the fit set, on seeds that are not used later. Every pilot setting tried is listed
   in the plan, even the ones that failed.

The plan is committed **before** the first run it covers. Its commit time is the proof that it came first.

## 3. While running
- **Every run is logged:** command, commit, seeds, settings, output file. Runs that crash or are abandoned are logged
  too.
- **No peeking.** If a held-out result is seen by mistake, say so in the report, and treat the test as exploratory.
- **Changing the plan** after it is committed is allowed only as a new dated version, with the reason. Results
  already seen must be named in it.
- **One change at a time** when testing a mechanism, so that its effect can be attributed. But a study that aims to
  reproduce biology must, in the end, combine every known process in one model. Testing mechanisms one by one cannot
  show what they do together.

## 4. Reporting
- Report every outcome named in the plan: held, not held, or held only formally (met by the letter, not in substance).
- Keep negative results. A model that fails on a known phenotype is a finding; it may point to a missing process or an
  unmeasured parameter.
- Mark every result as **confirmatory** (planned before the data were seen) or **exploratory**.
- Say what is *in this simulation*. Do not claim biological fidelity beyond what is implemented and compared.
- Give the command that reproduces each table and figure.

## 5. Retrospective prediction (could an experiment have been predicted before it was done?)
To test whether a past experiment's result followed from what was known before it:
1. Choose the experiment and its publication date: the **cutoff**.
2. Use only parameters and data published **before the cutoff**. Use also only model structures published before it,
   or fixed in advance by the researcher without reference to the experiment.
3. Freeze the model, predict, then compare.
4. Report the hindsight risk honestly. The modeller already knows the result, so choices made after the cutoff can be
   biased. The strongest form is a **prospective** prediction, registered publicly before a lab runs the experiment.

The aim is to show, before an animal experiment, whether current knowledge already predicts its outcome, or whether a
parameter is truly missing and must be measured. That supports reducing and refining animal use; it does not claim to
replace experiments.

## 6. Extra rules for AI agents
- Read this protocol before a study, and follow the plan the researcher approved.
- Before building a model, write the inventory of known processes (section 2.2) and **ask the researcher to check
  it**.
- Propose the fit set and test set; the researcher decides.
- Never tune on held-out data, never rerun a held-out test with changed settings without a new approved plan, and
  never present an exploratory result as confirmatory.
- Report pilots and failures as fully as successes.
- When unsure whether something is allowed, stop and ask.

## 7. What the toolbox should enforce (not done yet)
Rules on paper can be skipped. These would make them part of the software:
- a **study file** that declares the question, parameter provenance, fit set, test set, metrics and seeds;
- fitting code that **refuses** to read data marked as held out;
- an automatic **run log** (commit, seeds, settings, output) for every run;
- a GUI panel for virtual experiments (choose a system, see which parameters are measured or assumed, apply a knockout,
  run and compare with data) built on the study file, so that experts can run studies without programming or an AI
  agent.

## Checklist before a study is reported
- [ ] Question, inventory, provenance, data registry, fit / test split, metrics and seeds committed before the runs.
- [ ] Inventory checked by the researcher.
- [ ] Pilots listed; no held-out data used before the test.
- [ ] Every planned outcome reported; confirmatory and exploratory marked.
- [ ] Reproducing commands given; data licences respected.
