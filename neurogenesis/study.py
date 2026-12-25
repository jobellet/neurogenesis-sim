"""Studies: a plan in a file, held-out data that fitting code cannot read, and a log of every run.

A study uses a model to answer a question about data. `docs/RESEARCH_PROTOCOL.md` says how; this module holds the parts of
it that software can check. The plan is a JSON file (format `neurogenesis-study/1`)::

    {"format": "neurogenesis-study/1", "id": "...", "version": 1, "date": "2026-12-22",
     "question": "...", "decision": "which result answers it either way",
     "project": "project.json",                                          # a path next to the study, or the project itself
     "processes": [{"name", "source", "included": true | false, "reason"}],
     "parameters": {"<stage>.<param>": {"status", "quantity", "source", ...}},     # see `Study.check`
     "datasets": [{"id", "source", "licence", "path", "sha256", "held_out"}],
     "conditions": {"mutant": {"genome": {...}, "skip": ["stage"]}},     # `fitting.in_condition`
     "fit": {"targets": [...], "seeds": [0, 1, 2], "iterations": 30, "optimiser_seed": 0},
     "test": {"targets": [...] | {"file": "held_out.json", "sha256": "..."}, "seeds": [100, 101]},
     "pilots": [{"run": 1, "note": "..."}],
     "changes": [{"version": 2, "date", "reason", "results_seen"}]}

In Python::

    study = Study.load("study.json")
    study.pilot(seeds=[50], iterations=3)       # the fit set only, on seeds that are not used later
    study.fit()                                 # the fit set; the plan must be committed
    study.test()                                # the held-out set: once per version of the plan

What is refused (`StudyError`): any run of a plan with problems; a fit or a test whose plan is not committed (unless
`exploratory=True`, which the log and the result then say); a changed plan with the old version number; a second test of a
version, or a fit after its test. What is only noted: that nobody is named as having checked the inventory or approved the
plan. The software cannot know who looked at which data outside it.

Every run, also a failed one, leaves two lines in `<study>_runs/log.jsonl` (start and end: time, command, commit, plan
hash, versions, seeds, settings, outputs with their hashes) and its files in `<study>_runs/<number>/`. A run with a start
and no end was interrupted. Command line: `python -m neurogenesis study check | pilot | fit | test | log study.json`.
"""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .fitting import METRICS, FitResult, HeldOutError, evaluate, fit, in_condition
from .params import Const, Expr, Field, Fit, Gene, collect_fits, param_from_dict
from .profiles import _check_entry, load_parameter_profile

FORMAT = "neurogenesis-study/1"
_NOT_IDENTITY = {"value", "scale", "weight", "name", "gate", "held_out", "source", "note"}


class StudyError(RuntimeError):
    """The plan has problems, or the run would break one of its rules."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(folder: Path, *args: str) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _plain(x: Any) -> Any:
    """`x` with NumPy values as JSON values."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x.item() if isinstance(x, np.generic) else x


def _numbers(value: Any, path: str) -> Iterator[Tuple[str, bool]]:
    """(path, is it a Fit) of every number, gene, formula or Fit inside a project value; names and switches are skipped."""
    if isinstance(value, dict):
        param = param_from_dict(value)
        if isinstance(param, Const) and param.value is value:
            for k, v in value.items():
                yield from _numbers(v, f"{path}.{k}")
            return
        value = param
    if isinstance(value, Const):
        yield from _numbers(value.value, path)
    elif isinstance(value, Fit):
        yield path, True
    elif isinstance(value, (Gene, Expr)):
        yield path, False
    elif isinstance(value, (list, tuple, np.ndarray)):
        for i, v in enumerate(value):
            yield from _numbers(v, f"{path}[{i}]")
    elif not isinstance(value, (str, bool, Field, type(None))):
        yield path, False


def _covers(key: str, path: str) -> bool:
    return path == key or path.startswith((key + ".", key + "[")) or ("*" in key and fnmatch.fnmatchcase(path, key))


def _identity(target: Dict[str, Any]) -> str:
    """What a target measures, without the measured value: two targets with the same identity are the same data."""
    return json.dumps({k: v for k, v in _plain(target).items() if k not in _NOT_IDENTITY}, sort_keys=True)


def _label(target: Dict[str, Any]) -> str:
    name = str(target.get("name") or target.get("metric") or target.get("target"))
    return f"{name} ({target['condition']})" if target.get("condition") and not target.get("name") else name


class Study:
    """A study file with its project, held-out data and run log (module docstring)."""

    def __init__(self, plan: Dict[str, Any], path: Union[str, Path]):
        self.plan = plan
        self.path = Path(path).resolve()
        self.folder = self.path.parent
        self.runs = self.folder / f"{self.path.stem}_runs"
        self._testing = False

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Study":
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        if plan.get("format") != FORMAT:
            raise StudyError(f"{path}: format {plan.get('format')!r} is not {FORMAT!r}")
        return cls(plan, path)

    # -- the plan ------------------------------------------------------------------------------------------------------
    def project(self) -> Dict[str, Any]:
        ref = self.plan["project"]
        if isinstance(ref, dict):
            return copy.deepcopy(ref)
        from .project.io import Project
        return Project.load(self.folder / ref).to_dict()

    def genome(self) -> Dict[str, Any]:
        return self.project().get("genome", {}) or {}

    def _files(self) -> List[Path]:
        """The files that make the plan (the held-out file is part of it through its hash)."""
        out = [self.path]
        if isinstance(self.plan.get("project"), str):
            p = self.folder / self.plan["project"]
            out += [f for f in (p, p.with_suffix(".npz")) if f.exists()]
        return out

    def plan_hash(self) -> str:
        h = hashlib.sha256(json.dumps(self.plan, sort_keys=True).encode())
        for f in self._files()[1:]:
            h.update(f.read_bytes())
        return h.hexdigest()

    def data(self, dataset: str) -> Path:
        """The path of a declared dataset, its hash checked. A held-out one opens only during the test."""
        for d in self.plan.get("datasets", []):
            if d.get("id") == dataset:
                if d.get("held_out") and not self._testing:
                    raise HeldOutError(f"dataset {dataset!r} is held out: it opens only in the test of the study")
                p = self.folder / d["path"]
                if d.get("sha256") and _sha256(p) != d["sha256"]:
                    raise StudyError(f"dataset {dataset!r}: {p.name} is not the file that the plan declares (sha256 differs)")
                return p
        raise KeyError(f"the study declares no dataset {dataset!r}")

    def _held_out(self) -> List[Dict[str, Any]]:
        ref = self.plan["test"]["targets"]
        if isinstance(ref, dict):
            ref = json.loads((self.folder / ref["file"]).read_text(encoding="utf-8"))
            ref = ref.get("targets", ref) if isinstance(ref, dict) else ref
        return [dict(t, held_out=True) for t in ref]

    def check(self) -> Tuple[List[str], List[str]]:
        """(problems, notices). With a problem nothing runs; a notice is for the reader. The held-out file is compared with
        its hash and its targets are checked for names and for overlap with the fit set; no value of it is reported."""
        p, plan, errs, notes = self.plan, self.plan, [], []
        for key in ("id", "question", "decision", "project", "date"):
            if not p.get(key):
                errs.append(f"`{key}` is missing")
        if not (isinstance(p.get("version"), int) and p["version"] >= 1):
            errs.append("`version` must be a whole number, 1 for the first plan")
        errs += self._check_changes()
        for i, q in enumerate(p.get("processes", [])):
            who = f"processes[{i}] ({q.get('name', '?')})"
            if not q.get("name") or not isinstance(q.get("included"), bool):
                errs.append(f"{who}: needs `name` and `included` (true or false)")
            if not q.get("source"):
                errs.append(f"{who}: needs a `source`")
            if q.get("included") is False and not q.get("reason"):
                errs.append(f"{who}: is left out, so it needs a `reason`")
        if not p.get("processes"):
            errs.append("`processes` is missing: the inventory of the processes known to act in the system")
        for d in p.get("datasets", []):
            absent = [k for k in ("id", "source", "licence") if not d.get(k)]
            if d.get("path") and not d.get("sha256"):
                absent.append("sha256")
            if absent:
                errs.append(f"dataset {d.get('id', '?')!r}: missing {', '.join(absent)}")
            elif d.get("path") and (self.folder / d["path"]).exists() and _sha256(self.folder / d["path"]) != d["sha256"]:
                errs.append(f"dataset {d['id']!r}: {d['path']} does not have the declared sha256")
        project = None
        if p.get("project"):
            try:
                project = self.project()
            except (OSError, ValueError, KeyError) as exc:
                errs.append(f"`project` cannot be read: {exc}")
        if project is not None:
            errs += self._check_parameters(project)
            for name, c in p.get("conditions", {}).items():
                try:
                    in_condition(project, {}, c)
                except ValueError as exc:
                    errs.append(f"condition {name!r}: {exc}")
        errs += self._check_sets(plan, project)
        errs += self._check_pilots()
        if not p.get("inventory_checked_by"):
            notes.append("no `inventory_checked_by`: the researcher has to check the inventory of processes")
        if not p.get("approved_by"):
            notes.append("no `approved_by`: the researcher approves the plan before it runs")
        left_out = [q["name"] for q in p.get("processes", []) if q.get("included") is False and q.get("name")]
        if left_out:
            notes.append(f"processes left out: {', '.join(left_out)}")
        return errs, notes

    def _check_changes(self) -> List[str]:
        version, changes = self.plan.get("version"), self.plan.get("changes", [])
        if not isinstance(version, int):
            return []
        errs, have = [], {c.get("version"): c for c in changes}
        for v in range(2, version + 1):
            absent = [k for k in ("date", "reason", "results_seen") if not have.get(v, {}).get(k)]
            if absent:
                errs.append(f"version {v} of the plan needs an entry in `changes` with {', '.join(absent)} "
                            "(write \"none\" when no result was seen)")
        return errs

    def _check_parameters(self, project: Dict[str, Any]) -> List[str]:
        """Every number of the project has a provenance entry: a key is `<stage>.<param>` (or `geometry.`, `fields.`,
        `genome.` and the path), for a parameter, an element of it, or with `*` for several."""
        entries, errs = self.plan.get("parameters", {}), []
        paths = [x for i, c in enumerate(project.get("schedule", []))
                 for k, v in c.get("params", {}).items() for x in _numbers(v, f"{c.get('name', f'stage_{i}')}.{k}")]
        for section in ("geometry", "fields", "genome"):
            paths += list(_numbers(project.get(section) or {}, section))
        status = {}
        for key, e in entries.items():
            if isinstance(e, str) and e.startswith("profile:") and "#" in e:      # "profile:<id>#<key>"
                ref, _, item = e[len("profile:"):].partition("#")
                try:
                    e = load_parameter_profile(ref)["provenance"][item]
                except (KeyError, ValueError, FileNotFoundError) as exc:
                    errs.append(f"parameters[{key!r}]: {ref!r} has no provenance entry {item!r} ({type(exc).__name__})")
                    continue
            if isinstance(e, dict) and e.get("status") == "fitted":
                if not e.get("quantity"):
                    errs.append(f"parameters[{key!r}]: `quantity` (what the number is) is required")
            else:
                errs += [x.replace("provenance[", "parameters[", 1) for x in _check_entry(key, e)]
            status[key] = e.get("status") if isinstance(e, dict) else None
            if not any(_covers(key, path) for path, _ in paths):
                errs.append(f"parameters[{key!r}]: the project has no such number")
        absent, wrong = [], []
        for path, is_fit in paths:
            keys = [k for k in status if _covers(k, path)]
            # the most specific entry counts: without a wildcard first, then the longest
            best = status[max(keys, key=lambda k: ("*" not in k, len(k)))] if keys else None
            if not keys:
                absent.append(path.split("[")[0])
            elif (best == "fitted") != is_fit:
                wrong.append(f"{path} is {'a Fit param but its entry says ' + repr(best) if is_fit else 'called fitted but is not a Fit param'}")
        errs += [f"parameter {x}: no entry in `parameters`" for x in dict.fromkeys(absent)]
        return errs + [f"parameter {x}" for x in dict.fromkeys(wrong)]

    def _check_sets(self, plan: Dict[str, Any], project: Optional[Dict[str, Any]]) -> List[str]:
        errs, sets, conditions = [], {}, set(plan.get("conditions", {}))
        for part in ("fit", "test"):
            spec = plan.get(part)
            if not isinstance(spec, dict) or not spec.get("seeds") or not spec.get("targets"):
                errs.append(f"`{part}` needs `targets` and `seeds`")
                continue
            targets = spec["targets"]
            if part == "test" and isinstance(targets, dict):
                f = self.folder / str(targets.get("file"))
                if not f.is_file():
                    errs.append(f"held-out file {targets.get('file')!r} not found")
                    continue
                if _sha256(f) != targets.get("sha256"):
                    errs.append(f"held-out file {f.name}: the plan says sha256 {targets.get('sha256')!r}, the file has "
                                f"{_sha256(f)}")
                    continue
            targets = self._held_out() if part == "test" else targets
            for t in targets:
                name = t.get("metric") or t.get("target")
                from .data.targets import TARGETS
                if name not in METRICS and name not in TARGETS:
                    errs.append(f"{part} target {_label(t)!r}: unknown metric {name!r}")
                if t.get("condition") is not None and t["condition"] not in conditions:
                    errs.append(f"{part} target {_label(t)!r}: the study defines no condition {t['condition']!r}")
                if "value" not in t:
                    errs.append(f"{part} target {_label(t)!r}: needs a `value`")
                if part == "fit" and t.get("held_out"):
                    errs.append(f"fit target {_label(t)!r} is marked as held out")
                if part == "test" and "scale" not in t and "gate" not in t:
                    errs.append(f"test target {_label(t)!r}: needs a `scale` (tolerance) or a `gate` that decides whether it holds")
            sets[part] = targets
        if len(sets) == 2:
            fitted = {_identity(t) for t in sets["fit"]}
            errs += [f"test target {_label(t)!r} is also a fit target" for t in sets["test"] if _identity(t) in fitted]
            both = set(plan["fit"]["seeds"]) & set(plan["test"]["seeds"])
            if both:
                errs.append(f"seeds used for the fit and for the test: {sorted(both)}")
        return errs

    def _check_pilots(self) -> List[str]:
        errs, listed = [], {q.get("run") for q in self.plan.get("pilots", [])}
        later = set((self.plan.get("fit") or {}).get("seeds", [])) | set((self.plan.get("test") or {}).get("seeds", []))
        for r in self.log():
            if r["kind"] == "pilot":
                if r["run"] not in listed:
                    errs.append(f"pilot run {r['run']} is not listed in `pilots` (every setting that was tried is listed)")
                if set(r["seeds"]) & later:
                    errs.append(f"pilot run {r['run']} used seeds of the fit or the test: {sorted(set(r['seeds']) & later)}")
        return errs

    # -- the log -------------------------------------------------------------------------------------------------------
    def log(self) -> List[Dict[str, Any]]:
        """One dict per run: its start line with `status` ("finished", "failed" or "interrupted") and its end line."""
        f = self.runs / "log.jsonl"
        out: Dict[int, Dict[str, Any]] = {}
        for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
            e = json.loads(line)
            if e["event"] == "started":
                out[e["run"]] = dict(e, status="interrupted")
            else:
                out[e["run"]].update({k: v for k, v in e.items() if k not in ("run", "event", "time")},
                                     status=e["event"], ended=e["time"])
        return [out[k] for k in sorted(out)]

    def _write(self, line: Dict[str, Any]) -> None:
        with open(self.runs / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(_plain(line)) + "\n")

    def _committed(self) -> Tuple[bool, List[str]]:
        """Is the plan committed as it is now? With the reasons why not."""
        if _git(self.folder, "rev-parse", "HEAD") is None:
            return False, ["the study is not in a git repository with a commit"]
        why = []
        for f in self._files():
            if _git(self.folder, "ls-files", "--error-unmatch", str(f)) is None:
                why.append(f"{f.name} is not committed")
            elif _git(self.folder, "status", "--porcelain", "--", str(f)):
                why.append(f"{f.name} has changes that are not committed")
        return not why, why

    @contextmanager
    def run(self, kind: str, seeds: Sequence[int] = (), settings: Optional[Dict[str, Any]] = None,
            exploratory: Sequence[str] = ()):
        """Logs a run of any code: `with study.run("pilot", seeds=[50], settings={...}) as r:` gives r["folder"] for the
        output files and r["result"] (a dict) for the numbers. An exception is logged as a failure and raised again."""
        self.runs.mkdir(exist_ok=True)
        n = 1 + max([r["run"] for r in self.log()] + [int(d.name) for d in self.runs.iterdir() if d.name.isdigit()] + [0])
        while True:                                            # the folder claims the number, also between processes
            try:
                (self.runs / f"{n:04d}").mkdir()
                break
            except FileExistsError:
                n += 1
        from . import __version__
        package = Path(__file__).resolve().parent
        inside = str(self.folder) + "/"
        self._write(dict(run=n, event="started", time=_now(), kind=kind, study=self.plan.get("id"),
                         version=self.plan.get("version"), plan=self.plan_hash(),
                         mode="exploratory" if exploratory else "confirmatory" if kind in ("fit", "test") else kind,
                         why=list(exploratory),
                         command=[Path(sys.argv[0]).name] + [a.replace(inside, "") for a in sys.argv[1:]],
                         commit=_git(self.folder, "rev-parse", "HEAD"),
                         plan_committed=_git(self.folder, "log", "-1", "--format=%cI", "--", str(self.path)) or None,
                         toolbox=dict(version=__version__, commit=_git(package, "rev-parse", "HEAD"),
                                      clean=_git(package, "status", "--porcelain", "--untracked-files=no", "--", str(package)) == ""),
                         python=platform.python_version(), numpy=np.__version__, seeds=[int(s) for s in seeds],
                         settings=settings or {}))
        handle, t0 = dict(run=n, folder=self.runs / f"{n:04d}", result={}), time.perf_counter()
        try:
            yield handle
        except BaseException as exc:
            self._write(dict(run=n, event="failed", time=_now(), seconds=round(time.perf_counter() - t0, 3),
                             error=f"{type(exc).__name__}: {exc}"))
            raise
        files = {f.relative_to(self.runs).as_posix(): _sha256(f) for f in sorted(handle["folder"].rglob("*")) if f.is_file()}
        self._write(dict(run=n, event="finished", time=_now(), seconds=round(time.perf_counter() - t0, 3), outputs=files,
                         result=handle["result"]))

    # -- pilot, fit, test ----------------------------------------------------------------------------------------------
    def _allowed(self, kind: str, exploratory: bool) -> List[str]:
        """The reasons why a run counts as exploratory; raises `StudyError` when it may not run."""
        problems, _ = self.check()
        if kind == "pilot":                                    # a pilot comes before its own entry in the plan
            problems = [p for p in problems if not p.startswith("pilot run")]
        if problems:
            raise StudyError("the plan has problems:\n  " + "\n  ".join(problems))
        if kind == "pilot":
            return []
        version, runs = self.plan["version"], [r for r in self.log() if r["kind"] in ("fit", "test")]
        if any(r["version"] == version and r["plan"] != self.plan_hash() for r in runs):
            raise StudyError(f"the plan changed after a run of version {version}: give it a new version and an entry in "
                             "`changes` (date, reason, results already seen)")
        if any(r["version"] > version for r in runs):
            raise StudyError(f"a later version than {version} has run already")
        tests = [r for r in runs if r["kind"] == "test"]
        if any(r["version"] == version for r in tests):
            raise StudyError(f"version {version} of the plan has been tested (run {tests[-1]['run']}): "
                             "a new fit or test needs a new version of the plan")
        committed, why = self._committed()
        if not committed and not exploratory:
            raise StudyError("the plan must be committed before it runs (its commit time shows that it came first): "
                             + "; ".join(why) + ". Commit it, or run as exploratory")
        if exploratory and committed:
            why = ["run as exploratory"]
        if tests:
            why.append(f"the held-out set was tested before (run {tests[0]['run']}, version {tests[0]['version']})")
        return why

    def _fit(self, kind: str, seeds, iterations, exploratory, progress) -> FitResult:
        from .genome.io import to_json
        spec = self.plan["fit"]
        settings = dict(iterations=int(iterations or spec.get("iterations", 30)),
                        optimiser_seed=int(spec.get("optimiser_seed", 0)))
        with self.run(kind, seeds, settings, exploratory) as r:
            res = fit(self.project(), spec["targets"], seeds=[int(s) for s in seeds], genome=self.genome(),
                      iterations=settings["iterations"], seed=settings["optimiser_seed"], log=progress,
                      conditions=self.plan.get("conditions"))
            (r["folder"] / "genome.json").write_text(json.dumps(to_json(res.genome), indent=1))
            r["result"].update(values=res.values, loss=res.loss, metrics=res.metrics)
        return res

    def pilot(self, seeds: Sequence[int], iterations: Optional[int] = None, progress=None) -> FitResult:
        """A trial of the fit on other seeds than those of the plan. List it in `pilots` before the fit."""
        later = set(self.plan["fit"]["seeds"]) | set(self.plan["test"]["seeds"])
        if set(seeds) & later:
            raise StudyError(f"pilots use seeds that are not used later; these are in the plan: {sorted(set(seeds) & later)}")
        return self._fit("pilot", seeds, iterations, self._allowed("pilot", False), progress)

    def fit(self, exploratory: bool = False, progress=None) -> FitResult:
        """Fits the project to the fit set with the seeds and settings of the plan."""
        return self._fit("fit", self.plan["fit"]["seeds"], None, self._allowed("fit", exploratory), progress)

    def test(self, exploratory: bool = False) -> Dict[str, Any]:
        """Measures the held-out targets once, on the test seeds, with the genome of the last fit of this version (or the
        project's own genome when it has no Fit param). An outcome holds when the mean over the seeds is within `scale` of
        `value`, or inside the `gate` ({"min", "max"}) when the target has one."""
        from .genome.io import from_json
        why = self._allowed("test", exploratory)
        genome, used = self.genome(), None
        if collect_fits(self.project()):
            fits = [r for r in self.log() if r["kind"] == "fit" and r["status"] == "finished" and r["version"] == self.plan["version"]]
            if not fits:
                raise StudyError(f"version {self.plan['version']} has no finished fit to test")
            used = fits[-1]
            f = self.runs / f"{used['run']:04d}" / "genome.json"
            if _sha256(f) != used["outputs"][f.relative_to(self.runs).as_posix()]:
                raise StudyError(f"the genome of run {used['run']} was changed after the fit")
            genome = from_json(json.loads(f.read_text()))
            if used["mode"] == "exploratory":
                why = why + [f"the fit (run {used['run']}) was exploratory"]
        seeds = [int(s) for s in self.plan["test"]["seeds"]]
        with self.run("test", seeds, dict(fit=used and used["run"]), why) as r:
            self._testing = True
            try:
                targets = self._held_out()
                loss, values = evaluate(self.project(), genome, targets, seeds, self.plan.get("conditions"))
            finally:
                self._testing = False
            outcomes = []
            for t, v in zip(targets, np.asarray(values, float).T):
                mean, gate = float(v.mean()), t.get("gate")
                low, high = (gate.get("min", -np.inf), gate.get("max", np.inf)) if gate else \
                    (float(t["value"]) - float(t["scale"]), float(t["value"]) + float(t["scale"]))
                outcomes.append(dict(name=_label(t), value=t["value"], predicted=mean, sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                     per_seed=v.tolist(), holds=bool(low <= mean <= high)))
            out = dict(study=self.plan["id"], version=self.plan["version"], question=self.plan["question"],
                       mode="exploratory" if why else "confirmatory", why=why, fit=used and used["run"], seeds=seeds, loss=loss,
                       outcomes=outcomes)
            (r["folder"] / "result.json").write_text(json.dumps(_plain(out), indent=1))
            r["result"].update(loss=loss, holds={o["name"]: o["holds"] for o in outcomes})
        return out


def format_test(result: Dict[str, Any]) -> str:
    """The result of `Study.test` as text, every outcome named, with its mark confirmatory or exploratory."""
    lines = [f"{result['study']}, version {result['version']}: {result['mode']}"
             + (f" ({'; '.join(result['why'])})" if result["why"] else ""), f"question: {result['question']}"]
    for o in result["outcomes"]:
        sd = "" if o["sd"] is None else f" ± {o['sd']:.3g} (SD over {len(o['per_seed'])} seeds)"
        lines.append(f"  {'held    ' if o['holds'] else 'NOT HELD'}  {o['name']}: model {o['predicted']:.4g}{sd}, data {o['value']:.4g}")
    return "\n".join(lines)
