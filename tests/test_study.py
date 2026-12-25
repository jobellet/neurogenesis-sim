"""Studies (`neurogenesis.study`): the plan is checked, held-out data are refused to the fit, every run is logged."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import neurogenesis.study as ST
from neurogenesis.fitting import HeldOutError, evaluate, fit, in_condition, jacobian
from neurogenesis.study import Study, StudyError, format_test

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "studies" / "division_rounds"


def _git(folder, *args):
    subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                   check=True, capture_output=True)


@pytest.fixture
def study(tmp_path):
    """The example study in its own git repository, with a shorter fit, not committed yet."""
    for f in ("study.json", "project.json", "held_out.json"):
        shutil.copy(EXAMPLE / f, tmp_path / f)
    _git(tmp_path, "init", "-q")
    return _edit(tmp_path, lambda p: p["fit"].update(iterations=4, seeds=[0, 1]) or p["test"].update(seeds=[100, 101]))


def _edit(folder, change, commit=False):
    p = json.loads((folder / "study.json").read_text())
    change(p)
    (folder / "study.json").write_text(json.dumps(p, indent=1))
    if commit:
        _commit(folder)
    return Study.load(folder / "study.json")


def _commit(folder):
    _git(folder, "add", "study.json", "project.json", "held_out.json")
    _git(folder, "commit", "-qm", "plan")


def _new_version(p, seen="run 2: both outcomes missed"):
    p["version"] = 2
    p["changes"] = [{"version": 2, "date": "2026-12-23", "reason": "more seeds", "results_seen": seen}]
    p["fit"]["seeds"] = [0, 1, 2]


def _problems(study, change):
    return " | ".join(_edit(study.folder, change).check()[0])


def test_example_plan_is_complete_and_its_data_reproduce():
    problems, notices = Study.load(EXAMPLE / "study.json").check()
    assert problems == [] and any("approved_by" in n for n in notices) and any("cell death" in n for n in notices)
    sys.path.insert(0, str(EXAMPLE))
    try:
        import make_data
    finally:
        sys.path.remove(str(EXAMPLE))
    counts = make_data.measure()
    plan = json.loads((EXAMPLE / "study.json").read_text())
    held = json.loads((EXAMPLE / "held_out.json").read_text())["targets"]
    assert counts[None] == plan["fit"]["targets"][0]["value"]
    assert [counts[t["condition"]] for t in held] == [t["value"] for t in held]


def test_fit_then_one_test_then_only_a_new_version(study):
    with pytest.raises(StudyError, match="not in a git repository|not committed"):
        study.fit()
    assert study.log() == []                                              # a refused run is not a run
    _commit(study.folder)
    r = study.fit()
    assert 0.3 < r.values["p_divide"] < 0.6
    out = study.test()
    assert out["mode"] == "confirmatory" and out["fit"] == 1
    assert {o["name"]: o["holds"] for o in out["outcomes"]} == {"cells, first round only": False,
                                                                "cells, second round only": False}
    assert "NOT HELD" in format_test(out) and "confirmatory" in format_test(out)
    for again in (study.test, study.fit):
        with pytest.raises(StudyError, match="new version"):
            again()
    with pytest.raises(StudyError, match="new version"):                  # not even as exploratory
        study.test(exploratory=True)
    changed = _edit(study.folder, lambda p: p["fit"].update(iterations=5), commit=True)
    with pytest.raises(StudyError, match="the plan changed"):
        changed.fit()
    second = _edit(study.folder, _new_version, commit=True)
    second.fit()
    out = second.test()
    assert out["mode"] == "exploratory" and "tested before (run 2" in out["why"][0]


def test_log_has_what_a_reader_needs(study):
    _commit(study.folder)
    study.fit()
    study.test()
    fit_run, test_run = study.log()
    head = subprocess.run(["git", "-C", str(study.folder), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert (fit_run["kind"], fit_run["status"], fit_run["mode"]) == ("fit", "finished", "confirmatory")
    assert fit_run["commit"] == head and fit_run["plan_committed"] and fit_run["plan"] == study.plan_hash()
    assert fit_run["seeds"] == [0, 1] and fit_run["settings"] == {"iterations": 4, "optimiser_seed": 0}
    assert set(fit_run["toolbox"]) == {"version", "commit", "clean"}
    assert test_run["settings"] == {"fit": 1} and list(test_run["outputs"]) == ["0002/result.json"]
    f = study.runs / "0001" / "genome.json"
    assert fit_run["outputs"]["0001/genome.json"] == ST._sha256(f)


def test_a_changed_genome_is_not_tested(study):
    _commit(study.folder)
    study.fit()
    f = study.runs / "0001" / "genome.json"
    f.write_text(f.read_text().replace("0.", "0.9", 1))
    with pytest.raises(StudyError, match="changed after the fit"):
        study.test()


def test_failed_and_interrupted_runs_stay_in_the_log(study):
    with pytest.raises(ZeroDivisionError):
        with study.run("analysis", seeds=[7], settings={"a": 1}):
            1 / 0
    with study.run("analysis") as r:
        (r["folder"] / "x.txt").write_text("x")
        r["result"]["n"] = 3
    study._write(dict(study.log()[0], run=3, event="started"))            # a start without an end
    status = [(r["run"], r["status"]) for r in study.log()]
    assert status == [(1, "failed"), (2, "finished"), (3, "interrupted")]
    assert "ZeroDivisionError" in study.log()[0]["error"] and study.log()[1]["result"] == {"n": 3}


def test_pilots_use_other_seeds_and_are_listed(study):
    with pytest.raises(StudyError, match="not used later"):
        study.pilot([0])
    study.pilot([50], iterations=1)                                       # before the plan is committed
    assert study.log()[0]["mode"] == "pilot"
    assert "pilot run 1 is not listed" in " ".join(study.check()[0])
    listed = _edit(study.folder, lambda p: p["pilots"].append({"run": 1, "note": "one iteration"}), commit=True)
    assert listed.check()[0] == [] and listed.fit().values
    reused = _problems(study, lambda p: p["fit"].update(seeds=[50, 51]))
    assert "used seeds of the fit or the test: [50]" in reused


def test_exploratory_runs_are_marked(study):
    study.fit(exploratory=True)
    out = study.test(exploratory=True)
    assert out["mode"] == "exploratory" and any("the fit (run 1) was exploratory" in w for w in out["why"])
    assert [r["mode"] for r in study.log()] == ["exploratory", "exploratory"]


def test_fitting_refuses_held_out_targets_and_data(study):
    project, held = study.project(), study._held_out()
    for f in (lambda: fit(project, held), lambda: jacobian(project, held)):
        with pytest.raises(HeldOutError, match="first round only"):
            f()
    (study.folder / "mutant.csv").write_text("1,2\n")
    digest = ST._sha256(study.folder / "mutant.csv")
    row = dict(id="mutant", source="s", licence="CC0", path="mutant.csv", sha256=digest)
    with_data = _edit(study.folder, lambda p: p["datasets"].append(dict(row, held_out=True)))
    assert with_data.check()[0] == []
    with pytest.raises(HeldOutError, match="mutant"):
        with_data.data("mutant")
    open_data = _edit(study.folder, lambda p: p["datasets"][-1].pop("held_out"))
    assert open_data.data("mutant").read_text() == "1,2\n"
    (study.folder / "mutant.csv").write_text("1,3\n")
    with pytest.raises(StudyError, match="sha256"):
        open_data.data("mutant")
    assert "declared sha256" in " ".join(open_data.check()[0])


@pytest.mark.parametrize("change,message", [
    (lambda p: p.pop("question"), "`question` is missing"),
    (lambda p: p["parameters"].pop("progenitors.N"), "parameter progenitors.N: no entry"),
    (lambda p: p["parameters"]["progenitors.N"].update(status="fitted"), "progenitors.N is called fitted"),
    (lambda p: p["parameters"].update({"round1.prob": {"status": "assumed", "quantity": "q", "note": "n"}}),
     "round1.prob is a Fit param but its entry says 'assumed'"),
    (lambda p: p["parameters"]["progenitors.N"].update(status="measured"), "needs at least one `source`"),
    (lambda p: p["parameters"].update({"death.rate": {"status": "assumed", "quantity": "q", "note": "n"}}), "no such number"),
    (lambda p: p["test"].update(seeds=[1, 100]), "seeds used for the fit and for the test: [1]"),
    (lambda p: p["test"].update(targets=[dict(p["fit"]["targets"][0], value=3)]), "is also a fit target"),
    (lambda p: p["test"]["targets"].update(sha256="0" * 64), "held-out file held_out.json: the plan says"),
    (lambda p: p["conditions"].pop("first_round_only"), "no condition 'first_round_only'"),
    (lambda p: p["conditions"]["first_round_only"].update(skip=["round9"]), "stages that the schedule does not have"),
    (lambda p: p["processes"][1].pop("reason"), "is left out, so it needs a `reason`"),
    (lambda p: p["datasets"][0].pop("licence"), "missing licence"),
    (lambda p: p["fit"]["targets"][0].update(metric="cells"), "unknown metric 'cells'"),
    (lambda p: p.update(version=2), "version 2 of the plan needs an entry in `changes`"),
])
def test_check_names_each_problem(study, change, message):
    assert message in _problems(study, change)
    with pytest.raises(StudyError, match="the plan has problems"):
        Study.load(study.path).fit(exploratory=True)


def test_check_reports_no_held_out_value(study):
    text = " ".join(sum(_edit(study.folder, lambda p: p["conditions"].clear()).check(), []))
    held = json.loads((study.folder / "held_out.json").read_text())["targets"]
    assert "first_round_only" in text and not any(str(t["value"]) in text for t in held)


def test_provenance_can_come_from_a_profile(study):
    ref = "profile:cell_cycle_clock#"
    from neurogenesis.profiles import load_parameter_profile
    key = next(k for k, e in load_parameter_profile("cell_cycle_clock")["provenance"].items() if e["status"] == "measured")
    assert _problems(study, lambda p: p["parameters"].update({"progenitors.N": ref + key})) == ""
    assert "no provenance entry 'nothing'" in _problems(study, lambda p: p["parameters"].update({"progenitors.N": ref + "nothing"}))


def test_conditions_change_the_genome_or_leave_out_stages(study):
    project = study.project()
    p, g = in_condition(project, {"a": {"b": 1, "c": 2}}, {"genome": {"a": {"b": 5}}, "skip": ["round1"]})
    assert g == {"a": {"b": 5, "c": 2}} and [s["name"] for s in p["schedule"]] == ["progenitors", "round2"]
    assert len(project["schedule"]) == 3
    with pytest.raises(ValueError, match="unknown entries"):
        in_condition(project, {}, {"knockout": ["x"]})
    count = {"metric": "cell_count", "value": 100}
    both = {"none": {"skip": ["round1", "round2"]}, "certain": {"genome": {"__fit__": {"p_divide": 1.0}}}}
    _, v = evaluate(project, {}, [dict(count, condition="certain"), count, dict(count, condition="none")], [0, 1], both)
    plain = evaluate(project, {}, [count], [0, 1])[1]
    assert [r[0] for r in v] == [400, 400] and [r[2] for r in v] == [100, 100] and [[r[1]] for r in v] == plain
    with pytest.raises(ValueError, match="not defined"):
        evaluate(project, {}, [dict(count, condition="x")], [0])


def test_command_line(study):
    def cli(*args):
        return subprocess.run([sys.executable, "-m", "neurogenesis", "study", *args], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1])
    path = str(study.path)
    _commit(study.folder)
    steps = [cli("check", path), cli("fit", path), cli("test", path), cli("test", path), cli("log", path)]
    assert [s.returncode for s in steps] == [0, 0, 0, 1, 0], [s.stdout + s.stderr for s in steps]
    assert "ok: division_rounds" in steps[0].stdout and "p_divide = " in steps[1].stdout
    assert "NOT HELD" in steps[2].stdout and "refused" in steps[3].stdout
    assert steps[4].stdout.count("confirmatory") == 2
    assert study.log()[0]["command"][1:] == ["study", "fit", "study.json"]            # no path outside the study
