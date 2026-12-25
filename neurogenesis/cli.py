"""Command Line Interface (CLI) for SNN Morphogenetic Network Generation & Simulation.

Usage:
  python -m neurogenesis generate --neurons 1000 --morphology column --out network.json
  python -m neurogenesis simulate --network network.json --ticks 1000 --raster raster.png
  python -m neurogenesis stats --network network.json
  python -m neurogenesis export-presets --out-dir presets/
  python -m neurogenesis generate --neurons 500 --weight-scale 0.2 --refractory 3 --out column_unsaturated.json
  python -m neurogenesis estimate --project project.json
  python -m neurogenesis fit --project project.json --targets targets.json --out genome.json
  python -m neurogenesis validate module.json
  python -m neurogenesis study check study.json
  python -m neurogenesis install module.json
  python -m neurogenesis data fetch <dataset_id> --target <dir>
  python -m neurogenesis profile check --all
  python -m neurogenesis profile show cell_cycle_clock
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .spiking.morphology import MorphogeneticEngine
from .spiking.network import SNNNetwork
from .spiking.reference import IntegerSNNSimulator


def cmd_generate(args: argparse.Namespace) -> None:
    print(f"Generating SNN population ({args.neurons} neurons, morphology: '{args.morphology}')...")

    if args.morphology == "column":
        net = MorphogeneticEngine.generate_cortical_column(
            num_neurons=args.neurons,
            radius=args.radius,
            height=args.height,
            exc_ratio=args.exc_ratio,
            pace_ratio=args.pace_ratio,
            conduction_velocity=args.conduction_velocity,
            seed=args.seed,
            weight_scale=args.weight_scale,
            inh_scale=args.inh_scale,
            refractory=args.refractory,
        )
    elif args.morphology == "layered":
        net = MorphogeneticEngine.generate_layered_network(
            num_neurons=args.neurons,
            num_layers=args.layers,
            conduction_velocity=args.conduction_velocity,
            seed=args.seed,
        )
    elif args.morphology == "microcircuit":
        net = MorphogeneticEngine.generate_microcircuit(
            num_neurons=args.neurons,
            conduction_velocity=args.conduction_velocity,
            seed=args.seed,
        )
    else:
        net = MorphogeneticEngine.generate_cortical_column(
            num_neurons=args.neurons,
            seed=args.seed,
        )

    out_path = Path(args.out)
    net.save_json(out_path)
    print(f"✓ Network successfully saved to {out_path.resolve()}")
    print(f"  Neurons: {net.num_neurons:,} | Synapses: {net.num_synapses:,}")


def cmd_simulate(args: argparse.Namespace) -> None:
    print(f"Loading network from {args.network}...")
    net = SNNNetwork.load_json(args.network)
    print(f"Simulating {net.num_neurons} neurons for {args.ticks} ticks (seed={args.seed})...")

    sim = IntegerSNNSimulator(net, seed=args.seed)
    res = sim.run(ticks=args.ticks)

    print(f"✓ Simulation Complete:")
    print(f"  Total spikes emitted: {res['total_spikes']:,}")
    print(f"  Mean population rate: {res['mean_population_hz']} Hz")

    if args.raster:
        raster_path = Path(args.raster)
        raster_path.parent.mkdir(parents=True, exist_ok=True)
        sim.plot_raster(str(raster_path))
        print(f"✓ Spike raster plot saved to {raster_path.resolve()}")


def cmd_stats(args: argparse.Namespace) -> None:
    net = SNNNetwork.load_json(args.network)
    stats = net.compute_statistics()
    print(f"\n--- SNN Topology & Biophysical Statistics: {net.morphology} ---")
    print(json.dumps(stats, indent=2))


def cmd_export_presets(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting standard presets to {out_dir.resolve()}...")

    # Preset 1: Cortical Column 1000
    col1000 = MorphogeneticEngine.generate_cortical_column(1000, seed=42)
    col1000.save_json(out_dir / "cortical_column_1000.json")

    # Preset 2: Microcircuit 100
    micro100 = MorphogeneticEngine.generate_microcircuit(100, seed=42)
    micro100.save_json(out_dir / "microcircuit_100.json")

    # Preset 3: Layered Sheets 600
    layered600 = MorphogeneticEngine.generate_layered_network(600, seed=42)
    layered600.save_json(out_dir / "layered_sheets_600.json")

    print(f"✓ Exported 3 presets to {out_dir.resolve()}")


def cmd_estimate(args: argparse.Namespace) -> None:
    """Memory and time of a simulation for each neuron model, on this machine (calibrates once per model and device);
    with --project, of a development schedule (per stage)."""
    if args.project:
        from .devcost import estimate_development, format_rows
        from .project.io import Project
        project = Project.load(args.project).to_dict()
        e = estimate_development(project, calibrated=not args.no_calibrate)
        print(format_rows(e))
        print(e["verdict"])
        if not e["fits"]:
            raise SystemExit(2)
        if not args.neurons:
            return
    if not args.neurons:
        raise SystemExit("estimate: give --neurons or --project")
    from .cost import estimate
    n = int(float(args.neurons))
    e = int(n * float(args.synapses_per_neuron))
    ticks = int(float(args.seconds) * 1000)
    models = args.model or ["lif_int", "two_compartment", "hh"]
    print(f"{n:,} neurons, {e:,} synapses, {args.seconds} simulated s ({ticks:,} ticks of 1 ms)")
    for m in models:
        r = estimate(m, n, e, ticks)
        print(f"  {m:16s} {r['verdict']}")

def cmd_ui_schema(args: argparse.Namespace) -> None:
    """Exports the UI schema."""
    from .project.ui_schema import export_ui_schema
    project = None
    if args.project:
        with open(args.project, "r") as f:
            project = json.load(f)
            
    doc = export_ui_schema(project=project, calibrated=args.calibrated)
    print(json.dumps(doc, indent=2))

def cmd_fit(args: argparse.Namespace) -> None:
    """Fits a Project's Fit params to targets (E2); writes the genome with the fitted values."""
    from .fitting import fit
    from .genome.io import from_json, to_json
    from .project.io import Project
    project = Project.load(args.project)
    targets = json.loads(Path(args.targets).read_text())
    targets = targets.get("targets", targets) if isinstance(targets, dict) else targets
    seeds = [int(s) for s in args.seeds.split(",")]
    r = fit(project.to_dict(), targets, seeds=seeds, genome=project.genome, iterations=args.iterations, seed=args.seed,
            log=lambda h: print(f"  iteration {h['iteration']:3d}  best loss {h['best']:.4g}"))
    for k, v in r.values.items():
        print(f"{k} = {v:.6g}")
    print(f"loss {r.loss:.4g}; metrics per seed: {r.metrics}")
    Path(args.out).write_text(json.dumps(to_json(r.genome), indent=1))
    print(f"✓ genome with fitted values saved to {Path(args.out).resolve()}")


def cmd_validate(args: argparse.Namespace) -> None:
    """Reruns the assays stored in a module (E4); exit status 1 if any fails."""
    from .modules.module import Module
    from .validation import validate_module
    module = Module.load(args.module)
    assays = None
    if args.assays:
        a = json.loads(Path(args.assays).read_text())
        assays = a.get("assays", a) if isinstance(a, dict) else a
    results = validate_module(module, assays)
    if not results:
        print(f"{module.name}: no assays (add them to validation['assays'])")
    for r in results:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['name']}: pass fraction {r['pass_fraction']:.2f}, values {r['values']}")
    if any(not r["ok"] for r in results):
        raise SystemExit(1)


def cmd_study(args: argparse.Namespace) -> None:
    """Checks and runs a study file (docs/tutorials/studies.md); exit status 1 when the plan or a rule stops it."""
    from .fitting import HeldOutError
    from .study import Study, StudyError, format_test
    progress = lambda h: print(f"  iteration {h['iteration']:3d}  best loss {h['best']:.4g}")
    try:
        study = Study.load(args.study)
        if args.study_command == "check":
            problems, notices = study.check()
            committed, why = study._committed()
            for x in problems:
                print(f"PROBLEM  {x}")
            for x in notices + ([] if committed else why):
                print(f"note     {x}")
            print(f"{'FAIL' if problems else 'ok'}: {study.plan.get('id')}, version {study.plan.get('version')}, "
                  f"{len(study.log())} runs so far")
            if problems:
                raise SystemExit(1)
        elif args.study_command == "log":
            for r in study.log():
                print(f"{r['run']:4d}  {r['time']}  {r['kind']:6s} v{r['version']}  {r['mode']:12s} {r['status']:11s} "
                      f"commit {(r['commit'] or '-')[:8]}  seeds {r['seeds']}  {json.dumps(r.get('result', r.get('error', '')))}")
        elif args.study_command == "test":
            print(format_test(study.test(exploratory=args.exploratory)))
        else:
            if args.study_command == "pilot":
                r = study.pilot([int(s) for s in args.seeds.split(",")], args.iterations, progress)
            else:
                r = study.fit(exploratory=args.exploratory, progress=progress)
            for k, v in r.values.items():
                print(f"{k} = {v:.6g}")
            print(f"loss {r.loss:.4g}; run {study.log()[-1]['run']} in {study.runs}")
    except (StudyError, HeldOutError) as exc:
        print(f"refused: {exc}")
        raise SystemExit(1)


def cmd_install(args: argparse.Namespace) -> None:
    from .modules.registry import install
    e = install(args.module, catalogue=args.catalogue, force=args.force)
    print(f"✓ installed {e['name']} {e['version']} (toolbox {e['toolbox']})")


def cmd_modules(args: argparse.Namespace) -> None:
    from .modules.registry import list_modules
    for e in list_modules(args.catalogue):
        print(f"{e['name']:24s} {e['version']:10s} toolbox {e['toolbox']:14s} {e.get('description', '')[:60]}")


def cmd_data(args: argparse.Namespace) -> None:
    """Dataset manifests (I1): info, fetch (prints size and license first; resumable, checksum-verified)."""
    from .data.catalogue import describe, fetch, load_manifest
    m = load_manifest(args.manifest or args.dataset)
    if args.data_command == "info":
        print(describe(m))
        return
    confirm = None
    if not args.yes:
        confirm = lambda text: input("Download? [y/N] ").strip().lower() in ("y", "yes")
    d = fetch(m, target=args.target, confirm=confirm)
    print(f"✓ {m['id']} in {d}")


def cmd_export(args: argparse.Namespace) -> None:
    """Write a network (JSON or NGB1) in another simulator's format, and print what was kept."""
    from .interop import NotSimpleError, export_network
    try:
        print(export_network(args.network, args.format, args.out))
    except NotSimpleError as e:
        raise SystemExit(f"not exported: {e}") from e


def cmd_import(args: argparse.Namespace) -> None:
    """Read a network written in another format and save it as network JSON."""
    from .interop import import_network
    net = import_network(args.format, args.path)
    net.save_json(args.out)
    print(f"✓ {net.num_neurons:,} neurons, {net.num_synapses:,} synapses -> {Path(args.out).resolve()}")


def cmd_profile(args: argparse.Namespace) -> None:
    from . import profiles

    if args.profile_command == "report":
        project = json.loads(Path(args.project).read_text(encoding="utf-8"))
        print(profiles.format_report(profiles.project_report(project)))
        return
    if args.profile_command == "show":
        prof = profiles.load_parameter_profile(args.profile)
        print(f"{prof.get('id')}: {prof.get('description', '')}")
        for key, e in prof.get("provenance", {}).items():
            where = ", ".join(str(e[k]) for k in ("species", "region", "age") if e.get(k))
            print(f"  {e.get('status', '?'):9s} {key}: {e.get('quantity', '')}" + (f" [{where}]" if where else ""))
        print("  " + ", ".join(f"{n} {k}" for k, n in profiles.provenance_counts([prof]).items()))
        return
    refs = [str(p) for d in profiles._search_dirs() for p in sorted(d.glob("*.json"))] if args.all else args.profiles
    if not refs:
        raise SystemExit("give profile ids or paths, or --all")
    failed = 0
    for ref in refs:
        problems = profiles.check_profile(ref)
        if args.online and not problems:
            problems = profiles.check_online(ref)
        print(f"{'ok  ' if not problems else 'FAIL'} {ref}")
        for msg in problems:
            print(f"     {msg}")
        failed += bool(problems)
    if failed:
        raise SystemExit(1)


def cmd_share(args: argparse.Namespace) -> None:
    """Validate an experiment, compute costs, and export a catalogue-ready neurogenesis-card/1 bundle."""
    from .data.catalogue import CARD_FORMAT, ORCID_REGEX, DOI_REGEX, validate_card, save_card
    from .project import schema
    from .stages.base import run_schedule
    from .cost import estimate

    # Validate ORCID
    orcid = str(args.orcid).strip() if args.orcid else ""
    if not orcid or not ORCID_REGEX.match(orcid):
        raise SystemExit(f"Invalid ORCID {orcid!r}: must match format 0000-0000-0000-0000")

    # Validate author
    author = str(args.author).strip() if args.author else ""
    if not author:
        raise SystemExit("Author name must be provided")

    # Validate DOI if provided
    doi = str(args.doi).strip() if args.doi else None
    if doi and not DOI_REGEX.match(doi):
        raise SystemExit(f"Invalid DOI {doi!r}: must match format 10.xxxx/...")

    # Load Project JSON
    proj_path = Path(args.project)
    if not proj_path.exists():
        raise SystemExit(f"Project file not found: {proj_path}")
    try:
        project_data = json.loads(proj_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"Failed to read project JSON: {e}")

    if project_data.get("version") != schema.SCHEMA_VERSION:
        project_data = schema.migrate(project_data, project_data.get("version", "1.0.0"), schema.SCHEMA_VERSION)
    schema.validate(project_data)

    # Load genome
    genome = dict(project_data.get("genome", {}))
    if args.genome:
        g_path = Path(args.genome)
        if g_path.exists():
            try:
                g_data = json.loads(g_path.read_text(encoding="utf-8"))
                if isinstance(g_data, dict):
                    if "genome" in g_data and isinstance(g_data["genome"], dict):
                        g_data = g_data["genome"]
                    elif "best_genome" in g_data and isinstance(g_data["best_genome"], dict):
                        g_data = g_data["best_genome"]
                    genome.update(g_data)
            except Exception as e:
                raise SystemExit(f"Failed to read genome file: {e}")
        else:
            try:
                g_data = json.loads(args.genome)
                if isinstance(g_data, dict):
                    genome.update(g_data)
            except Exception as e:
                raise SystemExit(f"Invalid genome argument: {e}")
    project_data["genome"] = genome

    # Load targets
    targets = []
    if args.targets:
        t_path = Path(args.targets)
        if t_path.exists():
            try:
                t_data = json.loads(t_path.read_text(encoding="utf-8"))
                targets = t_data.get("targets", t_data) if isinstance(t_data, dict) else t_data
            except Exception as e:
                raise SystemExit(f"Failed to read targets file: {e}")
        else:
            try:
                t_data = json.loads(args.targets)
                targets = t_data.get("targets", t_data) if isinstance(t_data, dict) else t_data
            except Exception as e:
                raise SystemExit(f"Invalid targets argument: {e}")
    elif "targets" in project_data:
        targets = project_data["targets"]

    if isinstance(targets, dict):
        targets = [targets]
    elif not isinstance(targets, list):
        targets = []

    # Run validation across held-out seeds [1000, 1001, 1002]
    seeds = [1000, 1001, 1002]
    val_scores = []
    sample_tissue = None
    from .data.targets import TARGETS
    for s in seeds:
        tissue = run_schedule(project_data, genome, seed=s)
        if sample_tissue is None:
            sample_tissue = tissue
        seed_record = {}
        for t in targets:
            metric_name = t.get("metric") or t.get("name")
            if metric_name in TARGETS:
                spec = TARGETS[metric_name]
                score = spec(tissue, t)
                seed_record[metric_name] = round(float(score), 4)
            else:
                seed_record[metric_name or "cells"] = float(len(tissue.alive))
        val_scores.append(seed_record)

    # Compute cost estimation
    n_neurons = max(1, len(sample_tissue.alive)) if sample_tissue else 100
    n_synapses = len(sample_tissue.connectivity.pre) if sample_tissue and sample_tissue.connectivity and sample_tissue.connectivity.pre is not None else 0
    model = project_data.get("neuron_model", "lif_int")
    cost_est = estimate(model, n_neurons, n_synapses, ticks=1000, calibrated=False)
    compute_cost = {
        "memory_bytes": int(cost_est["memory_bytes"]),
        "ops_per_tick": float(cost_est["ops_per_tick"]),
        "verdict": str(cost_est["verdict"]),
    }

    # Card ID
    card_id = args.name or project_data.get("metadata", {}).get("name") or proj_path.stem
    card_id = re.sub(r"[^a-zA-Z0-9_-]", "-", card_id).strip("-").lower() or "microcircuit"

    provenance = {
        "authors": [{"name": author, "orcid": orcid}],
    }
    if doi:
        provenance["doi"] = doi

    card = {
        "format": CARD_FORMAT,
        "id": card_id,
        "version": "1.0.0",
        "project": project_data,
        "genome": genome,
        "targets": targets,
        "compute_cost": compute_cost,
        "provenance": provenance,
        "validation": {
            "seeds": seeds,
            "scores": val_scores,
        },
    }

    validate_card(card)

    out_file = Path(args.out or f"{card_id}.card.json")
    save_card(card, out_file)
    try:
        print(f"✓ Circuit card {card_id} exported to {out_file.resolve()}")
    except UnicodeEncodeError:
        print(f"[OK] Circuit card {card_id} exported to {out_file.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m neurogenesis",
        description="3D Spiking Neural Network (SNN) Morphogenetic Engine & CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: generate
    p_gen = subparsers.add_parser("generate", help="Generate 3D SNN population via morphogenetic rules")
    p_gen.add_argument("--neurons", type=int, default=1000, help="Number of neurons (default: 1000)")
    p_gen.add_argument(
        "--morphology",
        choices=["column", "layered", "microcircuit"],
        default="column",
        help="Morphological architecture",
    )
    p_gen.add_argument("--exc-ratio", type=float, default=0.80, help="Excitatory neuron ratio (default: 0.80)")
    p_gen.add_argument("--pace-ratio", type=float, default=0.05, help="Pacemaker driver ratio (default: 0.05)")
    p_gen.add_argument("--radius", type=float, default=30.0, help="Column radius (default: 30.0)")
    p_gen.add_argument("--height", type=float, default=150.0, help="Column height (default: 150.0)")
    p_gen.add_argument("--layers", type=int, default=4, help="Number of layers if layered morphology (default: 4)")
    p_gen.add_argument("--conduction-velocity", type=float, default=4.0, help="Axonal conduction velocity")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed")
    p_gen.add_argument("--weight-scale", type=float, default=1.0, help="Scale of all base weights (column only; 0.2 = provisional unsaturated regime)")
    p_gen.add_argument("--inh-scale", type=float, default=1.0, help="Extra factor on inhibitory weights (column only)")
    p_gen.add_argument("--refractory", type=int, default=0, help="Absolute refractory period in ticks (column only; 3 = provisional regime)")
    p_gen.add_argument("--out", type=str, default="network.json", help="Output JSON path (default: network.json)")
    p_gen.set_defaults(func=cmd_generate)

    # Subcommand: simulate
    p_sim = subparsers.add_parser("simulate", help="Run integer-only headless SNN simulation")
    p_sim.add_argument("--network", type=str, required=True, help="Input network JSON file")
    p_sim.add_argument("--ticks", type=int, default=1000, help="Ticks to simulate (default: 1000)")
    p_sim.add_argument("--raster", type=str, default=None, help="Output PNG path for spike raster plot")
    p_sim.add_argument("--seed", type=int, default=12345, help="Simulation PRNG seed")
    p_sim.set_defaults(func=cmd_simulate)

    # Subcommand: stats
    p_stat = subparsers.add_parser("stats", help="Compute topology and degree statistics of a network")
    p_stat.add_argument("--network", type=str, required=True, help="Input network JSON file")
    p_stat.set_defaults(func=cmd_stats)

    # Subcommand: export-presets
    p_pre = subparsers.add_parser("export-presets", help="Export standard JSON network presets")
    p_pre.add_argument("--out-dir", type=str, default="presets", help="Output directory (default: presets)")
    p_pre.set_defaults(func=cmd_export_presets)

    # Subcommand: estimate
    p_est = subparsers.add_parser("estimate", help="Memory and time of a simulation per neuron model, before running it")
    p_est.add_argument("--neurons", help="number of neurons (e.g. 3e8)")
    p_est.add_argument("--project", help="Project JSON: estimate its development schedule, stage by stage")
    p_est.add_argument("--no-calibrate", action="store_true", help="do not run the development benchmark (time unknown until calibrated)")
    p_est.add_argument("--synapses-per-neuron", default="1000", help="mean number of synapses per neuron")
    p_est.add_argument("--seconds", default="1", help="simulated seconds")
    p_est.add_argument("--model", action="append", help="neuron model (repeatable; default: all)")
    p_est.set_defaults(func=cmd_estimate)

    p_fit = subparsers.add_parser("fit", help="Fit a Project's Fit params to data targets (CMA-ES)")
    p_fit.add_argument("--project", required=True, help="Project JSON")
    p_fit.add_argument("--targets", required=True, help="JSON list of targets (or {\"targets\": [...]})")
    p_fit.add_argument("--seeds", default="0,1,2", help="development seeds per evaluation (comma-separated)")
    p_fit.add_argument("--iterations", type=int, default=30)
    p_fit.add_argument("--seed", type=int, default=0, help="optimiser seed")
    p_fit.add_argument("--out", default="fitted_genome.json")
    p_fit.set_defaults(func=cmd_fit)

    p_val = subparsers.add_parser("validate", help="Rerun the validation assays of a module")
    p_val.add_argument("module", help="module JSON")
    p_val.add_argument("--assays", help="JSON list of assays to run instead of the module's own")
    p_val.set_defaults(func=cmd_validate)

    p_stu = subparsers.add_parser("study", help="Studies: check a plan, run its fit and its one held-out test, show the log")
    stu_sub = p_stu.add_subparsers(dest="study_command", required=True)
    for name, text in (("check", "Check the plan: provenance, fit and test sets, seeds, hashes"),
                       ("pilot", "Try the fit on seeds that are not used later"),
                       ("fit", "Fit to the fit set (the plan must be committed)"),
                       ("test", "Measure the held-out targets, once per version of the plan"),
                       ("log", "List the runs")):
        q = stu_sub.add_parser(name, help=text)
        q.add_argument("study", help="study JSON")
        if name == "pilot":
            q.add_argument("--seeds", required=True, help="development seeds (comma-separated)")
            q.add_argument("--iterations", type=int, help="default: as in the plan")
        if name in ("fit", "test"):
            q.add_argument("--exploratory", action="store_true", help="run without a committed plan; the result is marked")
        q.set_defaults(func=cmd_study)

    p_ins = subparsers.add_parser("install", help="Install a module into the local catalogue")
    p_ins.add_argument("module", help="module JSON")
    p_ins.add_argument("--catalogue", help="catalogue directory (default $NEUROGENESIS_MODULES or ~/.cache/neurogenesis/modules)")
    p_ins.add_argument("--force", action="store_true", help="replace an installed module of the same version")
    p_ins.set_defaults(func=cmd_install)

    p_mod = subparsers.add_parser("modules", help="List installed modules")
    p_mod.add_argument("--catalogue", help="catalogue directory")
    p_mod.set_defaults(func=cmd_modules)

    p_data = subparsers.add_parser("data", help="Connectome datasets: info and fetch (manifests in datasets/<id>.json)")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)
    for name, text in (("info", "show size, license and citation"), ("fetch", "download and verify a dataset")):
        q = data_sub.add_parser(name, help=text)
        q.add_argument("dataset", help="dataset id (or a manifest path)")
        q.add_argument("--manifest", help="manifest JSON (instead of looking the id up)")
        q.add_argument("--target", help="data directory (default $NEUROGENESIS_DATA or ~/.cache/neurogenesis/data)")
        q.add_argument("--yes", action="store_true", help="do not ask before downloading")
        q.set_defaults(func=cmd_data)

    # Subcommand: profile (parameter profiles with provenance)
    p_prof = subparsers.add_parser("profile", help="Parameter profiles: check provenance, show where values come from")
    prof_sub = p_prof.add_subparsers(dest="profile_command", required=True)
    q = prof_sub.add_parser("check", help="Check that every parameter has a status and a source")
    q.add_argument("profiles", nargs="*", help="profile ids or paths")
    q.add_argument("--all", action="store_true", help="every profile found (examples/profiles, ./profiles, $NEUROGENESIS_PROFILES)")
    q.add_argument("--online", action="store_true", help="also ask Crossref whether each DOI exists (needs the network)")
    q.set_defaults(func=cmd_profile)
    q = prof_sub.add_parser("report", help="What a project's parameters rest on (profiles in metadata.profiles, genes, Fit)")
    q.add_argument("project", help="project JSON")
    q.set_defaults(func=cmd_profile)
    q = prof_sub.add_parser("show", help="List the parameters of a profile with their status")
    q.add_argument("profile", help="profile id or path")
    q.set_defaults(func=cmd_profile)

    # Subcommand: ui-schema
    p_ui = subparsers.add_parser("ui-schema", help="Export UI schema for desktop apps")
    p_ui.add_argument("--project", type=str, default=None, help="Path to a project JSON file")
    p_ui.add_argument("--calibrated", action="store_true", help="Include real time estimates if calibrated")
    p_ui.set_defaults(func=cmd_ui_schema)

    # Subcommands: export / import (roadmap phase J)
    from .interop import formats
    p_exp = subparsers.add_parser("export", help="Write a simple spiking network in another simulator's format (e.g. SONATA)")
    p_exp.add_argument("network", help="network JSON or NGB1 file")
    p_exp.add_argument("--format", required=True, choices=formats())
    p_exp.add_argument("--out", required=True, help="output path (a directory for SONATA)")
    p_exp.set_defaults(func=cmd_export)
    p_imp = subparsers.add_parser("import", help="Read a network from another format into network JSON")
    p_imp.add_argument("path", help="input path (for SONATA: a directory with circuit_config.json, or the config)")
    p_imp.add_argument("--format", required=True, choices=formats())
    p_imp.add_argument("--out", default="network.json", help="output network JSON (default: network.json)")
    p_imp.set_defaults(func=cmd_import)

    # Subcommand: share (Track 3: collaborative catalogue cards)
    p_share = subparsers.add_parser("share", help="Validate experiment and export a catalogue-ready neurogenesis-card/1 bundle")
    p_share.add_argument("--project", required=True, help="Path to project JSON")
    p_share.add_argument("--genome", default=None, help="Path to genome JSON file or JSON string")
    p_share.add_argument("--targets", default=None, help="Path to targets JSON file or JSON string")
    p_share.add_argument("--orcid", required=True, help="Author ORCID (e.g. 0000-0002-1825-0097)")
    p_share.add_argument("--doi", default=None, help="Paper DOI (10.xxxx/...)")
    p_share.add_argument("--author", required=True, help="Author name")
    p_share.add_argument("--name", default=None, help="Circuit card ID (slug)")
    p_share.add_argument("--out", default=None, help="Output card JSON path (default: <name>.card.json)")
    p_share.set_defaults(func=cmd_share)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
