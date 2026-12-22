mod clock;
mod dendrite;
mod dev;
mod expr;
mod ga;
mod genome;
mod jsmath;
mod lif;
mod morpho;
mod ow;
mod ow2;
mod params;
mod probe;
mod rng;
mod snapshot;
mod tissue;
mod world;
use clap::{Parser, Subcommand};
use genome::{default_founders, extract_founders_from_html, FoundersFile};
use params::{default_species, Params, DT};
use snapshot::{load_snapshot, resolve_resume_path, snapshot_to_world, SnapshotManager};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use world::World;
const VIEWER_HTML: &str = include_str!("../assets/viewer.html");
#[derive(Parser)]
#[command(name = "whisker-orchard", about = "High-speed Rust clone of Whisker Orchard with snapshot timeline & HTML viewer")]
struct Cli {
#[command(subcommand)]
cmd: Command,
}
#[derive(Subcommand)]
enum Command {
/// Run or resume a Whisker Orchard simulation
Run {
/// Random seed for a new world
#[arg(long, default_value_t = 7)]
seed: u32,
/// Simulation seconds to run (omit to run until Ctrl+C)
#[arg(long)]
duration: Option<f64>,
/// Exact number of 1/30s ticks to run (overrides --duration)
#[arg(long)]
ticks: Option<u64>,
/// Output directory for snapshots, manifest.json, and viewer.html
#[arg(long, default_value = "./run_out")]
out: PathBuf,
/// Number of roughly evenly spaced snapshots to maintain from start to latest time
#[arg(long, default_value_t = 10)]
snapshots: usize,
/// Initial / minimum snapshot spacing in simulation seconds (for unbounded runs)
#[arg(long, default_value_t = 10.0)]
min_snapshot_interval: f64,
/// Resume from "latest" (in --out) or path to any snapshot JSON file
#[arg(long)]
resume: Option<String>,
/// Path to a custom founders JSON file
#[arg(long)]
founders: Option<PathBuf>,
/// Extract exact BUILTIN_FOUNDERS directly from Whisker Orchard.html
#[arg(long)]
from_html: Option<PathBuf>,
/// Start from the designed developmental programs (before any evolution) instead of the built-in founders
#[arg(long)]
designed: bool,
/// Path to a JSON file overriding simulation parameters (P)
#[arg(long)]
params: Option<PathBuf>,
/// Number of rayon worker threads (default: all CPU cores)
#[arg(long)]
threads: Option<usize>,
/// Print status to stderr every N real seconds
#[arg(long, default_value_t = 5.0)]
report_every: f64,
/// Write every meal from a tree to this JSONL file (one line per meal: t, agent, lineage, species, toxic, toxic species
/// of the rotating rule). Logging only: nothing that is computed changes
#[arg(long)]
meal_log: Option<PathBuf>,
/// Do not copy viewer.html into the output directory
#[arg(long)]
no_viewer: bool,
},
/// Grow brains from founder genomes and print one JSON line per brain (for comparison with the HTML version)
Devtest {
/// Founders JSON file (default: built-in founders)
#[arg(long)]
founders: Option<PathBuf>,
/// Development seeds 1..=N
#[arg(long, default_value_t = 5)]
seeds: u32,
/// batch rq4: also write each brain's cells (region, role, io, sign, labels) and synapses (pre, post, weight, plastic)
/// as JSON lines to this file (analysis only)
#[arg(long)]
dump: Option<PathBuf>,
},
/// Viability of offspring: N mutated copies of each founder genome, and N crosses of each pair of genomes of the same diet
Offtest {
#[arg(long)]
founders: Option<PathBuf>,
#[arg(long, default_value_t = 200)]
n: usize,
},
/// Laboratory test of founder genomes: three trees ripening in turn beyond smell range, learning on vs off (README "Probe battery")
Probe {
/// Founders JSON (default: built-in founders); e.g. final_founders.json of an island run
#[arg(long)]
founders: Option<PathBuf>,
/// Or a snapshot of a run: tests the forager lineages living in it (the `top` largest; per lineage, the member that has
/// eaten most), with the run's own settings
#[arg(long)]
snapshot: Option<PathBuf>,
#[arg(long, default_value_t = 6)]
top: usize,
/// Lives per genome and condition (developments and arenas; same ones with learning on and off)
#[arg(long, default_value_t = 16)]
lives: u32,
/// Simulated seconds per life
#[arg(long, default_value_t = 600.0)]
seconds: f64,
/// Cycle of the trees (s) and share of it during which each tree is ripe
#[arg(long, default_value_t = 60.0)]
period: f64,
#[arg(long, default_value_t = 0.25)]
duty: f64,
/// Smell range in the arena
#[arg(long, default_value_t = 80.0)]
smell: f64,
/// Anticipation window before ripening (s)
#[arg(long, default_value_t = 8.0)]
antic: f64,
/// Arena side
#[arg(long, default_value_t = 1000.0)]
size: f64,
/// Output JSON file
#[arg(long, default_value = "probe.json")]
out: PathBuf,
},
/// Microworld evaluation: each genome alone in small worlds (episodes) whose rules change within its life; prints one JSON line
/// per genome (meals, toxic meals, net = good - toxic, per episode). The same episodes (seeds) for every genome.
Micro {
/// Genomes to evaluate (every forager genome of every lineage)
#[arg(long)]
founders: PathBuf,
/// The microworld's settings (a preset JSON, as --params of run)
#[arg(long)]
params: PathBuf,
/// Episodes (lives) per genome
#[arg(long, default_value_t = 8)]
episodes: usize,
/// Simulated seconds per episode
#[arg(long, default_value_t = 600.0)]
seconds: f64,
/// Seed of the first episode (episode k uses seed0 + k)
#[arg(long, default_value_t = 1)]
seed0: u32,
/// Learning off (learnScale 0): the reference a learner must beat
#[arg(long)]
learning_off: bool,
/// Freeze DA/slow/Hebbian plasticity from this simulated time (s) onward (0 = off); keeps weights reached by then
#[arg(long, default_value_t = 0.0)]
learn_freeze_at: f64,
/// Number of rayon worker threads (default: all CPU cores)
#[arg(long)]
threads: Option<usize>,
/// 1D track: write every visit of a state to this JSONL file (one line per visit, with the genome and episode)
#[arg(long)]
events: Option<PathBuf>,
/// write a trace of every life to this JSONL file, 4 samples per second: time, position, forward and eat outputs, energy
/// gained, meals (good, toxic, rich, cumulative) and the rule in force (for the behaviour figures; use few lives)
#[arg(long)]
trace: Option<PathBuf>,
/// Disable one mechanism at test time: "none" (default), "slow", "hebb", "wm", or "fast"
#[arg(long, default_value = "none")]
ablate: String,
/// Also count the good meals eaten from this time on (s) in each life: output "good_after_per_episode" (patch task: the
/// long-run rate, after the patches that start full have been depleted). 0 = off
#[arg(long, default_value_t = 0.0)]
count_from: f64,
/// Bin width of --record (s; default 0.25; batch rq4 timing: one brain step, 1/30 s)
#[arg(long, default_value_t = 0.25)]
record_every: f64,
/// Start of --record (s; default: count_from)
#[arg(long)]
record_from: Option<f64>,
/// Write binned (0.25 s) hidden-neuron spike counts + patch/visit state from `count_from` on to this JSONL file
#[arg(long)]
record: Option<PathBuf>,
/// batch rq4: write, per life, every plastic synapse's weight at birth and at the end of the life (pre, post, w_start,
/// w_end) as JSON lines to this file (analysis only)
#[arg(long)]
weights_end: Option<PathBuf>,
/// Apply external perturbation current from JSON {"weights": [...], "scale": f64, "target_next_pmax": f64|null}
#[arg(long)]
push: Option<PathBuf>,
},
/// Genetic algorithm in microworlds: one animal alone per life, the best pairs crossed over and mutated, every genome's
/// parents written down (see src/ga.rs)
Ga {
/// The run's spec (JSON; see `ga::Spec` and `cluster/ga/`)
#[arg(long)]
spec: PathBuf,
/// Output folder (the run resumes from its state.json)
#[arg(long)]
out: PathBuf,
/// Only the final test, on the saved state
#[arg(long)]
final_only: bool,
/// Number of rayon worker threads (default: all CPU cores)
#[arg(long)]
threads: Option<usize>,
},
/// What each depth of the nested rules of the 2-D orchard (ow2) pays: scripted animals, whole lives, no brain
Ow2Payoff {
/// World file (JSON; its "ow2" part changes the defaults)
#[arg(long)]
params: Option<PathBuf>,
#[arg(long, default_value_t = 96)]
lives: u32,
#[arg(long, default_value_t = 600.0)]
seconds: f64,
#[arg(long, default_value_t = 41000)]
seed0: u32,
/// Also write the table to this JSON file
#[arg(long)]
out: Option<PathBuf>,
},
/// Print the default parameters and tree species as JSON
Paramsdump,
/// Batch da1, step A.5: distances between dopamine cells and the postsynaptic cells of plastic synapses (JSON lines)
Daprobe {
#[arg(long)]
founders: PathBuf,
/// a microworld preset (the genomes are prepared for it, as in the GA)
#[arg(long)]
params: PathBuf,
#[arg(long, default_value_t = 1_000_001)]
seed0: u32,
#[arg(long, default_value_t = 3)]
seeds: u32,
},
/// Batch da1: every life of every genome in every world, learning on and off on the same seeds (the GA's final test, for
/// any genomes); writes rows like final_lives.json
Evalgenomes {
#[arg(long)]
founders: PathBuf,
/// microworld presets
#[arg(long, num_args = 1..)]
worlds: Vec<String>,
#[arg(long, default_value_t = 48)]
episodes: usize,
#[arg(long, default_value_t = 1_000_001)]
seed0: u32,
#[arg(long, default_value_t = 600.0)]
seconds: f64,
/// settings applied to every world (JSON object, e.g. '{"rewardSource":"cells"}')
#[arg(long, default_value = "{}")]
set: String,
/// give every genome this da_space gene
#[arg(long)]
da_space: Option<f64>,
/// set body genes of every genome (JSON object, e.g. '{"da_rec_out":1.0,"da_rec_hid":1.0}'; null removes a gene)
#[arg(long, default_value = "{}")]
genes: String,
/// analysis only (batch da2): evaluate K placement shuffles (seeds 1..K) of the dopamine release sites, learning on
#[arg(long, default_value_t = 0)]
shuffle_da: u32,
/// with --shuffle-da: rescale the spread after each shuffle so that reach matches the true sites
#[arg(long)]
shuffle_match: bool,
/// learning on only
#[arg(long)]
no_off: bool,
#[arg(long)]
out: PathBuf,
#[arg(long)]
threads: Option<usize>,
},
/// Batch cl2: every 0.5 s of a life (1D worlds), the rates of the run (region 2) and stop (region 3) cells, the mean slow
/// NMDA-like current of the run cells, the `good` and `bad` signals, the state and its p (patch task); analysis only
Trace1d {
#[arg(long)]
founders: PathBuf,
#[arg(long)]
params: PathBuf,
#[arg(long, default_value_t = 4)]
episodes: usize,
#[arg(long, default_value_t = 1_000_001)]
seed0: u32,
#[arg(long, default_value_t = 600.0)]
seconds: f64,
#[arg(long, default_value_t = 0.5)]
every: f64,
#[arg(long)]
learning_off: bool,
},
/// Batch da1, step B.1: the dopamine cells' rate around good and toxic meals (one JSON line per genome and life)
Daresponse {
#[arg(long)]
founders: PathBuf,
#[arg(long)]
params: PathBuf,
#[arg(long, default_value_t = 3)]
episodes: usize,
#[arg(long, default_value_t = 1_000_001)]
seed0: u32,
#[arg(long, default_value_t = 600.0)]
seconds: f64,
#[arg(long, default_value = "{}")]
set: String,
#[arg(long)]
da_space: Option<f64>,
#[arg(long)]
threads: Option<usize>,
},
/// Serve the HTML timeline viewer for a run directory over local HTTP
View {
/// Output directory containing manifest.json and snapshots
#[arg(long, default_value = "./run_out")]
dir: PathBuf,
/// Local TCP port
#[arg(long, default_value_t = 8080)]
port: u16,
},
}
fn load_founders(founders_path: Option<&Path>, from_html: Option<&Path>) -> Result<FoundersFile, String> {
if let Some(p) = founders_path {
let txt = fs::read_to_string(p).map_err(|e| format!("read {:?}: {}", p, e))?;
let mut ff: FoundersFile = serde_json::from_str(&txt).map_err(|e| format!("parse {:?}: {}", p, e))?;
for l in &mut ff.lineages {
if let Some(g) = &mut l.genome { g.rebuild_cache(); }
if let Some(gs) = &mut l.genomes { for g in gs { g.rebuild_cache(); } }
}
return Ok(ff);
}
if let Some(hp) = from_html {
let html = fs::read_to_string(hp).map_err(|e| format!("read {:?}: {}", hp, e))?;
return extract_founders_from_html(&html);
}
Ok(default_founders())
}
fn fmt_t(t: f64) -> String {
let m = (t / 60.0).floor() as u64;
let s = (t % 60.0).floor() as u64;
format!("{}:{:02}", m, s)
}
fn main() {
let cli = Cli::parse();
match cli.cmd {
Command::Run {
seed, duration, ticks, out, snapshots, min_snapshot_interval,
resume, founders, from_html, designed, params, threads, report_every, no_viewer, meal_log,
} => {
if let Some(n) = threads {
let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
}
let ff = match if designed { Ok(genome::designed_founders()) } else { load_founders(founders.as_deref(), from_html.as_deref()) } {
Ok(f) => f,
Err(e) => { eprintln!("Error loading founders: {}", e); std::process::exit(1); }
};
// settings: defaults, then the founders' world settings, then --params (which wins)
let mut ff = ff;
let mut p = Params::default();
let mut species = default_species();
if let Some(w) = ff.world.take() { p.apply_overrides(&w); }
if let Some(pp) = &params {
let txt = fs::read_to_string(pp).expect("failed to read --params file");
let v: serde_json::Value = serde_json::from_str(&txt).expect("invalid JSON in --params");
p.apply_overrides(&v);
// optional "species": a list of objects merged, by position, into the default tree species (e.g. seasons)
species = params::species_with_overrides(species, v.get("species"));
if resume.is_some() { eprintln!("Note: --params is ignored when resuming (the snapshot keeps its own settings)."); }
}
let (mut world, resumed_t) = if let Some(ref target) = resume {
let spath = match resolve_resume_path(target, &out) {
Ok(p) => p,
Err(e) => { eprintln!("Resume error: {}", e); std::process::exit(1); }
};
let snap = match load_snapshot(&spath) {
Ok(s) => s,
Err(e) => { eprintln!("Snapshot load error: {}", e); std::process::exit(1); }
};
let w = snapshot_to_world(snap, ff);
let rt = w.t;
eprintln!("Resumed from {:?} at t = {:.2}s ({} agents, {} trees)", spath, rt, w.agents.len(), w.trees.len());
(w, Some(rt))
} else {
let mut ff = ff;
if p.add_recurrent {
let mut n = 0;
for l in ff.lineages.iter_mut() {
if let Some(g) = l.genome.as_mut() { if genome::add_recurrent(g) { n += 1; } }
if let Some(gs) = l.genomes.as_mut() { for g in gs.iter_mut() { if genome::add_recurrent(g) { n += 1; } } }
}
eprintln!("addRecurrent: recurrent projections (p0 = 0, mutable) added to {} founder genomes", n);
}
if p.add_assoc {
for l in ff.lineages.iter_mut() {
if let Some(g) = l.genome.as_mut() { genome::add_assoc(g); }
if let Some(gs) = l.genomes.as_mut() { for g in gs.iter_mut() { genome::add_assoc(g); } }
}
}
if !p.sense_links.trim().is_empty() {
let (mut ng, mut ni) = (0, 0);
for l in ff.lineages.iter_mut() {
if let Some(g) = l.genome.as_mut() { let k = genome::add_sense_links(g, &p.sense_links); if k > 0 { ng += 1; ni += k; } }
if let Some(gs) = l.genomes.as_mut() { for g in gs.iter_mut() { let k = genome::add_sense_links(g, &p.sense_links); if k > 0 { ng += 1; ni += k; } } }
}
eprintln!("senseLinks ({}): switchable links (p0 = 0, mutable) from {} unread inputs added to {} founder genomes", p.sense_links, ni, ng);
}
let w = World::new(seed, p, species.clone(), ff);
eprintln!("Started new world (seed {}) at t = 0.0s ({} agents, {} trees)", seed, w.agents.len(), w.trees.len());
(w, None)
};
let mut meal_out = meal_log.as_ref().map(|pth| {
world.meal_log_on = true;
std::io::BufWriter::new(fs::OpenOptions::new().create(true).append(true).open(pth).expect("cannot open --meal-log"))
});
let max_ticks = ticks.or_else(|| duration.map(|d| (d / DT).round().max(0.0) as u64));
let planned_end_t = max_ticks.map(|tk| world.t + (tk as f64) * DT);
let mut sm = match SnapshotManager::new(
out.clone(),
snapshots,
min_snapshot_interval,
planned_end_t,
world.seed,
resumed_t,
) {
Ok(m) => m,
Err(e) => { eprintln!("SnapshotManager error: {}", e); std::process::exit(1); }
};
if !no_viewer {
let _ = fs::write(out.join("viewer.html"), VIEWER_HTML);
}
// Save initial snapshot if fresh run (or if manifest had no entries yet)
if sm.entries.is_empty() {
if let Err(e) = sm.save_now(&world, false) {
eprintln!("Initial snapshot error: {}", e);
}
}
// Graceful Ctrl+C handler
let stop = Arc::new(AtomicBool::new(false));
let stop_c = Arc::clone(&stop);
let _ = ctrlc::set_handler(move || {
if stop_c.swap(true, Ordering::SeqCst) {
std::process::exit(130);
}
eprintln!("\nCtrl+C received — finishing tick and saving final snapshot...");
});
let t_wall_start = Instant::now();
let mut last_report = Instant::now();
let mut ticks_done = 0u64;
let mut ticks_since_report = 0u64;
loop {
if stop.load(Ordering::Relaxed) { break; }
if let Some(lim) = max_ticks {
if ticks_done >= lim { break; }
}
world.tick();
if let Some(w) = meal_out.as_mut() {
use std::io::Write;
for m in world.meal_log.drain(..) { let _ = writeln!(w, "{}", serde_json::to_string(&m).unwrap()); }
}
ticks_done += 1;
ticks_since_report += 1;
if let Err(e) = sm.maybe_save(&world) {
eprintln!("Snapshot write warning: {}", e);
}
let now = Instant::now();
let elapsed_rep = now.duration_since(last_report).as_secs_f64();
if elapsed_rep >= report_every {
let tps = (ticks_since_report as f64) / elapsed_rep;
let speed_x = tps * DT;
let np = world.agents.iter().filter(|a| a.is_pred()).count();
let sp_n = world.lineages.values().filter(|l| l.alive > 0).count();
eprintln!(
"[t={:>6}] {:>6.1}x ({:>6.0} ticks/s) | foragers {:>3} pred {:>2} | sp {:>2} | trees {:>3} | births {:>5} deaths {:>5} kills {:>4} | snaps {}",
fmt_t(world.t), speed_x, tps,
world.agents.len() - np, np, sp_n, world.trees.len(),
world.births, world.deaths, world.kills, sm.entries.len()
);
last_report = now;
ticks_since_report = 0;
}
}
if let Err(e) = sm.save_now(&world, true) {
eprintln!("Final snapshot error: {}", e);
}
let total_wall = t_wall_start.elapsed().as_secs_f64().max(1e-6);
if std::env::var_os("WO_PROFILE").is_some() {
for (i, name) in world::PROF_NAMES.iter().enumerate() {
let ns = world::PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64;
eprintln!("  {:<18} {:7.2} s  {:5.1} %", name, ns / 1e9, 100.0 * ns / 1e9 / total_wall);
}
for (k, lab) in ["forager asexual", "forager sexual", "predator asexual", "predator sexual"].iter().enumerate() { eprintln!("  births {:<17} viable {:5}  stillborn {:5}", lab, world::BN[k].load(std::sync::atomic::Ordering::Relaxed), world::SB[k].load(std::sync::atomic::Ordering::Relaxed)); }
}
eprintln!(
"Done: {} ticks in {:.2}s ({:.1}x realtime, {:.0} ticks/s). View with: whisker-orchard view --dir {:?}",
ticks_done, total_wall, (ticks_done as f64) * DT / total_wall, (ticks_done as f64) / total_wall, out
);
}
Command::Devtest { founders, seeds, dump } => {
let mut dump_txt = String::new();
let ff = match load_founders(founders.as_deref(), None) { Ok(f) => f, Err(e) => { eprintln!("{}", e); std::process::exit(1); } };
let mut p = Params::default();
if let Some(w) = &ff.world { p.apply_overrides(w); }
for l in &ff.lineages {
for (gi, g) in l.genome_list().iter().enumerate() {
for s in 1..=seeds {
let seed = s.wrapping_mul(7919);
let t = dev::develop(g, seed, &p);
let net = lif::compile_net(&t, &p);
let bs = t.brain_stats();
let (mut nsyn, mut sumw, mut chk) = (0usize, 0i64, 0u64);
for k in 0..t.syn.pre.len() { if t.syn.w[k] != 0 { nsyn += 1; sumw += (t.syn.w[k] as i64).abs(); chk = chk.wrapping_add(((t.syn.pre[k] as u64) * 1009 + (t.syn.post[k] as u64) * 31 + (t.syn.w[k] as i64 + 4096) as u64) % 1000003); } }
println!("{{\"lineage\":{:?},\"g\":{},\"seed\":{},\"n\":{},\"syn\":{},\"sumw\":{},\"chk\":{},\"plastic\":{},\"da\":{},\"integ\":{},\"indir\":{:.4},\"recur\":{}}}", l.name, gi, seed, t.n, nsyn, sumw, chk, net.plastic.len(), net.da.len(), bs.integ, bs.indir, bs.recur);
if dump.is_some() {
let cells: Vec<serde_json::Value> = (0..t.n).map(|i| serde_json::json!({"region": t.region[i], "role": t.role[i], "io": t.io[i], "sign": t.sign[i],
"thr": t.thr[i], "expr": t.expr.get(i).map(|e| e.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<f64>>()).unwrap_or_default()})).collect();
let syns: Vec<serde_json::Value> = (0..t.syn.pre.len()).filter(|&k| t.syn.w[k] != 0).map(|k| serde_json::json!([t.syn.pre[k], t.syn.post[k], t.syn.w[k], t.syn.plastic[k]])).collect();
dump_txt += &serde_json::json!({"lineage": l.name, "g": gi, "seed": seed, "cells": cells, "syn": syns}).to_string(); dump_txt.push('\n');
}
}
}
}
if let Some(df) = dump { fs::write(df, dump_txt).expect("cannot write --dump"); }
}
Command::Offtest { founders, n } => {
let ff = match load_founders(founders.as_deref(), None) { Ok(f) => f, Err(e) => { eprintln!("{}", e); std::process::exit(1); } };
let mut p = Params::default();
if let Some(w) = &ff.world { p.apply_overrides(w); }
let mut rng = rng::Mulberry32::new(12345);
let gs: Vec<(String, genome::Genome)> = ff.lineages.iter().map(|l| (l.name.clone(), l.genome_list()[0].clone())).collect();
let viable = |g: &genome::Genome, ds: u32| -> bool { let t = dev::develop(g, ds, &p); let net = lif::compile_net(&t, &p); let cx = t.brain_stats();
(cx.integ as f64) >= p.min_path as f64 && cx.indir >= p.min_indirect && net.da.len() >= p.floor_da as usize && net.plastic.len() >= p.floor_plastic as usize };
for (name, g) in &gs {
let mut ok = 0; for _ in 0..n { let mut c = g.clone(); genome::mutate(&mut c, 1.0, &p, &mut rng); let ds = rng.next_u32(); if viable(&c, ds) { ok += 1; } }
let mut ok0 = 0; for _ in 0..n { let ds = rng.next_u32(); if viable(g, ds) { ok0 += 1; } }
println!("{}: unmutated viable {}/{}, mutated copies viable {}/{}", name, ok0, n, ok, n);
}
for i in 0..gs.len() { for j in 0..gs.len() { if i == j || gs[i].1.is_pred() != gs[j].1.is_pred() { continue; }
let mut ok = 0; for _ in 0..n { let mut c = genome::crossover(&gs[i].1, &gs[j].1, &p, &mut rng); genome::mutate(&mut c, 1.0, &p, &mut rng); let ds = rng.next_u32(); if viable(&c, ds) { ok += 1; } }
println!("cross {} x {}: viable {}/{}", gs[i].0, gs[j].0, ok, n); } }
}
Command::Probe { founders, snapshot, top, lives, seconds, period, duty, smell, antic, size, out } => {
let ff = if let Some(sp) = snapshot {
let snap = match load_snapshot(&sp) { Ok(s) => s, Err(e) => { eprintln!("Snapshot load error: {}", e); std::process::exit(1); } };
let w = snapshot_to_world(snap, default_founders());
let mut by: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
for (i, a) in w.agents.iter().enumerate() { if !a.is_pred() && !a.dead { by.entry(a.lineage).or_default().push(i); } }
let mut lin: Vec<(u32, Vec<usize>)> = by.into_iter().collect();
lin.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
let mut ls = vec![];
for (lid, idx) in lin.into_iter().take(top) {
let best = *idx.iter().max_by(|&&i, &&j| w.agents[i].eaten.cmp(&w.agents[j].eaten).then(w.agents[j].id.cmp(&w.agents[i].id))).unwrap();
let name = w.lineages.get(&lid).map(|l| l.name.clone()).unwrap_or_else(|| format!("lineage {}", lid));
ls.push(genome::FounderLineage { name: format!("{} (lineage {}, {} alive, t = {:.0} s)", name, lid, idx.len(), w.t), count: 1,
genome: Some(w.agents[best].g.clone()), genomes: None });
}
FoundersFile { world: serde_json::to_value(&w.p).ok(), lineages: ls }
} else {
match load_founders(founders.as_deref(), None) { Ok(f) => f, Err(e) => { eprintln!("{}", e); std::process::exit(1); } }
};
let c = probe::ProbeCfg { period, duty, seconds, lives, smell, antic, size };
let r = probe::run(&ff, &c);
fs::write(&out, serde_json::to_string_pretty(&r).unwrap()).expect("cannot write the probe output");
eprintln!("probe results: {:?}", out);
}
Command::Ga { spec, out, final_only, threads } => {
if let Some(n) = threads { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
ga::run(&spec, &out, final_only);
}
Command::Daprobe { founders, params, seed0, seeds } => {
let w = ga::load_world(&params.to_string_lossy());
let ff: FoundersFile = serde_json::from_str(&fs::read_to_string(&founders).expect("read founders")).expect("parse founders");
for (gi, g) in ga::foragers(&ff).into_iter().enumerate() {
let g = ga::prepare(g, &w.p);
for s in 0..seeds {
let one = FoundersFile { world: None, lineages: vec![genome::FounderLineage { name: "g".into(), count: 1, genome: Some(g.clone()), genomes: None }] };
let wd = World::new(seed0 + s, w.p.clone(), w.species.clone(), one);
if let Some(a) = wd.agents.iter().find(|a| !a.is_pred()) {
let d = lif::da_post_distances(&a.tis, &a.net);
println!("{}", serde_json::json!({"genome": gi, "seed": seed0 + s, "n_da": a.net.da.len(), "n_post": d.len(),
"world_da_space": w.p.da_space, "reach_now": lif::da_reach(&a.net).map(|x| x.0), "dist": d}));
}
}
}
}
Command::Evalgenomes { founders, worlds, episodes, seed0, seconds, set, da_space, genes, shuffle_da, shuffle_match, no_off, out, threads } => {
if let Some(n) = threads { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
let ov: serde_json::Value = serde_json::from_str(&set).expect("--set must be a JSON object");
let mut ws: Vec<ga::MicroWorld> = worlds.iter().map(|s| ga::load_world(s)).collect();
for w in ws.iter_mut() {
let before = serde_json::to_value(&w.p).unwrap();
w.p.apply_overrides(&ov);
// apply_overrides ignores a setting it cannot parse: check that every requested setting took effect
let after = serde_json::to_value(&w.p).unwrap();
let _ = &before; for (k, v) in ov.as_object().unwrap() { let a = after.get(k); let same = a == Some(v) || matches!((a.and_then(|x| x.as_f64()), v.as_f64()), (Some(x), Some(y)) if x == y); assert!(same, "setting {} not applied (now {:?})", k, a); }
}
let ff: FoundersFile = serde_json::from_str(&fs::read_to_string(&founders).expect("read founders")).expect("parse founders");
let gv: serde_json::Value = serde_json::from_str(&genes).expect("--genes must be a JSON object");
let gs: Vec<genome::Genome> = ga::foragers(&ff).into_iter().map(|mut g| {
if let Some(x) = da_space { g.body.da_space = Some(x); }
let mut b = serde_json::to_value(&g.body).unwrap();
for (k, v) in gv.as_object().unwrap() { if v.is_null() { b.as_object_mut().unwrap().remove(k); } else { b[k.as_str()] = v.clone(); } }
g.body = serde_json::from_value(b).expect("--genes: not a valid body");
for (k, v) in gv.as_object().unwrap() { let now = serde_json::to_value(&g.body).unwrap(); assert!(v.is_null() || now.get(k).and_then(|x| x.as_f64()) == v.as_f64(), "gene {} not set", k); }
ga::prepare(g, &ws[0].p) }).collect();
let t0 = Instant::now();
let mut rows = vec![];
if shuffle_da > 0 {
for k in 1..=shuffle_da {
let mut wk = ws.clone();
for w in wk.iter_mut() { w.p.shuffle_da_seed = k; w.p.shuffle_da_match = shuffle_match; }
let on = ga::evaluate_lives(&gs, &wk, episodes, seed0, seconds, false);
for i in 0..gs.len() { for (wi, w) in wk.iter().enumerate() {
rows.push(serde_json::json!({"genome": i, "world": w.name, "seed0": seed0, "shuffle": k, "match_reach": shuffle_match, "on": on[i][wi]}));
} }
}
} else {
let on = ga::evaluate_lives(&gs, &ws, episodes, seed0, seconds, false);
let off = if no_off { None } else { Some(ga::evaluate_lives(&gs, &ws, episodes, seed0, seconds, true)) };
for i in 0..gs.len() { for (wi, w) in ws.iter().enumerate() {
let mut r = serde_json::json!({"genome": i, "world": w.name, "seed0": seed0, "body": gs[i].body, "on": on[i][wi]});
if let Some(ref o) = off { r["off"] = serde_json::json!(o[i][wi]); }
rows.push(r);
} }
}
fs::write(&out, serde_json::to_string(&serde_json::json!({"set": ov, "da_space": da_space, "genes": gv, "shuffle_da": shuffle_da, "shuffle_match": shuffle_match, "episodes": episodes, "seconds": seconds, "seconds_wall": t0.elapsed().as_secs_f64(), "rows": rows})).unwrap()).expect("write --out");
}
Command::Trace1d { founders, params, episodes, seed0, seconds, every, learning_off } => {
let mut w = ga::load_world(&params.to_string_lossy());
if learning_off { w.p.learn_scale = 0.0; }
let ff: FoundersFile = serde_json::from_str(&fs::read_to_string(&founders).expect("read founders")).expect("parse founders");
let g = ga::prepare(ga::foragers(&ff).remove(0), &w.p);
for e in 0..episodes {
let one = FoundersFile { world: None, lineages: vec![genome::FounderLineage { name: "g".into(), count: 1, genome: Some(g.clone()), genomes: None }] };
let seed = seed0.wrapping_add(e as u32);
let mut wd = World::new(seed, w.p.clone(), w.species.clone(), one);
for a in wd.agents.iter_mut() { a.immortal = true; }
let (r1, r2, r3, hs) = { let a = &wd.agents[0]; let t = &a.tis;
  let r1: Vec<usize> = (0..t.n).filter(|&i| t.role[i] == 0 && t.region[i] == 1).collect();
  let r2: Vec<usize> = (0..t.n).filter(|&i| t.role[i] == 0 && t.region[i] == 2).collect();
  let r3: Vec<usize> = (0..t.n).filter(|&i| t.role[i] == 0 && t.region[i] == 3).collect();
  (r1, r2, r3, a.net.hid_syn.len()) };
println!("{}", serde_json::json!({"life": e, "seed": seed, "learning": !learning_off, "miss_cells": r1.len(), "run_cells": r2.len(), "stop_cells": r3.len(), "hidden_hidden_synapses": hs, "n_cells": wd.agents[0].net.n}));
let n = (seconds / DT).round() as usize; let k = ((every / DT).round() as usize).max(1);
let (mut s1, mut s2, mut s3) = (0f64, 0f64, 0f64);
for step in 0..n {
wd.tick();
let a = &wd.agents[0];
s1 += r1.iter().map(|&i| a.st.cnt[i] as f64).sum::<f64>(); s2 += r2.iter().map(|&i| a.st.cnt[i] as f64).sum::<f64>(); s3 += r3.iter().map(|&i| a.st.cnt[i] as f64).sum::<f64>();
if (step + 1) % k == 0 {
let st = wd.agent_track_state(a.id).map(|s| s as i64).unwrap_or(-1);
let p = if st >= 0 { wd.patch_p.get(st as usize).cloned() } else { None };
let isl1 = if r1.is_empty() || a.st.islow.is_empty() { 0.0 } else { r1.iter().map(|&i| a.st.islow[i] as f64).sum::<f64>() / r1.len() as f64 };
let isl = if r2.is_empty() || a.st.islow.is_empty() { 0.0 } else { r2.iter().map(|&i| a.st.islow[i] as f64).sum::<f64>() / r2.len() as f64 };
println!("{}", serde_json::json!({"t": (wd.t * 100.0).round() / 100.0, "run_rate": s2 / (k as f64 * r2.len().max(1) as f64), "stop_rate": s3 / (k as f64 * r3.len().max(1) as f64),
  "run_islow": isl, "miss_rate": s1 / (k as f64 * r1.len().max(1) as f64), "miss_islow": isl1, "bad": a.bad, "good": a.good, "state": st, "p": p, "x": (a.x * 10.0).round() / 10.0, "fwd": a.last_fwd, "eaten": a.eaten, "tries": a.tries}));
s1 = 0.0; s2 = 0.0; s3 = 0.0;
}
}
}
}
Command::Daresponse { founders, params, episodes, seed0, seconds, set, da_space, threads } => {
if let Some(n) = threads { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
use rayon::prelude::*;
let mut w = ga::load_world(&params.to_string_lossy());
let ov: serde_json::Value = serde_json::from_str(&set).expect("--set must be a JSON object");
w.p.apply_overrides(&ov);
let after = serde_json::to_value(&w.p).unwrap();
for (k, v) in ov.as_object().unwrap() { let a = after.get(k); let same = a == Some(v) || matches!((a.and_then(|x| x.as_f64()), v.as_f64()), (Some(x), Some(y)) if x == y); assert!(same, "setting {} not applied (now {:?})", k, a); }
let ff: FoundersFile = serde_json::from_str(&fs::read_to_string(&founders).expect("read founders")).expect("parse founders");
let gs: Vec<genome::Genome> = ga::foragers(&ff).into_iter().map(|mut g| { if let Some(x) = da_space { g.body.da_space = Some(x); } ga::prepare(g, &w.p) }).collect();
let jobs: Vec<(usize, usize)> = (0..gs.len()).flat_map(|g| (0..episodes).map(move |e| (g, e))).collect();
let res: Vec<serde_json::Value> = jobs.par_iter().map(|&(gi, e)| {
let one = FoundersFile { world: None, lineages: vec![genome::FounderLineage { name: "g".into(), count: 1, genome: Some(gs[gi].clone()), genomes: None }] };
let mut wd = World::new(seed0.wrapping_add(e as u32), w.p.clone(), w.species.clone(), one);
for a in wd.agents.iter_mut() { a.immortal = true; }
let n = (seconds / DT).round() as usize;
let mut rate = Vec::with_capacity(n);
let mut meals: Vec<(usize, bool)> = vec![];
let (mut g0, mut t0) = (0u32, 0u32);
let mut n_da = 0usize;
for k in 0..n {
wd.tick();
if let Some(a) = wd.agents.iter().find(|a| !a.is_pred()) {
n_da = a.net.da.len();
rate.push(a.rt.da_rate);
if a.eaten > g0 { meals.push((k, true)); }
if a.poisoned > t0 { meals.push((k, false)); }
g0 = a.eaten; t0 = a.poisoned;
}
}
let tk = |s: f64| (s / DT).round() as usize;
let mean = |a: usize, b: usize| -> Option<f64> { if b <= a || b > rate.len() { return None; } let v = &rate[a..b]; if v.iter().any(|&x| x < 0.0) { None } else { Some(v.iter().sum::<f64>() / v.len() as f64) } };
let (mut pg, mut pt) = (vec![], vec![]);
let (mut post_g, mut post_t, mut pre_all) = (vec![], vec![], vec![]);
// the rate of tick k was computed before the meal of tick k (brains step before feeding): the response starts at k + 1.
// A meal with another meal in the 2 s before it is skipped, so that no earlier response sits in its baseline.
for (mi, &(k, good)) in meals.iter().enumerate() {
if k < tk(2.0) { continue; }
if mi > 0 && meals[mi - 1].0 + tk(2.0) > k { continue; }
let pre = mean(k - tk(2.0), k - tk(0.5));
let post = mean(k + 1, k + 1 + tk(1.0));
if let (Some(a), Some(b)) = (pre, post) {
pre_all.push(a);
if good { post_g.push(b); } else { post_t.push(b); }
if a > 0.0 { if good { pg.push(b / a - 1.0); } else { pt.push(b / a - 1.0); } }
}
}
let avg = |v: &Vec<f64>| if v.is_empty() { serde_json::Value::Null } else { serde_json::json!(v.iter().sum::<f64>() / v.len() as f64) };
serde_json::json!({"genome": gi, "episode": e, "seed": seed0.wrapping_add(e as u32), "n_da": n_da, "da_space": gs[gi].body.da_space,
"n_good": post_g.len(), "n_toxic": post_t.len(), "phasic_good": avg(&pg), "phasic_toxic": avg(&pt),
"n_phasic_good": pg.len(), "n_phasic_toxic": pt.len(),
"rate_pre": avg(&pre_all), "rate_post_good": avg(&post_g), "rate_post_toxic": avg(&post_t),
"n_meals": meals.len(), "rate_mean": if rate.is_empty() || n_da == 0 { serde_json::Value::Null } else { serde_json::json!(rate.iter().sum::<f64>() / rate.len() as f64) }})
}).collect();
for r in res { println!("{}", r); }
}
Command::Ow2Payoff { params, lives, seconds, seed0, out } => {
    use rayon::prelude::*;
    let mut p = Params::default();
    if let Some(f) = params { p.apply_overrides(&serde_json::from_str(&fs::read_to_string(f).expect("cannot read --params")).expect("invalid JSON in --params")); }
    let names = ["shut", "open", "eat", "taste", "eatlight", "eatdark", "eatfog", "know1", "know2", "know3", "know4", "know5", "know6", "know7", "know8", "know9", "rote", "model"];
    let mut rows = Vec::new();
    println!("{:9} {:>9} {:>7}  {:>40}  {:>8} {:>5}", "animal", "energy", "+-95%", "energy by quarter of the life", "best run", "max");
    for name in names {
        let k = ow2::BotKind::parse(name).unwrap();
        let rs: Vec<(ow2::Metrics, Vec<f64>)> = (0..lives).into_par_iter().map(|s| ow2::run_bot(k, seed0 + s, &p.ow2, seconds, 4)).collect();
        let n = rs.len() as f64;
        let mean = rs.iter().map(|r| r.0.energy).sum::<f64>() / n;
        let ci = 1.96 * (rs.iter().map(|r| (r.0.energy - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n).sqrt();
        let q: Vec<f64> = (0..4).map(|i| (rs.iter().map(|r| r.1[i]).sum::<f64>() / n).round()).collect();
        let run = rs.iter().map(|r| r.0.best_run as f64).sum::<f64>() / n;
        let max = rs.iter().map(|r| r.0.best_run).max().unwrap_or(0);
        println!("{:9} {:9.0} {:7.0}  {:>40}  {:8.1} {:5}", name, mean, ci, q.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join(" "), run, max);
        rows.push(serde_json::json!({"animal": name, "energy": mean.round(), "ci95": ci.round(), "quarters": q, "best_run": (run * 10.0).round() / 10.0, "max_run": max}));
    }
    if let Some(f) = out {
        let v = serde_json::json!({"lives": lives, "seconds": seconds, "seed0": seed0, "cfg": p.ow2, "rows": rows});
        fs::write(f, serde_json::to_string_pretty(&v).unwrap() + "\n").expect("cannot write --out");
    }
}
Command::Paramsdump => { println!("{}", serde_json::json!({"P": Params::default(), "species": default_species()})); }
Command::Micro { founders, params, episodes, seconds, seed0, learning_off, learn_freeze_at, threads, events, trace, ablate, count_from, record, push, weights_end, record_every, record_from } => {
if let Some(n) = threads { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
let ff = load_founders(Some(&founders), None).unwrap_or_else(|e| { eprintln!("Error loading founders: {}", e); std::process::exit(1); });
let mut p = Params::default();
let mut species = default_species();
let txt = fs::read_to_string(&params).expect("failed to read --params file");
let v: serde_json::Value = serde_json::from_str(&txt).expect("invalid JSON in --params");
p.apply_overrides(&v);
species = params::species_with_overrides(species, v.get("species"));
// fixed for every microworld: one animal, no births, no predators, no reseeding, a static orchard, no floors
p.reseed = false; p.min_pop = 0; p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.predation = false;
p.pred_min = 0; p.pred_max = 0; p.tree_seeds = false; p.tree_life = false;
p.floor_da = 0; p.floor_plastic = 0; p.floor_eta = 0.0;
if count_from > 0.0 { p.count_from = count_from; }
if learning_off { p.learn_scale = 0.0; }
if learn_freeze_at > 0.0 { p.learn_freeze_at = learn_freeze_at; }
match ablate.as_str() {
"slow" => p.elig_slow_tau = 0.0,
"hebb" => p.hebb_scale = 0.0,
"wm" => p.wm_max_tau = 0.0,
_ => {}
}
if events.is_some() { p.track_log = true; }
// the genomes, with the same switchable projections that run adds (addRecurrent, addAssoc, senseLinks)
let mut gl: Vec<(String, usize, genome::Genome)> = Vec::new();
for l in &ff.lineages {
for (k, g) in l.genome_list().into_iter().enumerate() {
if g.body.diet == "pred" { continue; }
let mut g = g;
if p.add_recurrent { genome::add_recurrent(&mut g); }
if p.add_assoc { genome::add_assoc(&mut g); }
if !p.sense_links.trim().is_empty() { genome::add_sense_links(&mut g, &p.sense_links); }
match ablate.as_str() {
"fast" => g.body.eta = 0.0,
"slow" => g.body.eta_slow = 0.0,
"hebb" => g.body.eta_hebb = 0.0,
"wm" => g.body.wm_gain = 0.0,
_ => {}
}
g.rebuild_cache();
gl.push((l.name.clone(), k, g));
}
}
use rayon::prelude::*;
let push_cfg: Option<(Vec<i32>, Option<f64>)> = push.as_ref().map(|pf| {
let ptxt = fs::read_to_string(pf).expect("cannot read --push file");
let pv: serde_json::Value = serde_json::from_str(&ptxt).expect("invalid JSON in --push file");
let sc = pv["scale"].as_f64().unwrap_or(1.0);
let ws: Vec<i32> = pv["weights"].as_array().expect("--push weights array missing")
.iter().map(|x| (x.as_f64().unwrap_or(0.0) * sc).round() as i32).collect();
let tgt = pv["target_next_pmax"].as_f64();
(ws, tgt)
});
let jobs: Vec<(usize, usize)> = (0..gl.len()).flat_map(|gi| (0..episodes).map(move |e| (gi, e))).collect();
let want_trace = trace.is_some();
let want_rec = record.is_some();
let res: Vec<(usize, usize, u32, u32, f64, f64, Vec<u32>, u32, Vec<world::Visit>, Vec<serde_json::Value>, u32, f64, Vec<f64>, Vec<usize>, usize, Vec<serde_json::Value>, serde_json::Value, serde_json::Value, serde_json::Value, serde_json::Value)> = jobs.par_iter().map(|&(gi, e)| {
let one = FoundersFile { world: None, lineages: vec![genome::FounderLineage { name: gl[gi].0.clone(), count: 1, genome: Some(gl[gi].2.clone()), genomes: None }] };
let mut w = world::World::new(seed0.wrapping_add(e as u32), p.clone(), species.clone(), one);
if let Some((ref pw, tgt)) = push_cfg {
w.push_weights = pw.clone();
w.push_target_pmax_next = tgt;
}
for a in w.agents.iter_mut() { a.immortal = true; }
let n = (seconds / DT).round() as u64;
let every = ((record_every / DT).round() as u64).max(1);
let mut tr: Vec<serde_json::Value> = Vec::new();
let mut rec_steps: Vec<serde_json::Value> = Vec::new();
let (n_neurons, hid_idx) = w.agents.iter().find(|a| !a.is_pred()).map(|a| (a.net.n, a.net.hid.clone())).unwrap_or((0, Vec::new()));
// batch rq4: region and labels (expression) of each recorded hidden neuron (net index = tissue index)
let hid_info = if want_rec { w.agents.iter().find(|a| !a.is_pred()).map(|a| serde_json::json!(hid_idx.iter().map(|&i| serde_json::json!({
"region": a.tis.region.get(i).copied().unwrap_or(-1), "sign": a.tis.sign.get(i).copied().unwrap_or(0),
"expr": a.tis.expr.get(i).map(|e| e.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<f64>>()).unwrap_or_default()})).collect::<Vec<_>>())).unwrap_or(serde_json::Value::Null) } else { serde_json::Value::Null };
let mut rec_spk: Vec<u32> = vec![0; hid_idx.len()];
let mut good_at_from: Option<u32> = None;
let mut tox_e_at_from: (u32, f64) = (0, 0.0);
for k in 0..n {
w.tick();
if count_from > 0.0 && good_at_from.is_none() && w.t >= count_from {
good_at_from = Some(w.agents.iter().filter(|a| !a.is_pred()).map(|a| a.eaten).sum());
tox_e_at_from = (w.agents.iter().filter(|a| !a.is_pred()).map(|a| a.poisoned).sum(), w.agents.iter().filter(|a| !a.is_pred()).map(|a| a.food_e).sum());
}
if want_rec {
if let Some(a) = w.agents.iter().find(|a| !a.is_pred()) {
for (bi, &ui) in hid_idx.iter().enumerate() {
rec_spk[bi] += a.st.cnt.get(ui).copied().unwrap_or(0) as u32;
}
}
if (k + 1) % every == 0 {
if w.t >= record_from.unwrap_or(count_from) {
if let Some(a) = w.agents.iter().find(|a| !a.is_pred()) {
let st_i = w.agent_track_state(a.id).map(|s| s as i32).unwrap_or(-1);
let ps: Vec<f64> = w.patch_p.iter().map(|&x| (x * 1e5).round() / 1e5).collect();
rec_steps.push(serde_json::json!({
"t": (w.t * 100.0).round() / 100.0,
"st": st_i,
"sp": if st_i >= 0 && (st_i as usize) < w.trees.len() { w.trees[st_i as usize].sp as i64 } else { -1 },
"p": ps,
"stopped": a.last_fwd < w.p.track_stop,
"t_in": if st_i >= 0 { (a.visit_t_in * 100.0).round() / 100.0 } else { -1.0 },
"dt_v": if st_i >= 0 { ((w.t - a.visit_t_in) * 100.0).round() / 100.0 } else { 0.0 },
"v_meals": if st_i >= 0 { a.eaten - a.visit_meals_in } else { 0 },
"v_tries": if st_i >= 0 { a.tries - a.visit_tries_in } else { 0 },
"mode": a.visit_force_mode,
"chg": a.visit_force_chg,
"prev_forced": a.prev_visit_forced,
"spk": rec_spk,
"eat": (a.last_eat * 1000.0).round() / 1000.0, "good": a.eaten, "tox": a.poisoned
}));
}
}
rec_spk.fill(0);
}
}
if want_trace && (k + 1) % every == 0 {
if let Some(a) = w.agents.iter().find(|a| !a.is_pred()) {
let rl = w.rule.clone().unwrap_or_default();
tr.push(serde_json::json!({"t": (w.t * 100.0).round() / 100.0, "x": (a.x * 10.0).round() / 10.0, "fwd": (a.last_fwd * 100.0).round() / 100.0,
"energy": (a.food_e * 10.0).round() / 10.0, "good": a.eaten, "toxic": a.poisoned, "rich": a.rich_meals,
"family": rl.family, "rule_sp": rl.sp, "rule_prev": rl.prev, "night": rl.night, "day": w.is_day(), "epoch": rl.epoch}));
}
}
}
if w.p.track_states > 0 { w.track_flush(); }
let (good, toxic) = w.agents.iter().filter(|a| !a.is_pred()).fold((0u32, 0u32), |(g, t), a| (g + a.eaten, t + a.poisoned));
let alive = w.agents.iter().filter(|a| !a.is_pred() && !a.dead).count() as f64;
let energy: f64 = w.agents.iter().filter(|a| !a.is_pred()).map(|a| a.food_e).sum();
let mut by_sp = vec![0u32; species.len()];
for a in w.agents.iter().filter(|a| !a.is_pred()) { for (i, c) in a.sp_meals.iter().enumerate() { if i < by_sp.len() { by_sp[i] += c; } } }
let rich: u32 = w.agents.iter().filter(|a| !a.is_pred()).map(|a| a.rich_meals).sum();
let good_after = good - good_at_from.unwrap_or(if count_from > 0.0 { good } else { 0 });
let pmax = w.patch_pmax.clone();
let tau = w.p.patch_tau;
let wend = if weights_end.is_some() { w.agents.iter().find(|a| !a.is_pred()).map(|a| {
let s = &a.tis.syn;
serde_json::json!((0..s.pre.len()).filter(|&k| s.plastic[k] != 0).map(|k| serde_json::json!([s.pre[k], s.post[k], a.w0tis.get(k).copied().unwrap_or(0), s.w[k]])).collect::<Vec<_>>())
}).unwrap_or(serde_json::Value::Null) } else { serde_json::Value::Null };
let od = if w.p.od_pools.is_empty() { serde_json::Value::Null } else {
serde_json::json!({"region": w.od_region, "phases": w.odph.stat.clone(), "hz_time": w.agents.iter().filter(|a| !a.is_pred()).map(|a| a.hz_time).sum::<f64>(), "after": if count_from > 0.0 { serde_json::json!([good_after, toxic - tox_e_at_from.0, energy - tox_e_at_from.1]) } else { serde_json::Value::Null }, "trees": (0..w.od.len()).map(|k| serde_json::json!([w.od_var[k].0, w.od_var[k].1, w.od_meals[k], w.od_tox[k]])).collect::<Vec<_>>()})
};
let ow_json = w.ow.as_ref().and_then(|st| {
    let a = w.agents.iter().find(|a| !a.is_pred())?;
    let m = st.metrics.get(&a.id)?;
    let shares = crate::ow::share_by_mod(m, &st.ref_reflex, &st.ref_oracle);
    let surplus = crate::ow::surplus_score(m, &st.ref_reflex, &st.ref_oracle, &st.mod_weights);
    Some(serde_json::json!({
        "total_energy": m.total_energy,
        "surplus": surplus,
        "mod_energy": m.mod_energy,
        "share_by_mod": shares,
        "ref_reflex": st.ref_reflex,
        "ref_greedy": st.ref_greedy,
        "ref_oracle": st.ref_oracle,
        "ref_always_open": st.ref_always_open,
        "anticipation_index": m.anticipation_index(),
        "ant_pred_open": m.ant_pred_open, "ant_pred_n": m.ant_pred_n,
        "ant_rand_open": m.ant_rand_open, "ant_rand_n": m.ant_rand_n,
        "first_repeat_transfer": m.first_repeat_transfer(),
        "rep_good_open": m.rep_good_open, "rep_good_n": m.rep_good_n,
        "rep_bad_open": m.rep_bad_open, "rep_bad_n": m.rep_bad_n,
        "curiosity_signs": m.curiosity_signs(),
        "mouth_open_frac": m.mouth_open_frac(),
        "silent_caught_pred": m.silent_caught_pred,
        "silent_caught_rand": m.silent_caught_rand,
        "taste_count": m.taste_count,
        "traps_hit": m.traps_hit,
        "salient_hit": m.salient_hit,
        "food_eaten": m.food_eaten,
        "repeat_sign": st.repeat_sign,
        "count_n": st.count_n,
        "jackpot_sp": st.jackpot_sp,
        "lap": st.lap,
    }))
}).or_else(|| {
    // ow2: what the animal earned by rule, and its trails
    let a = w.agents.iter().find(|a| !a.is_pred())?;
    let st = w.ow2.as_ref()?;
    let r = &st.w.rules;
    Some(serde_json::json!({"ow2": st.lives.get(&a.id)?.m, "modules": ow2::MOD_NAMES, "herald": format!("{:?}", r.herald), "sector": r.sector,
        "dir0": r.dir0, "levels": (0..6).map(|j| r.level(j)).collect::<Vec<_>>()}))
}).unwrap_or(serde_json::Value::Null);
(gi, e, good, toxic, alive, energy, by_sp, rich, std::mem::take(&mut w.visits), tr, good_after, tau, pmax, hid_idx, n_neurons, rec_steps, od, hid_info, wend, ow_json)
}).collect();
if let Some(ref rf) = record {
let mut txt = String::new();
for r in &res {
let head = serde_json::json!({"lineage": gl[r.0].0, "genome": gl[r.0].1, "episode": r.1, "seed": seed0.wrapping_add(r.1 as u32),
"learning": !learning_off, "patch_tau": r.11, "pmax": r.12, "hid_idx": r.13, "hid_info": r.17, "n_neurons": r.14, "steps": r.15});
txt += &head.to_string(); txt.push('\n');
}
fs::write(rf, txt).expect("cannot write --record");
}
if let Some(ref wf) = weights_end {
let mut txt = String::new();
for r in &res {
txt += &serde_json::json!({"lineage": gl[r.0].0, "episode": r.1, "learning": !learning_off, "syn": r.18}).to_string(); txt.push('\n');
}
fs::write(wf, txt).expect("cannot write --weights-end");
}
if let Some(ref tf) = trace {
let mut txt = String::new();
for r in &res {
let head = serde_json::json!({"lineage": gl[r.0].0, "genome": gl[r.0].1, "episode": r.1, "seed": seed0.wrapping_add(r.1 as u32),
"learning": !learning_off, "W": p.w, "states": w_states(&p), "samples": r.9});
txt += &head.to_string(); txt.push('\n');
}
fs::write(tf, txt).expect("cannot write --trace");
}
if let Some(ref ev) = events {
let mut txt = String::new();
for r in &res {
for v in &r.8 {
let mut j = serde_json::to_value(v).unwrap();
j["lineage"] = serde_json::json!(gl[r.0].0); j["genome"] = serde_json::json!(gl[r.0].1);
j["episode"] = serde_json::json!(r.1); j["seed"] = serde_json::json!(seed0.wrapping_add(r.1 as u32));
j["learning"] = serde_json::json!(!learning_off);
txt += &j.to_string(); txt.push('\n');
}
}
fs::write(ev, txt).expect("cannot write --events");
}
for (gi, (name, k, _)) in gl.iter().enumerate() {
let mine: Vec<_> = res.iter().filter(|r| r.0 == gi).collect();
let net: Vec<i64> = mine.iter().map(|r| r.2 as i64 - r.3 as i64).collect();
let good: u32 = mine.iter().map(|r| r.2).sum();
let toxic: u32 = mine.iter().map(|r| r.3).sum();
let nn = mine.len().max(1) as f64;
println!("{}", serde_json::json!({"lineage": name, "genome": k, "episodes": mine.len(), "good": good as f64 / nn, "toxic": toxic as f64 / nn,
"net": net.iter().sum::<i64>() as f64 / nn, "toxic_share": if good + toxic > 0 { toxic as f64 / (good + toxic) as f64 } else { 0.0 },
"net_per_episode": net,
"good_after_per_episode": mine.iter().map(|r| r.10).collect::<Vec<u32>>(), "count_from": count_from,
"patch_tau_per_episode": mine.iter().map(|r| r.11).collect::<Vec<f64>>(),
"rich": mine.iter().map(|r| r.7 as f64).sum::<f64>() / nn,
"energy": mine.iter().map(|r| r.5).sum::<f64>() / nn, "energy_per_episode": mine.iter().map(|r| r.5).collect::<Vec<f64>>(),
"od_per_episode": mine.iter().map(|r| r.16.clone()).collect::<Vec<serde_json::Value>>(),
"ow_per_episode": mine.iter().map(|r| r.19.clone()).collect::<Vec<serde_json::Value>>(),
"meals_by_species": (0..species.len()).map(|i| mine.iter().map(|r| r.6[i] as f64).sum::<f64>() / nn).collect::<Vec<f64>>(), "agents": mine.iter().map(|r| r.4).sum::<f64>() / nn, "learning": !learning_off, "learn_freeze_at": p.learn_freeze_at}));
}
}
Command::View { dir, port } => {
if !dir.exists() {
eprintln!("Directory {:?} does not exist.", dir);
std::process::exit(1);
}
serve_viewer(&dir, port);
}
}
}
fn serve_viewer(dir: &Path, port: u16) {
let addr = format!("127.0.0.1:{}", port);
let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
eprintln!("Failed to bind {}: {}", addr, e);
std::process::exit(1);
});
eprintln!("Serving Whisker Orchard Viewer at http://{}/ (directory: {:?})", addr, dir);
eprintln!("Press Ctrl+C to stop.");
for stream in listener.incoming().flatten() {
let mut s = stream;
let mut buf = [0u8; 4096];
let n = match s.read(&mut buf) {
Ok(n) if n > 0 => n,
_ => continue,
};
let req = String::from_utf8_lossy(&buf[..n]);
let path_part = req.lines().next()
.and_then(|l| l.split_whitespace().nth(1))
.unwrap_or("/")
.split('?').next().unwrap_or("/");
let (status, ctype, body): (&str, &str, Vec<u8>) = if path_part == "/" || path_part == "/viewer.html" {
("200 OK", "text/html; charset=utf-8", VIEWER_HTML.as_bytes().to_vec())
} else {
let fname = path_part.trim_start_matches('/');
let safe = !fname.is_empty()
&& !fname.contains("..")
&& !fname.contains('/')
&& !fname.contains('\\')
&& fname.ends_with(".json");
if safe {
let fp = dir.join(fname);
match fs::read(&fp) {
Ok(bytes) => ("200 OK", "application/json; charset=utf-8", bytes),
Err(_) => ("404 Not Found", "text/plain", b"Not found".to_vec()),
}
} else {
("404 Not Found", "text/plain", b"Not found".to_vec())
}
};
let header = format!(
"HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
status, ctype, body.len()
);
let _ = s.write_all(header.as_bytes());
let _ = s.write_all(&body);
}
}

/// The 1D track's state centres (x) and species, for the trace header (same layout as World::make_track)
fn w_states(p: &Params) -> serde_json::Value {
let n = p.track_states;
if n == 0 { return serde_json::json!([]); }
let len = p.w / n as f64;
serde_json::json!((0..n).map(|k| serde_json::json!({"x": (k as f64 + 0.5) * len, "sp": k % 3})).collect::<Vec<_>>())
}
