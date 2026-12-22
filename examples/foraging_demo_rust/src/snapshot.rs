use crate::genome::{FoundersFile, Genome};
use crate::params::{Params, TreeOverrides, TreeSpecies, NOUT};
use crate::rng::Mulberry32;
use crate::world::{Habitat, HistorySample, Lineage, Pellet, Rock, Tree, World};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
/// Compact 3D brain & connectome payload for instant visualization in `viewer.html`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BrainViz {
pub n: usize,
pub x: Vec<f32>,
pub y: Vec<f32>,
pub z: Vec<f32>,
pub role: Vec<u8>,
pub io: Vec<i32>,
pub typ: Vec<i32>,
pub sign: Vec<i8>,
pub tx: Vec<u8>,
pub pre: Vec<usize>,
pub post: Vec<usize>,
pub w: Vec<i16>,
pub w0: Vec<i16>,
pub plastic: Vec<u8>,
pub nx: Vec<f32>,
pub ny: Vec<f32>,
pub nz: Vec<f32>,
pub np: Vec<i32>,
pub cx_integ: usize,
pub cx_indir: f64,
pub cx_recur: usize,
pub n_da: usize,
pub n_ach: usize,
pub n_ht: usize,
pub n_plastic: usize,
pub n_changed: usize,
}
/// Exact per-agent dynamic state so Rust can stop & resume losslessly.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentRustState {
pub clock_ph: f64,
pub eat_cd: f64,
pub good: f64,
pub bad: f64,
pub bump: f64,
pub dopa: f64,
pub last_fwd: f64,
pub poisoned: u32,
pub pending: Vec<(f64, f64)>,
#[serde(default)]
pub drains: Vec<f64>,
pub gut: Vec<(f64, usize, Option<TreeOverrides>)>,
pub da_base: Option<f64>,
pub ach_base: Option<f64>,
pub ht_base: Option<f64>,
pub da: f64,
pub ach: f64,
pub ht: f64,
/// full spiking state of the network (membranes, synaptic currents, delay lines, counters, adaptation)
pub net_state: crate::lif::NetState,
/// current integer thresholds (homeostasis and serotonin)
pub net_thr: Vec<i16>,
pub net_w: Vec<i16>,
pub mot: [f64; NOUT],
pub w_hit: [f64; 4],
pub w_f: [u8; 4],
pub syn_w: Vec<i16>,
pub syn_wf: Vec<f32>,
pub thr_f: Vec<f32>,
pub elig: Vec<f32>,
pub avg: Vec<f32>,
pub brain: BrainViz,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RustWorldState {
pub rng_state: u32,
pub toxic_sp: Option<usize>,
pub toxic_start: f64,
pub next_rep: f64,
pub stillborn: u64,
pub meals: u64,
pub toxic_meals: u64,
/// rule epochs: the current rule and the meals of its rich species
#[serde(default)]
pub rule: Option<crate::world::Rule>,
#[serde(default)]
pub rich_meals: u64,
pub founders: FoundersFile,
/// representative genome of each species (lineage id, genome), as drawn at the last redraw
#[serde(default)]
pub reps: Vec<(u32, Genome)>,
pub agents_extra: Vec<AgentRustState>,
}
/// Compatible with `Whisker Orchard.html`'s v3 save JSON, plus `rust_state`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedAgent {
pub id: u64,
pub x: f64,
pub y: f64,
pub ang: f64,
pub energy: f64,
pub age: f64,
pub gen: u32,
pub lineage: u32,
pub parent: u64,
#[serde(default)]
pub parent2: u64,
#[serde(default)]
pub mate_cd: f64,
#[serde(default)]
pub kids: u32,
#[serde(default)]
pub eaten: u32,
#[serde(default)]
pub kills: u32,
#[serde(default)]
pub frozen: bool,
#[serde(default)]
pub immortal: bool,
pub g: Genome,
pub dev_seed: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotV3 {
pub v: u32,
#[serde(rename = "P")]
pub p: Params,
pub species: Vec<TreeSpecies>,
pub t: f64,
pub seed: u32,
pub births: u64,
pub deaths: u64,
#[serde(default)] pub reseeds: u64,
#[serde(default)] pub sex_births: u64,
#[serde(default)] pub hybrids: u64,
#[serde(default)] pub kills: u64,
pub next_agent: u64,
pub next_lineage: u32,
pub trees: Vec<Tree>,
#[serde(default)] pub habitat: Option<Habitat>,
#[serde(default)] pub seedlings: u64,
#[serde(default)] pub carried: u64,
#[serde(default)] pub tree_deaths: u64,
pub rocks: Vec<Rock>,
pub pellets: Vec<Pellet>,
pub lineages: Vec<Lineage>,
#[serde(default)] pub n_species: u32,
pub agents: Vec<SavedAgent>,
#[serde(default)] pub history: Vec<HistorySample>,
#[serde(default, skip_serializing_if = "Option::is_none")]
pub rust_state: Option<RustWorldState>,
}
pub fn world_to_snapshot(w: &World) -> SnapshotV3 {
let mut agents = Vec::with_capacity(w.agents.len());
let mut agents_extra = Vec::with_capacity(w.agents.len());
let r3 = |v: f64| -> f32 { ((v * 1000.0).round() / 1000.0) as f32 };
for a in &w.agents {
agents.push(SavedAgent {
id: a.id, x: a.x, y: a.y, ang: a.ang, energy: a.energy, age: a.age,
gen: a.gen, lineage: a.lineage, parent: a.parent, parent2: a.parent2,
mate_cd: a.mate_cd, kids: a.kids, eaten: a.eaten, kills: a.kills,
frozen: a.frozen, immortal: a.immortal, g: a.g.clone(), dev_seed: a.dev_seed,
});
let brain = BrainViz {
n: a.tis.n,
x: a.tis.x.iter().map(|&v| r3(v)).collect(),
y: a.tis.y.iter().map(|&v| r3(v)).collect(),
z: a.tis.z.iter().map(|&v| r3(v)).collect(),
role: a.tis.role.clone(),
io: a.tis.io.clone(),
typ: a.tis.typ.clone(),
sign: a.tis.sign.clone(),
tx: a.tis.tx.clone(),
pre: a.tis.syn.pre.clone(),
post: a.tis.syn.post.clone(),
w: a.tis.syn.w.clone(),
w0: a.w0tis.clone(),
plastic: a.tis.syn.plastic.clone(),
nx: a.tis.nodes.x.iter().map(|&v| r3(v)).collect(),
ny: a.tis.nodes.y.iter().map(|&v| r3(v)).collect(),
nz: a.tis.nodes.z.iter().map(|&v| r3(v)).collect(),
np: a.tis.nodes.parent.clone(),
cx_integ: a.cx.integ,
cx_indir: a.cx.indir,
cx_recur: a.cx.recur,
n_da: a.net.da.len(),
n_ach: a.net.ach.len(),
n_ht: a.net.ht.len(),
n_plastic: a.net.plastic.len(),
n_changed: a.changed_syn(),
};
agents_extra.push(AgentRustState {
clock_ph: a.clock_ph, eat_cd: a.eat_cd, good: a.good, bad: a.bad, bump: a.bump,
dopa: a.dopa, last_fwd: a.last_fwd, poisoned: a.poisoned,
pending: a.pending.clone(), drains: a.drains.clone(), gut: a.gut.clone(),
da_base: a.rt.da_base, ach_base: a.rt.ach_base, ht_base: a.rt.ht_base,
da: a.rt.da, ach: a.rt.ach, ht: a.rt.ht,
net_state: a.st.clone(), net_thr: a.net.thr.clone(), net_w: a.net.w.clone(), mot: a.rt.mot, w_hit: a.w_hit, w_f: a.w_f,
syn_w: a.tis.syn.w.clone(),
syn_wf: a.net.wf.clone(),
thr_f: a.net.thr_f.clone(),
elig: a.net.elig.clone(),
avg: a.st.avg.clone(),
brain,
});
}
let mut lineages: Vec<Lineage> = w.lineages.values().cloned().collect();
lineages.sort_by_key(|l| l.id);
SnapshotV3 {
v: 3,
p: w.p.clone(),
species: w.species.clone(),
t: w.t,
seed: w.seed,
births: w.births,
deaths: w.deaths,
reseeds: w.reseeds,
sex_births: w.sex_births,
hybrids: w.hybrids,
kills: w.kills,
next_agent: w.next_agent,
next_lineage: w.next_lineage,
trees: w.trees.clone(),
habitat: w.habitat.clone(),
seedlings: w.seedlings,
carried: w.carried,
tree_deaths: w.tree_deaths,
rocks: w.rocks.clone(),
pellets: w.pellets.clone(),
lineages,
n_species: w.n_species,
agents,
history: w.history.clone(),
rust_state: Some(RustWorldState {
rng_state: w.rng.state,
toxic_sp: w.toxic_sp,
toxic_start: w.toxic_start,
next_rep: w.next_rep,
stillborn: w.stillborn,
meals: w.meals,
toxic_meals: w.toxic_meals,
rule: w.rule.clone(),
rich_meals: w.rich_meals,
founders: w.founders.clone(),
reps: w.lineages.values().filter_map(|l| l.rep.as_ref().map(|g| (l.id, g.clone()))).collect(),
agents_extra,
}),
}
}
pub fn snapshot_to_world(snap: SnapshotV3, fallback_founders: FoundersFile) -> World {
let founders = snap.rust_state.as_ref().map(|rs| rs.founders.clone()).unwrap_or(fallback_founders);
let mut w = World::from_empty(snap.seed, snap.p, snap.species, founders);
w.t = snap.t;
w.births = snap.births;
w.deaths = snap.deaths;
w.reseeds = snap.reseeds;
w.sex_births = snap.sex_births;
w.hybrids = snap.hybrids;
w.kills = snap.kills;
w.next_agent = snap.next_agent;
w.next_lineage = snap.next_lineage;
w.trees = snap.trees;
w.habitat = snap.habitat;
if w.habitat.is_none() { w.p.habitat_on = false; }
w.seedlings = snap.seedlings;
w.carried = snap.carried;
w.tree_deaths = snap.tree_deaths;
w.rocks = snap.rocks;
w.pellets = snap.pellets.into_iter().map(|mut p| {
p.r = 3.0 + (p.e.sqrt() * 0.4).min(4.0);
p.dead = false;
p
}).collect();
w.n_species = snap.n_species;
w.history = snap.history;
for mut l in snap.lineages {
l.founder.ensure_cache();
w.lineages.insert(l.id, l);
}
// Rebuild agents (deterministically re-developing from genome + dev_seed, then restoring learned weights)
let extra_opt = snap.rust_state.as_ref().map(|rs| &rs.agents_extra);
for (idx, sa) in snap.agents.into_iter().enumerate() {
let mut a = w.build_agent(sa.g, sa.x, sa.y, sa.lineage, sa.energy, Some(sa.dev_seed));
a.id = sa.id;
a.ang = sa.ang;
a.age = sa.age;
a.gen = sa.gen;
a.parent = sa.parent;
a.parent2 = sa.parent2;
a.mate_cd = sa.mate_cd;
a.kids = sa.kids;
a.eaten = sa.eaten;
a.kills = sa.kills;
a.frozen = sa.frozen;
a.immortal = sa.immortal;
if let Some(extras) = extra_opt {
if let Some(ex) = extras.get(idx) {
a.clock_ph = ex.clock_ph;
a.eat_cd = ex.eat_cd;
a.good = ex.good;
a.bad = ex.bad;
a.bump = ex.bump;
a.dopa = ex.dopa;
a.last_fwd = ex.last_fwd;
a.poisoned = ex.poisoned;
a.pending = ex.pending.clone();
a.drains = ex.drains.clone();
a.gut = ex.gut.clone();
a.rt.da_base = ex.da_base;
a.rt.ach_base = ex.ach_base;
a.rt.ht_base = ex.ht_base;
a.rt.da = ex.da;
a.rt.ach = ex.ach;
a.rt.ht = ex.ht;
a.rt.mot = ex.mot;
a.w_hit = ex.w_hit;
a.w_f = ex.w_f;
if ex.net_state.v.len() == a.st.v.len() { a.st = ex.net_state.clone(); }
if ex.net_thr.len() == a.net.thr.len() { a.net.thr = ex.net_thr.clone(); }
if ex.syn_w.len() == a.tis.syn.w.len() {
a.tis.syn.w = ex.syn_w.clone();
}
if ex.syn_wf.len() == a.net.wf.len() {
a.net.wf = ex.syn_wf.clone();
if ex.net_w.len() == a.net.w.len() { a.net.w = ex.net_w.clone(); } else { for k in 0..a.net.w.len() { a.net.w[k] = a.net.wf[k].round() as i16; } }
}
if ex.thr_f.len() == a.net.thr_f.len() {
a.net.thr_f = ex.thr_f.clone();
}
if ex.elig.len() == a.net.elig.len() {
a.net.elig = ex.elig.clone();
}
if ex.avg.len() == a.st.avg.len() {
a.st.avg = ex.avg.clone();
}
}
}
w.agents.push(a);
}
let rs_reps = snap.rust_state.as_ref().map(|rs| rs.reps.clone());
if let Some(rs) = snap.rust_state {
w.rng = Mulberry32::new(rs.rng_state);
w.toxic_sp = rs.toxic_sp;
w.toxic_start = rs.toxic_start;
w.next_rep = rs.next_rep;
w.stillborn = rs.stillborn;
w.meals = rs.meals;
w.toxic_meals = rs.toxic_meals;
w.rule = rs.rule;
w.rich_meals = rs.rich_meals;
} else {
w.rng = Mulberry32::new(w.seed.wrapping_add(w.t.floor() as u32));
w.next_rep = 0.0;
}
w.next_agent = snap.next_agent;
// species representatives: as saved (exact resume), else drawn anew
let mut have_reps = false;
if let Some(rs) = &rs_reps { for (id, g) in rs { if let Some(l) = w.lineages.get_mut(id) { let mut g = g.clone(); g.ensure_cache(); l.rep = Some(g); have_reps = true; } } }
if !have_reps { w.redraw_reps(); }
w
}
// ---------- Manifest & Adaptive ~10 Evenly Spaced Snapshot Manager ----------
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifestEntry {
pub file: String,
pub t: f64,
pub agents: usize,
pub predators: usize,
pub species: usize,
pub trees: usize,
pub fruit: u64,
pub births: u64,
pub deaths: u64,
pub kills: u64,
pub mean_syn: f64,
pub mean_integ: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
pub version: u32,
pub seed: u32,
pub target_snapshots: usize,
pub latest_t: f64,
pub snapshots: Vec<ManifestEntry>,
}
pub struct SnapshotManager {
pub out_dir: PathBuf,
pub target_count: usize,
pub min_interval: f64,
pub fixed_step: Option<f64>,
pub next_capture_t: f64,
pub entries: Vec<ManifestEntry>,
pub seed: u32,
seq: u64,
}
impl SnapshotManager {
pub fn new(
out_dir: PathBuf,
target_count: usize,
min_interval: f64,
planned_end_t: Option<f64>,
seed: u32,
existing_up_to: Option<f64>,
) -> Result<Self, String> {
fs::create_dir_all(&out_dir).map_err(|e| format!("create_dir_all {:?}: {}", out_dir, e))?;
let target_count = target_count.max(2);
let mut entries = Vec::new();
let mut seq = 0u64;
// If resuming in an existing output directory, preserve snapshots <= resumed time.
let mpath = out_dir.join("manifest.json");
if let Some(up_to) = existing_up_to {
if mpath.exists() {
if let Ok(txt) = fs::read_to_string(&mpath) {
if let Ok(m) = serde_json::from_str::<Manifest>(&txt) {
for e in m.snapshots {
if e.t <= up_to + 1e-6 && out_dir.join(&e.file).exists() {
entries.push(e);
} else {
// Resuming from an earlier snapshot in the same folder rolls the timeline back: later snapshots are removed
eprintln!("Removing {} (t = {:.1} s, later than the resume point)", e.file, e.t);
let _ = fs::remove_file(out_dir.join(&e.file));
}
}
// continue numbering after the highest file number in the folder, so names never repeat
seq = existing_max_seq(&out_dir);
}
}
}
}
// the timeline starts at the first kept snapshot, or at the resume point in a new folder
let t0 = entries.first().map(|e| e.t).or(existing_up_to).unwrap_or(0.0);
let fixed_step = planned_end_t.map(|end_t| ((end_t - t0).max(0.1)) / ((target_count - 1) as f64));
let next_capture_t = if let Some(last) = entries.last() {
if let Some(step) = fixed_step {
last.t + step
} else {
let span = (last.t - t0).max(0.0);
let dt = min_interval.max(span / (2.0 * (target_count - 1) as f64));
last.t + dt
}
} else {
0.0
};
Ok(Self {
out_dir,
target_count,
min_interval: min_interval.max(1.0),
fixed_step,
next_capture_t,
entries,
seed,
seq,
})
}
pub fn maybe_save(&mut self, w: &World) -> Result<bool, String> {
if w.t + 1e-6 < self.next_capture_t {
return Ok(false);
}
self.save_now(w, false)?;
Ok(true)
}
pub fn save_now(&mut self, w: &World, is_final: bool) -> Result<PathBuf, String> {
// Avoid duplicating an identical timestamp
if let Some(last) = self.entries.last() {
if (w.t - last.t).abs() < 1e-3 {
return Ok(self.out_dir.join(&last.file));
}
}
self.seq += 1;
let filename = format!("snap_{:04}_t{:07}.json", self.seq, (w.t * 10.0).round() as u64);
let path = self.out_dir.join(&filename);
let tmp = self.out_dir.join(format!("{}.tmp", filename));
let snap = world_to_snapshot(w);
let json = serde_json::to_string(&snap).map_err(|e| e.to_string())?;
fs::write(&tmp, json).map_err(|e| format!("write {:?}: {}", tmp, e))?;
fs::rename(&tmp, &path).map_err(|e| format!("rename {:?}: {}", path, e))?;
let n = w.agents.len();
let pred = w.agents.iter().filter(|a| a.is_pred()).count();
let sp_alive = w.lineages.values().filter(|l| l.alive > 0).count();
let fruit: u64 = w.trees.iter().map(|t| t.fruit.floor().max(0.0) as u64).sum();
let mean_syn = if n > 0 { w.agents.iter().map(|a| a.net.e as f64).sum::<f64>() / (n as f64) } else { 0.0 };
let mean_integ = if n > 0 { w.agents.iter().map(|a| a.cx.integ as f64).sum::<f64>() / (n as f64) } else { 0.0 };
self.entries.push(ManifestEntry {
file: filename,
t: w.t,
agents: n,
predators: pred,
species: sp_alive,
trees: w.trees.len(),
fruit,
births: w.births,
deaths: w.deaths,
kills: w.kills,
mean_syn,
mean_integ,
});
// Prune interior snapshot with smallest merged gap (t[i+1] - t[i-1]) to stay at target_count
while self.entries.len() > self.target_count {
let mut best_i = 1usize;
let mut best_gap = f64::INFINITY;
for i in 1..(self.entries.len() - 1) {
let merged_gap = self.entries[i + 1].t - self.entries[i - 1].t;
if merged_gap < best_gap {
best_gap = merged_gap;
best_i = i;
}
}
let removed = self.entries.remove(best_i);
let _ = fs::remove_file(self.out_dir.join(&removed.file));
}
// Compute next scheduled capture time
let t0 = self.entries.first().map(|e| e.t).unwrap_or(0.0);
if let Some(step) = self.fixed_step {
self.next_capture_t = w.t + step;
} else {
let span = (w.t - t0).max(0.0);
let adaptive = span / (2.0 * (self.target_count - 1) as f64);
self.next_capture_t = w.t + self.min_interval.max(adaptive);
}
self.write_manifest(w.t)?;
if is_final {
eprintln!(
"Saved final snapshot {} (t = {:.1}s). Total snapshots kept: {}.",
self.entries.last().map(|e| e.file.as_str()).unwrap_or(""),
w.t,
self.entries.len()
);
}
Ok(path)
}
fn write_manifest(&self, latest_t: f64) -> Result<(), String> {
let m = Manifest {
version: 1,
seed: self.seed,
target_snapshots: self.target_count,
latest_t,
snapshots: self.entries.clone(),
};
let mpath = self.out_dir.join("manifest.json");
let tmp = self.out_dir.join("manifest.json.tmp");
let txt = serde_json::to_string_pretty(&m).map_err(|e| e.to_string())?;
fs::write(&tmp, txt).map_err(|e| e.to_string())?;
fs::rename(&tmp, &mpath).map_err(|e| e.to_string())?;
Ok(())
}
}
fn existing_max_seq(dir: &Path) -> u64 {
let mut mx = 0u64;
if let Ok(rd) = fs::read_dir(dir) {
for e in rd.flatten() {
let name = e.file_name().to_string_lossy().to_string();
if let Some(rest) = name.strip_prefix("snap_") {
if let Some(num) = rest.split('_').next() { if let Ok(v) = num.parse::<u64>() { mx = mx.max(v); } }
}
}
}
mx
}
pub fn resolve_resume_path(target: &str, out_dir: &Path) -> Result<PathBuf, String> {
if target == "latest" {
let mpath = out_dir.join("manifest.json");
let txt = fs::read_to_string(&mpath)
.map_err(|e| format!("cannot read {:?} for --resume latest: {}", mpath, e))?;
let m: Manifest = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
let last = m.snapshots.last().ok_or("manifest has no snapshots")?;
return Ok(out_dir.join(&last.file));
}
let p = PathBuf::from(target);
if p.exists() {
Ok(p)
} else {
let in_out = out_dir.join(target);
if in_out.exists() {
Ok(in_out)
} else {
Err(format!("snapshot not found: {}", target))
}
}
}
pub fn load_snapshot(path: &Path) -> Result<SnapshotV3, String> {
let txt = fs::read_to_string(path).map_err(|e| format!("read {:?}: {}", path, e))?;
serde_json::from_str(&txt).map_err(|e| format!("parse {:?}: {}", path, e))
}

#[cfg(test)]
mod tests {
use super::*;
use crate::genome::default_founders;
use crate::params::{default_species, Params};
fn new_world(seed: u32) -> World { World::new(seed, Params::default(), default_species(), default_founders()) }
fn state(w: &World) -> String { serde_json::to_string(&world_to_snapshot(w)).unwrap() }
#[test]
fn same_seed_same_world() {
let (mut a, mut b) = (new_world(3), new_world(3));
for _ in 0..120 { a.tick(); b.tick(); }
assert_eq!(state(&a), state(&b));
}
#[test]
fn resume_from_a_snapshot_is_exact() {
let mut a = new_world(4);
for _ in 0..90 { a.tick(); }
let snap: SnapshotV3 = serde_json::from_str(&state(&a)).unwrap();
let mut b = snapshot_to_world(snap, default_founders());
assert_eq!(state(&a), state(&b));
for _ in 0..90 { a.tick(); b.tick(); }
assert_eq!(state(&a), state(&b));
}
#[test]
fn resume_with_rule_epochs_is_exact() {
let mut p = Params::default();
p.rule_epoch = 1.0;
p.reward_by_energy = true;
let mut a = World::new(6, p, default_species(), default_founders());
for _ in 0..90 { a.tick(); }
assert!(a.rule.is_some());
let snap: SnapshotV3 = serde_json::from_str(&state(&a)).unwrap();
let mut b = snapshot_to_world(snap, default_founders());
assert_eq!(state(&a), state(&b));
for _ in 0..90 { a.tick(); b.tick(); }
assert_eq!(state(&a), state(&b));
}
#[test]
fn thread_count_does_not_change_the_result() {
let run = |threads: usize| { let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap(); pool.install(|| { let mut w = new_world(5); for _ in 0..90 { w.tick(); } state(&w) }) };
assert_eq!(run(1), run(3));
}
}
