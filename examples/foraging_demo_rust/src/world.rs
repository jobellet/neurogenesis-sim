use crate::dev::develop;
use crate::genome::{crossover, gen_dist, gradient_genome, mutate, FoundersFile, Genome};
use crate::lif::{compile_net, new_net_state, run_brain_push, BrainRuntime, Net, NetState, PlasticityCfg};
use crate::params::{Params, TreeOverrides, TreeSpecies, DT, NIN, SEE0, TASTE0};
use crate::rng::Mulberry32;
use crate::tissue::{BrainStats, Tissue};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;
const CELL: f64 = 64.0;
const MAXOBJ_R: f64 = 60.0;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Tree {
pub x: f64,
pub y: f64,
pub sp: usize,
pub r: f64,
pub r_max: f64,
pub age: f64,
pub life: f64,
pub fruit: f64,
#[serde(default)]
pub own: Option<TreeOverrides>,
#[serde(skip)]
pub dead: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rock {
pub x: f64,
pub y: f64,
pub r: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pellet {
pub x: f64,
pub y: f64,
pub e: f64,
pub meat: bool,
#[serde(skip)]
pub r: f64,
#[serde(skip)]
pub dead: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Habitat {
pub th: f64,
pub bumps: Vec<[f64; 4]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Lineage {
pub id: u32,
pub name: String,
pub hue: f64,
pub born: f64,
pub founder: Genome,
pub peak: usize,
pub alive: usize,
pub max_gen: u32,
pub parent: u32,
pub root: String,
pub diet: String,
#[serde(skip)]
pub rep: Option<Genome>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistorySample {
pub t: f64,
pub n: usize,
pub pred: usize,
pub prey: usize,
pub by: BTreeMap<u32, usize>,
pub fruit: u64,
pub tr: Vec<usize>,
pub pellets: usize,
pub e: f64,
pub syn: f64,
pub gen: f64,
pub integ: f64,
pub indir: f64,
pub recur: f64,
pub da: f64,
pub learn: f64,
}
#[derive(Clone, Copy, Debug)]
pub enum StaticRef {
Tree(usize),
Pellet(usize),
}
pub struct Agent {
pub id: u64,
pub x: f64,
pub y: f64,
pub ang: f64,
pub r: f64,
pub energy: f64,
pub age: f64,
pub gen: u32,
pub lineage: u32,
pub parent: u64,
pub parent2: u64,
pub eat_cd: f64,
pub mate_cd: f64,
pub kills: u32,
pub good: f64,
pub bad: f64,
pub bump: f64,
pub dopa: f64,
pub kids: u32,
pub eaten: u32,
pub poisoned: u32,
/// patch task: attempts made (hits and misses)
pub tries: u32,
pub visit_count: u32,
pub visit_t_in: f64,
pub visit_meals_in: u32,
pub visit_tries_in: u32,
pub visit_force_mode: u8,
pub visit_force_chg: bool,
pub prev_visit_forced: bool,
pub frozen: bool,
pub immortal: bool,
pub dead: bool,
pub clock_ph: f64,
pub last_fwd: f64,
/// time of the last fruit meal of each species (rule family "sequence")
pub meal_t: Vec<f64>,
/// fruit meals of each species, and the energy of all meals (toxic ones negative); read by `micro`
pub sp_meals: Vec<u32>,
pub food_e: f64,
/// meals made rich by the rule ("rich", or "sequence" when safe)
pub rich_meals: u32,
/// running mean of good-meal signals (rewardRpe)
pub meal_avg: f64,
pub pending: Vec<(f64, f64)>,
pub gut: Vec<(f64, usize, Option<TreeOverrides>)>,
pub inp: [f64; NIN],
pub w_hit: [f64; 4],
pub w_f: [u8; 4],
pub g: Genome,
pub dev_seed: u32,
pub tis: Tissue,
pub w0tis: Vec<i16>,
pub cx: BrainStats,
pub net: Net,
pub st: NetState,
pub rt: BrainRuntime,
}
impl Agent {
#[inline]
pub fn is_pred(&self) -> bool {
self.g.is_pred()
}
pub fn changed_syn(&self) -> usize {
let w = &self.tis.syn.w;
let pl = &self.tis.syn.plastic;
if self.w0tis.len() != w.len() { return 0; }
let mut c = 0usize;
for k in 0..w.len() {
if pl[k] != 0 {
let d = (w[k] as i32 - self.w0tis[k] as i32).abs();
let thr = ((self.w0tis[k] as f64).abs() * 0.1).max(20.0) as i32;
if d > thr { c += 1; }
}
}
c
}
}
/// Zero-allocation reusable spatial hash grid.
pub struct SpatialGrid {
cols: usize,
rows: usize,
cells: Vec<Vec<u32>>,
}
impl SpatialGrid {
pub fn new() -> Self {
Self { cols: 0, rows: 0, cells: Vec::new() }
}
pub fn prepare(&mut self, w: f64, h: f64) {
let cols = (w / CELL).ceil() as usize + 1;
let rows = (h / CELL).ceil() as usize + 1;
let n = cols * rows;
if self.cells.len() != n {
self.cols = cols;
self.rows = rows;
self.cells = vec![Vec::new(); n];
} else {
for c in &mut self.cells {
c.clear();
}
}
}
#[inline]
pub fn insert(&mut self, x: f64, y: f64, tag: u32) {
let cx = ((x / CELL).floor() as isize).clamp(0, (self.cols as isize) - 1) as usize;
let cy = ((y / CELL).floor() as isize).clamp(0, (self.rows as isize) - 1) as usize;
self.cells[cy * self.cols + cx].push(tag);
}
#[inline]
pub fn query<F: FnMut(u32)>(&self, x: f64, y: f64, r: f64, mut cb: F) {
let x0 = (((x - r) / CELL).floor() as isize).clamp(0, (self.cols as isize) - 1) as usize;
let x1 = (((x + r) / CELL).floor() as isize).clamp(0, (self.cols as isize) - 1) as usize;
let y0 = (((y - r) / CELL).floor() as isize).clamp(0, (self.rows as isize) - 1) as usize;
let y1 = (((y + r) / CELL).floor() as isize).clamp(0, (self.rows as isize) - 1) as usize;
for cy in y0..=y1 {
let row = cy * self.cols;
for cx in x0..=x1 {
for &tag in &self.cells[row + cx] {
cb(tag);
}
}
}
}
}
#[inline] fn tag_tree(i: usize) -> u32 { i as u32 }
#[inline] fn tag_rock(i: usize) -> u32 { (1u32 << 30) | (i as u32) }
#[inline] fn tag_pellet(i: usize) -> u32 { (2u32 << 30) | (i as u32) }
#[inline] fn decode_static(tag: u32) -> (u32, usize) { (tag >> 30, (tag & 0x3FFF_FFFF) as usize) }
/// The rule of one epoch (rule epochs, `Params::rule_epoch`)
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Rule {
/// "species", "rich", "time", "conj" or "timetable"
pub family: String,
/// the species concerned ("species", "rich", "conj")
pub sp: usize,
/// "time" and "conj": bad at night (true) or by day (false)
pub night: bool,
/// index of the epoch
pub epoch: u64,
/// "sequence": species `sp` is rich when a fruit of species `prev` was eaten in the last `rule_seq_window` s, else toxic
#[serde(default)]
pub prev: usize,
}
/// One visit of a state on the 1D track (`trackLog`): what the animal did there, and the rule in force when it left
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Visit {
pub agent: u64,
pub t_in: f64,
pub t_out: f64,
/// index of the state (tree) and its species
pub state: usize,
pub sp: usize,
/// meals during the visit: good (not toxic), toxic, rich
pub good: u32,
pub toxic: u32,
pub rich: u32,
/// the animal tried to eat there (stopped with the eat output on, or, for a scripted policy, wanted to eat), whether or not
/// fruit was left: the choice, apart from what the state had
pub tried: bool,
/// the rule at the time of leaving (family, species, partner `prev`, epoch, day = screen context A)
pub family: String,
pub rule_sp: usize,
pub rule_prev: usize,
pub epoch: u64,
pub day: bool,
#[serde(default)]
pub rule_night: bool,
/// patch task: attempts during the visit (hits and misses) and the p of the state when the animal left (-1 elsewhere)
#[serde(default)]
pub tries: u32,
#[serde(default)]
pub p_out: f64,
}
struct SmellCache {
forager_food: Vec<(f64, f64, f64)>, // (x, y, amt)
pred_meat: Vec<(f64, f64, f64)>, // (x, y, amt)
prey_pos: Vec<(f64, f64, usize)>, // (x, y, agent_idx)
eaters: Vec<(f64, f64, f64, usize)>, // foragers seen eating: (x, y, signal, agent_idx)
}
impl SmellCache {
fn new() -> Self {
Self { forager_food: Vec::new(), pred_meat: Vec::new(), prey_pos: Vec::new(), eaters: Vec::new() }
}
}
struct SenseOut {
inp: [f64; NIN],
w_hit: [f64; 4],
w_f: [u8; 4],
food: Option<StaticRef>,
prey: Option<usize>,
mate: Option<usize>,
}
// Time spent per phase of a step, in nanoseconds (printed by `run` when WO_PROFILE is set).
pub static PROF: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
pub const PROF_NAMES: [&str; 10] = ["trees", "grids", "sense", "brain", "act", "develop (births)", "collisions", "clean+reseed", "sample", "speciate"];
#[inline] fn prof_add(i: usize, t0: std::time::Instant) { PROF[i].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); }
/// Debug counters: stillborn and viable births by (predator, sexual), printed with WO_PROFILE.
pub static SB: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
pub static BN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
pub struct World {
pub p: Params,
pub species: Vec<TreeSpecies>,
pub founders: FoundersFile,
pub rng: Mulberry32,
pub seed: u32,
pub t: f64,
pub trees: Vec<Tree>,
pub rocks: Vec<Rock>,
pub pellets: Vec<Pellet>,
pub agents: Vec<Agent>,
pub lineages: BTreeMap<u32, Lineage>, // ordered by id = order of creation, as a JavaScript Map
pub next_agent: u64,
pub next_lineage: u32,
pub births: u64,
pub deaths: u64,
pub reseeds: u64,
pub sex_births: u64,
pub hybrids: u64,
pub kills: u64,
pub stillborn: u64,
pub meals: u64,
pub toxic_meals: u64,
pub history: Vec<HistorySample>,
pub habitat: Option<Habitat>,
pub seedlings: u64,
pub carried: u64,
pub tree_deaths: u64,
pub n_species: u32,
pub next_rep: f64,
pub toxic_sp: Option<usize>,
pub toxic_start: f64,
/// the rule of the current epoch (rule epochs on), and meals of its rich species
pub rule: Option<Rule>,
pub rich_meals: u64,
/// 1D track (trackStates > 0): visits of states, recorded when trackLog is on (read by `micro --events`)
pub visits: Vec<Visit>,
/// 1D track: per agent id, the state it stands in now: (tree index, time it entered, good, toxic and rich meals at entry)
track_zone: HashMap<u64, (usize, f64, u32, u32, u32, bool)>,
/// patch task: attempts of each animal when it entered its current state
track_tries_in: HashMap<u64, u32>,
/// 1D track, scripted policies "learn1" and "infer": per agent, the epoch and what each species gave in it (-1 toxic, 1 good, 2 rich, 0 unknown)
track_mem: HashMap<u64, (u64, [i8; 3])>,
/// "precond" world: true once neutral Phase 1 has ended and states switched to Phase 2 uniform layout
pub precond_switched: bool,
/// patch task (patchTask): current reward probability and maximum of each state
pub patch_p: Vec<f64>,
pub patch_pmax: Vec<f64>,
/// patch task T4 perturbation current (`i32` per neuron per tick) and optional target next-state `p_max`
pub push_weights: Vec<i32>,
pub push_target_pmax_next: Option<f64>,
grid_s: SpatialGrid,
grid_a: SpatialGrid,
smell: SmellCache,
}
macro_rules! tree_param {
($t:expr, $species:expr, $field:ident) => {
$t.own.as_ref().and_then(|o| o.$field).unwrap_or($species[$t.sp].$field)
};
}
impl World {
pub fn new(seed: u32, mut p: Params, species: Vec<TreeSpecies>, founders: FoundersFile) -> Self {
if let Some(ref w_ov) = founders.world {
p.apply_overrides(w_ov);
}
let mut rng = Mulberry32::new(seed);
let habitat = Some(make_habitat(&mut rng));
let mut w = Self {
p,
species,
founders,
rng,
seed,
t: 0.0,
trees: Vec::new(),
rocks: Vec::new(),
pellets: Vec::new(),
agents: Vec::new(),
lineages: BTreeMap::new(),
next_agent: 1,
next_lineage: 1,
births: 0,
deaths: 0,
reseeds: 0,
sex_births: 0,
hybrids: 0,
kills: 0,
stillborn: 0,
meals: 0,
toxic_meals: 0,
history: Vec::new(),
habitat,
seedlings: 0,
carried: 0,
tree_deaths: 0,
n_species: 0,
next_rep: 0.0,
toxic_sp: None,
toxic_start: 0.0,
rule: None,
rich_meals: 0,
visits: Vec::new(),
track_zone: HashMap::new(),
track_tries_in: HashMap::new(),
track_mem: HashMap::new(),
precond_switched: false,
patch_p: Vec::new(),
patch_pmax: Vec::new(),
push_weights: Vec::new(),
push_target_pmax_next: None,
grid_s: SpatialGrid::new(),
grid_a: SpatialGrid::new(),
smell: SmellCache::new(),
};
let area = w.p.w * w.p.h / 1.6e6;
w.generate_trees((40.0 * area).round() as usize, (6.0 * area).round().max(1.0) as usize, 80.0);
let n_rocks = (7.0 * area).round() as usize;
for _ in 0..n_rocks {
let x = w.rng.range(60.0, w.p.w - 60.0);
let y = w.rng.range(60.0, w.p.h - 60.0);
let r = w.rng.range(18.0, 40.0);
if !w.trees.iter().any(|t| (t.x - x).hypot(t.y - y) < r + 40.0) {
w.rocks.push(Rock { x, y, r });
}
}
let mult = area.sqrt().max(1.0);
let n_lin = w.founders.lineages.len();
for i in 0..n_lin {
let lid = w.founder_lineage(i);
let gs = w.founders.lineages[i].genome_list();
if gs.is_empty() { continue; }
let count = (w.founders.lineages[i].count as f64 * mult).round() as usize;
for k in 0..count {
let x = w.rng.range(30.0, w.p.w - 30.0);
let y = w.rng.range(30.0, w.p.h - 30.0);
w.spawn_at_floor(&gs[k % gs.len()], x, y, lid, false, 0);
}
}
if w.p.track_states > 0 { w.make_track(); }
w.sample();
w
}
/// Current 1D-track state index of `agent_id`, if standing inside one.
pub fn agent_track_state(&self, agent_id: u64) -> Option<usize> {
self.track_zone.get(&agent_id).map(|z| z.0)
}
/// 1D track: ends the visits still open (at the end of a life), so that a stay to the end is recorded too
pub fn track_flush(&mut self) {
let open: Vec<(u64, (usize, f64, u32, u32, u32, bool))> = self.track_zone.drain().collect();
if !self.p.track_log { return; }
for (id, (st, t0, g0, x0, r0, tried)) in open {
let k0 = self.track_tries_in.remove(&id).unwrap_or(0);
let p_out = if self.p.patch_task { self.patch_p.get(st).cloned().unwrap_or(-1.0) } else { -1.0 };
if let Some(a) = self.agents.iter().find(|a| a.id == id) {
let rl = self.rule.clone().unwrap_or_default();
self.visits.push(Visit { agent: id, t_in: t0, t_out: self.t, state: st, sp: self.trees[st].sp,
good: a.eaten - g0, toxic: a.poisoned - x0, rich: a.rich_meals - r0, tried,
family: rl.family, rule_sp: rl.sp, rule_prev: rl.prev, epoch: rl.epoch, day: self.is_day(), rule_night: rl.night,
tries: a.tries - k0, p_out });
}
}
}
/// 1D track: which state each animal stands in; a visit ends when it leaves (recorded if `trackLog`)
fn track_visits(&mut self) {
for i in 0..self.agents.len() {
let a = &self.agents[i];
if a.dead || a.is_pred() { continue; }
let here = self.trees.iter().position(|t| (t.x - a.x).abs() < a.r + t.r + 3.0);
let prev = self.track_zone.get(&a.id).cloned();
if prev.map(|z| Some(z.0)) == Some(here) { continue; }
if let Some((st, t0, g0, x0, r0, tried)) = prev {
if self.p.track_log {
let rl = self.rule.clone().unwrap_or_default();
let day = self.is_day();
let k0 = self.track_tries_in.get(&a.id).cloned().unwrap_or(0);
let p_out = if self.p.patch_task { self.patch_p.get(st).cloned().unwrap_or(-1.0) } else { -1.0 };
self.visits.push(Visit { agent: a.id, t_in: t0, t_out: self.t, state: st, sp: self.trees[st].sp,
good: a.eaten - g0, toxic: a.poisoned - x0, rich: a.rich_meals - r0, tried,
family: rl.family, rule_sp: rl.sp, rule_prev: rl.prev, epoch: rl.epoch, day, rule_night: rl.night,
tries: a.tries - k0, p_out });
}
self.track_zone.remove(&a.id);
self.track_tries_in.remove(&a.id);
let ai = &mut self.agents[i];
ai.prev_visit_forced = ai.visit_force_mode != 0 && ai.visit_force_chg;
ai.visit_force_mode = 0;
ai.visit_force_chg = false;
}
if let Some(st) = here {
if self.p.patch_task { self.agents[i].eat_cd = self.p.patch_isi; }
{
let ai = &mut self.agents[i];
ai.visit_count += 1;
ai.visit_t_in = self.t;
ai.visit_meals_in = ai.eaten;
ai.visit_tries_in = ai.tries;
ai.visit_force_chg = false;
ai.visit_force_mode = if self.p.patch_task && self.p.patch_force {
let u = Mulberry32::new(crate::rng::fmix32(self.seed ^ 0xF02C_E117 ^ ai.visit_count)).next_f64();
if u < 0.25 { 1 } else if u < 0.50 { 2 } else { 0 }
} else { 0 };
}
let a = &self.agents[i];
self.track_zone.insert(a.id, (st, self.t, a.eaten, a.poisoned, a.rich_meals, false));
self.track_tries_in.insert(a.id, a.tries);
}
}
}
/// 1D track: the states replace the orchard (trees at equal spacing on the middle line, species 0, 1, 2, ...; no rocks);
/// every animal is put on the line, facing forward, at a random place. The 2D orchard drawn before is dropped (its random
/// numbers were drawn, so the animal's development and the rules are those of the same seed).
fn precond_pair(seed: u32, nsp: usize) -> (usize, usize, usize) {
let mut pr = Mulberry32::new(seed ^ 0x00a5_50c1);
let a = pr.rint(nsp);
let k = pr.rint(nsp.max(2) - 1);
let b = if k >= a { k + 1 } else { k };
let c = (0..nsp).find(|&s| s != a && s != b).unwrap_or(0);
(a, b, c)
}
fn switch_precond_phase2(&mut self) {
self.precond_switched = true;
self.track_flush();
let n = self.trees.len();
let nsp = self.species.len().min(3).max(1);
let sp_len = self.p.w / (n.max(1) as f64);
let mut sps: Vec<usize> = (0..n).map(|k| k % nsp).collect();
let mut sr = Mulberry32::new(self.seed ^ 0x00b4_2222);
for i in (1..sps.len()).rev() {
let j = sr.rint(i + 1);
sps.swap(i, j);
}
for k in 0..n {
self.trees[k].x = (k as f64 + 0.5) * sp_len;
self.trees[k].sp = sps[k];
self.trees[k].fruit = self.species[sps[k]].max;
}
self.draw_rule();
}
fn make_track(&mut self) {
let n = self.p.track_states;
let nsp = self.species.len().min(3).max(1);
let sp_len = self.p.w / n as f64;
let y = self.p.h * 0.5;
self.trees.clear();
self.rocks.clear();
if self.p.rule_families == "precond" && n == 6 && nsp == 3 && !self.precond_switched {
let (a, b, c) = Self::precond_pair(self.seed, nsp);
let dx = self.p.precond_close_dx.clamp(40.0, 120.0);
let layout = [(75.0, a), (75.0 + dx, b), (295.0, c), (450.0, b), (450.0 + dx, a), (725.0, c)];
for (x, sp) in layout {
self.add_tree(x, y, sp, Some(16.0), false, None, None);
let mx = self.species[sp].max;
self.trees.last_mut().unwrap().fruit = mx;
}
} else {
for k in 0..n {
let x = (k as f64 + 0.5) * sp_len;
self.add_tree(x, y, k % nsp, Some(16.0), false, None, None);
let mx = self.species[k % nsp].max;
let t = self.trees.last_mut().unwrap();
t.fruit = mx;
}
}
if self.p.patch_task {
let mut pm = self.p.patch_p_max.clone();
pm.resize(n, *self.p.patch_p_max.last().unwrap_or(&0.5));
if self.p.patch_shuffle {
// own generator, so that the main random sequence is the same with and without shuffling
let mut pr = Mulberry32::new(crate::rng::fmix32(self.seed ^ 0x9A7C_4E11));
for i in (1..n).rev() { let j = pr.rint(i + 1); pm.swap(i, j); }
}
if !self.p.patch_tau_set.is_empty() {
// regrowth time of this life (batch pt2); own generator, as for the order of the maxima
let mut pr = Mulberry32::new(crate::rng::fmix32(self.seed ^ 0x5EED_7A11));
let k = pr.rint(self.p.patch_tau_set.len());
self.p.patch_tau = self.p.patch_tau_set[k];
}
self.patch_p = pm.clone();
self.patch_pmax = pm;
}
for i in 0..self.agents.len() {
let x = self.rng.range(0.0, self.p.w);
self.agents[i].x = x;
self.agents[i].y = y;
self.agents[i].ang = 0.0;
}
}
pub fn from_empty(seed: u32, p: Params, species: Vec<TreeSpecies>, founders: FoundersFile) -> Self {
Self {
p, species, founders, rng: Mulberry32::new(seed), seed, t: 0.0,
trees: Vec::new(), rocks: Vec::new(), pellets: Vec::new(), agents: Vec::new(),
lineages: BTreeMap::new(), next_agent: 1, next_lineage: 1,
births: 0, deaths: 0, reseeds: 0, sex_births: 0, hybrids: 0, kills: 0,
stillborn: 0, meals: 0, toxic_meals: 0, history: Vec::new(),
habitat: None, seedlings: 0, carried: 0, tree_deaths: 0, n_species: 0,
next_rep: 0.0, toxic_sp: None, toxic_start: 0.0, rule: None, rich_meals: 0,
visits: Vec::new(), track_zone: HashMap::new(), track_tries_in: HashMap::new(), track_mem: HashMap::new(),
precond_switched: false, patch_p: Vec::new(), patch_pmax: Vec::new(),
push_weights: Vec::new(), push_target_pmax_next: None,
grid_s: SpatialGrid::new(), grid_a: SpatialGrid::new(), smell: SmellCache::new(),
}
}
/// Draws the rule of a new epoch: a family of `rule_families`, then its species and its half of the day, never the
/// same rule twice in a row (unless nothing else is possible); "timetable" gives every tree a new random phase.
fn draw_rule(&mut self) {
let fams: Vec<String> = self.p.rule_families.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
if fams.is_empty() { return; }
let nsp = self.species.len().min(3).max(1);
let epoch = (self.t / self.p.rule_epoch).floor().max(0.0) as u64;
let old = self.rule.clone();
// ruleSeeded: own random numbers from the world seed and the epoch; else the world's (moved out and back: same sequence)
let mut rr = if self.p.rule_seeded {
Mulberry32::new((self.seed ^ 0x5bd1_e995).wrapping_add((epoch as u32).wrapping_mul(0x9e37_79b1)))
} else {
std::mem::replace(&mut self.rng, Mulberry32::new(0))
};
let mut r = Rule::default();
for attempt in 0..32 {
r = Rule { family: fams[rr.rint(fams.len())].clone(), sp: rr.rint(nsp), night: rr.next_f64() < 0.5, epoch, prev: 0 };
let same = r.family != "coupled" && r.family != "precond" && old.as_ref().map(|o| o.family == r.family && r.family != "timetable" && o.sp == r.sp && o.night == r.night).unwrap_or(false);
if !same || attempt == 31 { break; }
}
if r.family == "precond" {
let (a, b, _) = Self::precond_pair(self.seed, nsp);
r.sp = a;
r.prev = b;
let mut nr = Mulberry32::new(
self.seed.wrapping_mul(0x9e37_79b1)
^ (epoch as u32).wrapping_mul(0x85eb_ca6b)
^ 0x27d4_eb2d,
);
for _ in 0..4 { nr.next_u32(); }
r.night = nr.next_f64() < 0.5;
}
if r.family == "coupled" {
// a fixed pair of species for the whole life (from the world seed only): each epoch one of the two is rich and the
// other toxic, by an independent coin; the third species is plain. The switch is not cued.
let mut pr = Mulberry32::new(self.seed ^ 0x00c0_ffee);
let a = pr.rint(nsp);
let k = pr.rint(nsp.max(2) - 1);
let b = if k >= a { k + 1 } else { k };
let flip = rr.next_f64() < 0.5;
r.sp = if flip { b } else { a };
r.prev = if flip { a } else { b };
}
if r.family == "sequence" {
// the species that must come before: any other species (drawn only for this family: other worlds unchanged)
let k = rr.rint(nsp.max(2) - 1);
r.prev = if k >= r.sp { k + 1 } else { k };
}
if r.family == "timetable" {
for i in 0..self.trees.len() {
let ph = rr.next_f64();
let mut o = self.trees[i].own.clone().unwrap_or_default();
o.phase = Some(ph);
self.trees[i].own = Some(o);
}
}
if !self.p.rule_seeded { self.rng = rr; }
self.rule = Some(r);
}
#[inline]
pub fn is_day(&self) -> bool {
self.p.day_period <= 0.0 || (self.t % self.p.day_period) < self.p.day_period * 0.5
}
#[inline]
pub fn is_toxic(&self, sp: usize) -> bool {
if self.species.get(sp).map(|s| s.toxic).unwrap_or(false) {
return true;
}
if self.p.rule_epoch > 0.0 {
let Some(r) = &self.rule else { return false };
let time_bad = r.night != self.is_day();
return match r.family.as_str() {
"species" => sp == r.sp,
"time" => time_bad,
"conj" => sp == r.sp && time_bad,
"delayed" => sp == r.sp,
"coupled" => sp == r.prev,
"precond" => self.precond_switched && (if r.night { sp == r.sp || sp == r.prev } else { sp != r.sp && sp != r.prev }),
_ => false,
};
}
match self.p.toxic_rule.as_str() {
"rotating" => self.toxic_sp == Some(sp),
"daynight" => match sp {
0 => !self.is_day(),
1 => self.is_day(),
_ => false,
},
_ => false,
}
}
#[inline]
pub fn toxic_harm_now(&self) -> f64 {
if self.p.toxic_ramp > 0.0 {
self.p.toxic_harm * ((self.t - self.toxic_start) / self.p.toxic_ramp).min(1.0)
} else {
self.p.toxic_harm
}
}
#[inline]
pub fn moisture(&self, x: f64, y: f64) -> f64 {
let Some(ref hb) = self.habitat else { return 0.5; };
let u = x / self.p.w;
let v = y / self.p.h;
let mut m = 0.5 + 0.6 * ((u - 0.5) * hb.th.cos() + (v - 0.5) * hb.th.sin());
for b in &hb.bumps {
m += b[3] * (-((u - b[0]).powi(2) + (v - b[1]).powi(2)) / (2.0 * b[2] * b[2])).exp();
}
m.clamp(0.0, 1.0)
}
#[inline]
pub fn suitability(&self, sp: usize, x: f64, y: f64, own: Option<&TreeOverrides>) -> f64 {
if !self.p.habitat_on || sp >= self.species.len() { return 1.0; }
let pref = own.and_then(|o| o.pref).unwrap_or(self.species[sp].pref);
let tol = own.and_then(|o| o.tol).unwrap_or(self.species[sp].tol).max(0.02);
let d = (self.moisture(x, y) - pref) / tol;
(-0.5 * d * d).exp()
}
pub(crate) fn in_season(&self, t: &Tree) -> bool {
let per = tree_param!(t, self.species, period);
if per <= 0.0 { return true; }
let ph = tree_param!(t, self.species, phase);
let duty = tree_param!(t, self.species, duty);
let f = ((self.t / per + ph) % 1.0 + 1.0) % 1.0;
f < duty
}
pub(crate) fn add_tree(&mut self, x: f64, y: f64, sp: usize, r_opt: Option<f64>, random_age: bool, age_val: Option<f64>, mut own: Option<TreeOverrides>) {
if self.p.tree_phase_jitter > 0.0 {
// per-tree season phase (Rust-only option; no random number is drawn when it is off, so runs without it are unchanged)
let ph = self.rng.next_f64() * self.p.tree_phase_jitter;
let mut o = own.unwrap_or_default();
o.phase = Some(ph);
own = Some(o);
}
let r_max = r_opt.unwrap_or_else(|| self.rng.range(13.0, 19.0));
let mat = own.as_ref().and_then(|o| o.mature).unwrap_or(self.species[sp].mature);
let mean_life = own.as_ref().and_then(|o| o.life).unwrap_or(self.species[sp].life);
let life = (mean_life * (self.rng.gauss() * 0.25).exp()).max(mat + 30.0);
let age = if random_age {
mat + self.rng.next_f64() * (life - mat) * 0.9
} else {
age_val.unwrap_or(mat)
};
let r = r_max * (0.3 + 0.7 * (age / mat.max(1e-3)).min(1.0));
let max_f = own.as_ref().and_then(|o| o.max).unwrap_or(self.species[sp].max);
let fruit = if age >= mat { max_f * 0.5 } else { 0.0 };
self.trees.push(Tree { x, y, sp, r, r_max, age, life, fruit, own, dead: false });
}
fn plant_seed(&mut self, sp: usize, x: f64, y: f64, own: Option<TreeOverrides>) -> bool {
if sp >= self.species.len() || self.trees.len() >= self.p.max_trees
|| x < 20.0 || y < 20.0 || x > self.p.w - 20.0 || y > self.p.h - 20.0
{
return false;
}
let (sp, own) = self.mixed_species(sp, own);
if self.rng.next_f64() > self.suitability(sp, x, y, own.as_ref()) {
return false;
}
let d2 = self.p.tree_spacing * self.p.tree_spacing;
for o in &self.trees {
let dx = o.x - x;
let dy = o.y - y;
if dx * dx + dy * dy < d2 { return false; }
}
for o in &self.rocks {
if (o.x - x).hypot(o.y - y) < o.r + 10.0 { return false; }
}
self.seedlings += 1;
self.add_tree(x, y, sp, None, false, Some(0.0), own);
true
}
/// treeMix: with that chance, a new tree is of a random species (its overrides, which belong to the old species, dropped)
fn mixed_species(&mut self, sp: usize, own: Option<TreeOverrides>) -> (usize, Option<TreeOverrides>) {
if self.p.tree_mix > 0.0 && self.rng.next_f64() < self.p.tree_mix {
let s2 = self.rng.rint(self.species.len());
if s2 != sp { return (s2, None); }
}
(sp, own)
}
fn generate_trees(&mut self, n: usize, patches: usize, spread: f64) {
let mut centers = Vec::with_capacity(patches);
for p_idx in 0..patches {
let sp = p_idx % self.species.len();
let mut best = (self.p.w * 0.5, self.p.h * 0.5, sp);
let mut bs = -1.0;
let tries = if self.p.habitat_on { 40 } else { 1 };
for _ in 0..tries {
let x = self.rng.range(spread + 40.0, self.p.w - spread - 40.0);
let y = self.rng.range(spread + 40.0, self.p.h - spread - 40.0);
let q = self.suitability(sp, x, y, None);
if q > bs { bs = q; best = (x, y, sp); }
}
centers.push(best);
}
for i in 0..n {
let mut c = centers[i % patches];
c.2 = self.mixed_species(c.2, None).0;
for _ in 0..30 {
let x = (c.0 + self.rng.gauss() * spread).clamp(30.0, self.p.w - 30.0);
let y = (c.1 + self.rng.gauss() * spread).clamp(30.0, self.p.h - 30.0);
if self.trees.iter().any(|t| (t.x - x).hypot(t.y - y) < 42.0) { continue; }
if self.rng.next_f64() > self.suitability(c.2, x, y, None) { continue; }
self.add_tree(x, y, c.2, None, true, None, None);
break;
}
}
}
fn add_pellet(&mut self, x: f64, y: f64, e: f64, meat: bool) {
let r = 3.0 + (e.sqrt() * 0.4).min(4.0);
self.pellets.push(Pellet {
x: x.clamp(2.0, self.p.w - 2.0),
y: y.clamp(2.0, self.p.h - 2.0),
e, meat, r, dead: false,
});
}
pub fn new_lineage(&mut self, name: String, hue: f64, g: &Genome, parent: u32) -> u32 {
let id = self.next_lineage;
self.next_lineage += 1;
let root = self.lineages.get(&parent).map(|l| l.root.clone()).unwrap_or_else(|| name.clone());
let mut fg = g.clone();
fg.ensure_cache();
let l = Lineage {
id, name, hue, born: self.t, diet: fg.body.diet.clone(),
rep: Some(fg.clone()), founder: fg, peak: 0, alive: 0, max_gen: 0, parent, root,
};
self.lineages.insert(id, l);
id
}
fn founder_lineage(&mut self, i: usize) -> u32 {
let name = self.founders.lineages[i].name.clone();
if let Some(l) = self.lineages.values().find(|l| l.name == name) {
return l.id;
}
let g0 = self.founders.lineages[i].genome_list().into_iter().next()
.unwrap_or_else(|| gradient_genome(false, 140.0, false));
self.new_lineage(name, g0.body.hue, &g0, 0)
}
#[inline]
fn viable(&self, a: &Agent) -> bool {
a.cx.integ >= self.p.min_path
&& a.cx.indir >= self.p.min_indirect
&& a.net.da.len() >= self.p.floor_da
&& a.net.plastic.len() >= self.p.floor_plastic
}
pub fn build_agent(&mut self, g: Genome, x: f64, y: f64, lineage: u32, energy: f64, dev_seed: Option<u32>) -> Agent {
let pa = self.prepare_agent(g, x, y, lineage, energy, dev_seed);
grow_agent(pa, &self.p)
}
/// The random draws of a new agent, in the order of the HTML version; `grow_agent` then grows its brain.
pub fn prepare_agent(&mut self, mut g: Genome, x: f64, y: f64, lineage: u32, energy: f64, dev_seed: Option<u32>) -> PreparedAgent {
g.ensure_cache();
let id = self.next_agent;
self.next_agent += 1;
let ds = dev_seed.unwrap_or_else(|| self.rng.next_u32());
let ang = self.rng.range(0.0, TAU);
let clock_ph = self.rng.range(0.0, TAU);
PreparedAgent { g, x, y, lineage, energy, ds, ang, clock_ph, id }
}
fn spawn_at_floor(&mut self, g: &Genome, x: f64, y: f64, lid: u32, do_mut: bool, gen: u32) -> bool {
for _ in 0..16 {
let mut gg = g.clone();
if do_mut { mutate(&mut gg, 1.0, &self.p, &mut self.rng); }
gg.body.sex = self.rng.rint(2) as u8;
gg.body.eta = gg.body.eta.max(self.p.floor_eta);
let mut a = self.build_agent(gg, x, y, lid, self.p.start_energy, None);
a.gen = gen;
if self.viable(&a) {
self.agents.push(a);
return true;
}
}
self.stillborn += 1;
false
}
fn speciate(&mut self, c: &mut Agent, parents: &[u32]) {
if !self.p.speciation { return; }
let _ps = std::time::Instant::now();
self.speciate_inner(c, parents);
prof_add(9, _ps);
}
fn speciate_inner(&mut self, c: &mut Agent, parents: &[u32]) {
let diet = c.g.body.diet.as_str();
let mut best: Option<u32> = None;
let mut bd = f64::INFINITY;
for &id in parents {
if let Some(l) = self.lineages.get(&id) {
if l.diet == diet {
if let Some(ref rep) = l.rep {
let d = gen_dist(&c.g, rep);
if d < bd { bd = d; best = Some(id); }
}
}
}
}
if bd > self.p.species_dist {
for l in self.lineages.values() {
if l.alive > 0 && !parents.contains(&l.id) && l.diet == diet {
if let Some(ref rep) = l.rep {
let d = gen_dist(&c.g, rep);
if d < bd { bd = d; best = Some(l.id); }
}
}
}
}
if let Some(bid) = best {
if bd <= self.p.species_dist {
c.lineage = bid;
return;
}
}
let p0_id = parents.first().copied().unwrap_or(0);
let (root_name, base_hue) = self.lineages.get(&p0_id)
.map(|l| (l.root.clone(), l.hue))
.unwrap_or_else(|| ("Species".into(), 0.0));
self.n_species += 1;
let name = format!("{} sp. {}", root_name, self.n_species);
let hue = (base_hue + 137.508 * (self.n_species as f64)) % 360.0;
let nl = self.new_lineage(name, hue, &c.g, p0_id);
c.lineage = nl;
if let Some(l) = self.lineages.get_mut(&nl) { l.alive = 1; }
}
pub fn redraw_reps(&mut self) {
let mut by: HashMap<u32, Vec<usize>> = HashMap::new();
for (i, a) in self.agents.iter().enumerate() {
if !a.dead {
by.entry(a.lineage).or_default().push(i);
}
}
let ids: Vec<u32> = self.lineages.keys().copied().collect();
for id in ids {
let rep = by.get(&id).map(|list| {
let idx = list[self.rng.rint(list.len())];
self.agents[idx].g.clone()
});
if let Some(l) = self.lineages.get_mut(&id) {
l.rep = rep;
}
}
}
#[inline]
fn can_mate_pair(a: &Agent, b: &Agent, p: &Params) -> bool {
!a.dead && !b.dead
&& a.g.body.diet == b.g.body.diet
&& (p.sexes != "two" || a.g.body.sex != b.g.body.sex)
&& gen_dist(&a.g, &b.g) <= p.mate_max_dist
}
fn kill_agent_idx(&mut self, idx: usize, corpse: bool) {
if self.agents[idx].dead { return; }
self.agents[idx].dead = true;
self.deaths += 1;
if corpse && self.p.corpse_frac > 0.0 {
let a = &self.agents[idx];
let e = self.p.corpse_frac * (a.energy.max(0.0) + 20.0 * (a.r / 8.0).powi(2));
if e > 0.5 {
let (ax, ay) = (a.x, a.y);
self.add_pellet(ax, ay, e, true);
}
}
}
/// One simulation step (1/30 s). Sensing and brain ticks run in parallel via rayon.
pub fn tick(&mut self) {
let dt = DT;
self.t += dt;
if self.p.patch_task && !self.patch_p.is_empty() {
// states with nobody in them replenish towards their maximum (the state being exploited does not)
let occupied: Vec<usize> = self.track_zone.values().map(|z| z.0).collect();
let k = self.p.patch_r.powf(dt / self.p.patch_tau.max(1e-9));
for j in 0..self.patch_p.len() {
if !occupied.contains(&j) { self.patch_p[j] = self.patch_pmax[j] - (self.patch_pmax[j] - self.patch_p[j]) * k; }
}
}
if self.t >= self.next_rep {
self.redraw_reps();
self.next_rep = self.t + self.p.species_rep_every;
}
let _pt = std::time::Instant::now();
// 1. Update trees
let mut new_seeds: Vec<(usize, f64, f64, Option<TreeOverrides>)> = Vec::new();
let mut any_dead_tree = false;
for ti in 0..self.trees.len() {
let in_seas = self.in_season(&self.trees[ti]);
let t = &mut self.trees[ti];
t.age += dt;
if self.p.tree_life && t.age >= t.life {
t.dead = true;
any_dead_tree = true;
self.tree_deaths += 1;
continue;
}
let mat = tree_param!(t, self.species, mature);
if t.age < mat + 2.0 * dt {
t.r = t.r_max * (0.3 + 0.7 * (t.age / mat.max(1e-3)).min(1.0));
}
if t.age < mat {
t.fruit = 0.0;
continue;
}
if self.p.tree_seeds {
let se = tree_param!(t, self.species, seed_every).max(1.0);
if self.rng.next_f64() < dt / se {
let an = self.rng.range(0.0, TAU);
let disp = tree_param!(t, self.species, disperse);
let d = t.r_max + self.rng.gauss().abs() * disp;
new_seeds.push((t.sp, t.x + an.cos() * d, t.y + an.sin() * d, t.own.clone()));
}
}
let mx = tree_param!(t, self.species, max);
if in_seas {
let tau = tree_param!(t, self.species, tau).max(0.1);
t.fruit += (mx - t.fruit) * (1.0 - (-dt * self.p.regrow_mul / tau).exp());
} else {
let rot = tree_param!(t, self.species, rot);
if rot > 0.0 {
t.fruit -= t.fruit * (dt / rot);
}
}
if t.fruit > mx { t.fruit = mx; }
}
if any_dead_tree {
self.trees.retain(|t| !t.dead);
}
for (sp, x, y, own) in new_seeds {
self.plant_seed(sp, x, y, own);
}
// Rule epochs: a new rule at the start of every epoch
if self.p.track_states > 0 && !self.precond_switched && self.p.rule_families == "precond" && self.t >= self.p.precond_phase1 {
self.switch_precond_phase2();
}
if self.p.rule_epoch > 0.0 {
let ep = self.p.rule_epoch;
if self.rule.is_none() || (self.t / ep).floor() != ((self.t - dt) / ep).floor() {
self.draw_rule();
}
}
// Rotating toxicity
if self.p.rule_epoch <= 0.0 && self.p.toxic_rule == "rotating" {
let changed = self.toxic_sp.is_none()
|| (self.t / self.p.toxic_period).floor() != ((self.t - dt) / self.p.toxic_period).floor();
if changed {
let old = self.toxic_sp;
let nsp = self.species.len().min(3).max(1);
loop {
let sp = self.rng.rint(nsp);
if nsp <= 1 || Some(sp) != old {
self.toxic_sp = Some(sp);
break;
}
}
}
}
prof_add(0, _pt); let _pt = std::time::Instant::now();
// 2. Rebuild spatial grids and L1-friendly smell lists (zero allocations)
self.grid_s.prepare(self.p.w, self.p.h);
self.grid_a.prepare(self.p.w, self.p.h);
self.smell.forager_food.clear();
self.smell.pred_meat.clear();
self.smell.prey_pos.clear();
self.smell.eaters.clear();
for (i, t) in self.trees.iter().enumerate() {
self.grid_s.insert(t.x, t.y, tag_tree(i));
if t.fruit >= 1.0 {
self.smell.forager_food.push((t.x, t.y, t.fruit.min(4.0) * 0.25));
}
}
for (i, rk) in self.rocks.iter().enumerate() {
self.grid_s.insert(rk.x, rk.y, tag_rock(i));
}
for (i, pl) in self.pellets.iter().enumerate() {
if !pl.dead {
self.grid_s.insert(pl.x, pl.y, tag_pellet(i));
let amt = (pl.e / 20.0).min(1.0);
if pl.meat {
self.smell.pred_meat.push((pl.x, pl.y, amt));
if self.p.foragers_eat_meat {
self.smell.forager_food.push((pl.x, pl.y, amt));
}
} else {
self.smell.forager_food.push((pl.x, pl.y, amt));
}
}
}
let mut n_pred = 0usize;
for (i, a) in self.agents.iter().enumerate() {
if !a.dead {
self.grid_a.insert(a.x, a.y, i as u32);
if a.is_pred() { n_pred += 1; }
else {
self.smell.prey_pos.push((a.x, a.y, i));
// a forager that has just eaten (good or toxic food: others see the eating, not the taste)
let s = a.good.max(a.bad);
if s > 0.05 { self.smell.eaters.push((a.x, a.y, s, i)); }
}
}
}
prof_add(1, _pt); let _pt = std::time::Instant::now();
// 3. Parallel sensing across all alive agents
let body_f = self.p.species_body(false);
let body_p = self.p.species_body(true);
let day_val = if self.is_day() { 1.0 } else { 0.0 };
let p_ref = &self.p;
let trees_ref = &self.trees;
let rocks_ref = &self.rocks;
let pellets_ref = &self.pellets;
let agents_ref = &self.agents;
let grid_s_ref = &self.grid_s;
let grid_a_ref = &self.grid_a;
let smell_ref = &self.smell;
let sense_outs: Vec<Option<SenseOut>> = (0..agents_ref.len())
.into_par_iter()
.map(|idx| {
let a = &agents_ref[idx];
if a.dead || a.frozen {
return None;
}
let pred = a.is_pred();
let sb = if pred { &body_p } else { &body_f };
let r = sb.size;
let mut ux = [0.0f64; 4];
let mut uy = [0.0f64; 4];
let mut t_hit = [0.0f64; 4];
let mut f_hit = [0.0f64; 4];
let mut a_hit = [0.0f64; 4];
let mut x_hit = [0.0f64; 4];
let mut s_hit = [0.0f64; 3];
let mut w_hit = [0.0f64; 4];
let mut max_l = 0.0f64;
for i in 0..4 {
let th = a.ang + sb.w_ang[i];
ux[i] = th.cos();
uy[i] = th.sin();
w_hit[i] = r + sb.w_len[i];
if sb.w_len[i] > max_l { max_l = sb.w_len[i]; }
}
let mut mouth = 0.0;
let mut taste: Option<usize> = None;
let mut food_d = 1e9f64;
let mut prey_d = 1e9f64;
let mut food: Option<StaticRef> = None;
let mut prey: Option<usize> = None;
let mut mate: Option<usize> = None;
let mut partner = 0.0;
let ca = a.ang.cos();
let sa = a.ang.sin();
let q_r = r + max_l + MAXOBJ_R;
// Static objects query
grid_s_ref.query(a.x, a.y, q_r, |tag| {
let (kind, oi) = decode_static(tag);
let (ox, oy, orr, edible, sp_opt, sref) = match kind {
0 => {
let tr = &trees_ref[oi];
(tr.x, tr.y, tr.r, !pred && tr.fruit >= 1.0, Some(tr.sp), StaticRef::Tree(oi))
}
1 => {
let rk = &rocks_ref[oi];
(rk.x, rk.y, rk.r, false, None, StaticRef::Tree(0))
}
_ => {
let pl = &pellets_ref[oi];
if pl.dead { return; }
let ed = if pl.meat { pred || p_ref.foragers_eat_meat } else { !pred };
(pl.x, pl.y, pl.r, ed, None, StaticRef::Pellet(oi))
}
};
let dx = ox - a.x;
let dy = oy - a.y;
let d2 = dx * dx + dy * dy;
let touch_r = r + orr + 3.0;
let track = p_ref.track_states > 0;
if track {
// 1D track: standing in a state, the animal smells which state it is, whether or not fruit is left
if kind == 0 && d2 < touch_r * touch_r && d2 < food_d {
food_d = d2;
food = if edible { Some(sref) } else { None };
mouth = 1.0;
taste = sp_opt;
}
if p_ref.track_whisker_odour && kind == 0 && d2 < touch_r * touch_r {
if let Some(sp) = sp_opt { if sp < 3 { s_hit[sp] = 1.0; } }
if edible { for i in 0..4 { f_hit[i] = 1.0; } }
}
} else if edible && d2 < touch_r * touch_r && d2 < food_d {
food_d = d2;
food = Some(sref);
mouth = 1.0;
taste = sp_opt;
}
let reach = r + max_l + orr;
if d2 > reach * reach { return; }
let rr = orr * orr;
for i in 0..4 {
let tt = dx * ux[i] + dy * uy[i];
let c2 = d2 - tt * tt;
if c2 > rr { continue; }
let h = (rr - c2).sqrt();
let mut th = tt - h;
if th < 0.0 {
if tt + h < 0.0 { continue; }
th = 0.0;
}
let lmax = r + sb.w_len[i];
if th > lmax { continue; }
let sv = 1.0 - (th - r).max(0.0) / sb.w_len[i];
if sv > t_hit[i] { t_hit[i] = sv; w_hit[i] = th.max(r); }
if edible && !track {
if sv > f_hit[i] { f_hit[i] = sv; }
if let Some(sp) = sp_opt {
if sp < 3 && sv > s_hit[sp] { s_hit[sp] = sv; }
}
}
}
});
// Agents query
grid_a_ref.query(a.x, a.y, q_r, |oid| {
let oi = oid as usize;
if oi == idx { return; }
let o = &agents_ref[oi];
if o.dead { return; }
let dx = o.x - a.x;
let dy = o.y - a.y;
let d2 = dx * dx + dy * dy;
let orr = o.r;
let o_pred = o.is_pred();
let other = o_pred != pred;
let biteable = if pred { !o_pred || p_ref.cannibal } else { p_ref.predation };
let touch_r = r + orr + 3.0;
if biteable && d2 < touch_r * touch_r && d2 < prey_d && dx * ca + dy * sa > 0.0 {
prey_d = d2;
prey = Some(oi);
}
if partner == 0.0
&& d2 < (touch_r + 4.0) * (touch_r + 4.0)
&& p_ref.sex_mode != "asexual"
&& o.energy >= p_ref.mate_threshold
&& o.mate_cd <= 0.0
&& !o.frozen
&& Self::can_mate_pair(a, o, p_ref)
{
partner = 1.0;
mate = Some(oi);
}
let reach = r + max_l + orr;
if d2 > reach * reach { return; }
let rr = orr * orr;
for i in 0..4 {
let tt = dx * ux[i] + dy * uy[i];
let c2 = d2 - tt * tt;
if c2 > rr { continue; }
let h = (rr - c2).sqrt();
let mut th = tt - h;
if th < 0.0 {
if tt + h < 0.0 { continue; }
th = 0.0;
}
let lmax = r + sb.w_len[i];
if th > lmax { continue; }
let sv = 1.0 - (th - r).max(0.0) / sb.w_len[i];
if sv > t_hit[i] { t_hit[i] = sv; w_hit[i] = th.max(r); }
if sv > a_hit[i] { a_hit[i] = sv; }
if other && sv > x_hit[i] { x_hit[i] = sv; }
}
});
// Walls
for i in 0..4 {
let mut th = f64::INFINITY;
if ux[i] > 1e-9 { th = th.min((p_ref.w - a.x) / ux[i]); }
else if ux[i] < -1e-9 { th = th.min(-a.x / ux[i]); }
if uy[i] > 1e-9 { th = th.min((p_ref.h - a.y) / uy[i]); }
else if uy[i] < -1e-9 { th = th.min(-a.y / uy[i]); }
let lmax = r + sb.w_len[i];
if th <= lmax {
let sv = 1.0 - (th - r).max(0.0) / sb.w_len[i];
if sv > t_hit[i] { t_hit[i] = sv; w_hit[i] = th.max(0.0); }
}
}
let mut inp = [0.0f64; NIN];
let mut w_f = [0u8; 4];
inp[0] = 1.0;
inp[1] = a.energy / p_ref.max_energy;
inp[2] = mouth;
inp[3] = a.bump;
inp[4] = (a.clock_ph + TAU * sb.clock_f * dt).sin();
inp[5] = a.last_fwd;
for i in 0..4 {
inp[6 + i] = t_hit[i];
inp[10 + i] = f_hit[i];
inp[14 + i] = a_hit[i];
inp[19 + i] = x_hit[i];
w_f[i] = if x_hit[i] > 0.0 { 3 } else if f_hit[i] > 0.0 { 1 } else if a_hit[i] > 0.0 { 2 } else { 0 };
}
inp[18] = partner;
inp[23] = s_hit[0]; inp[24] = s_hit[1]; inp[25] = s_hit[2];
inp[26] = a.good; inp[27] = a.bad; inp[28] = day_val;
// taste: the species of the fruit under the mouth (the food that "eat" would take now)
if let Some(sp) = taste { if sp < 3 { inp[TASTE0 + sp] = 1.0; } }
// social inputs (brains with the social_cells stage): foragers seen eating within socialRange, each weighted by
// (1 - distance / range) and by its direction: the left eye sees best at 60 degrees to the left, the right eye at 60
// degrees to the right (cosine tuning; "left" is the side the "left" motor turns to)
if !pred && (a.net.in_idx[SEE0] >= 0 || a.net.in_idx[SEE0 + 1] >= 0) && p_ref.social_range > 0.0 {
let rng = p_ref.social_range;
let (mut vl, mut vr) = (0.0f64, 0.0f64);
for &(ex, ey, s, eidx) in &smell_ref.eaters {
if eidx == idx { continue; }
let (dx, dy) = (ex - a.x, ey - a.y);
if dx.abs() > rng || dy.abs() > rng { continue; }
let d = dx.hypot(dy);
if d >= rng { continue; }
let mut th = dy.atan2(dx) - a.ang;
while th > std::f64::consts::PI { th -= TAU; }
while th <= -std::f64::consts::PI { th += TAU; }
let f = s * (1.0 - d / rng);
vl += f * (th + std::f64::consts::FRAC_PI_3).cos().max(0.0);
vr += f * (th - std::f64::consts::FRAC_PI_3).cos().max(0.0);
}
inp[SEE0] = 1.0 - (-2.0 * vl).exp();
inp[SEE0 + 1] = 1.0 - (-2.0 * vr).exp();
}
// Smell (fast contiguous sweep with range cutoff); none on the 1D track (nothing tells what lies ahead)
if p_ref.smell_range > 0.0 && p_ref.track_states == 0 {
let lam = p_ref.smell_range;
let inv_lam = 1.0 / lam;
let cut = lam * 3.0;
let nlx = a.x + (a.ang - 0.7).cos() * r * 1.5;
let nly = a.y + (a.ang - 0.7).sin() * r * 1.5;
let nrx = a.x + (a.ang + 0.7).cos() * r * 1.5;
let nry = a.y + (a.ang + 0.7).sin() * r * 1.5;
let mut sl = 0.0;
let mut sr = 0.0;
if pred {
for &(px, py, pidx) in &smell_ref.prey_pos {
if pidx == idx { continue; }
if (px - a.x).abs() <= cut && (py - a.y).abs() <= cut {
sl += (-(px - nlx).hypot(py - nly) * inv_lam).exp();
sr += (-(px - nrx).hypot(py - nry) * inv_lam).exp();
}
}
for &(mx, my, amt) in &smell_ref.pred_meat {
if (mx - a.x).abs() <= cut && (my - a.y).abs() <= cut {
sl += amt * (-(mx - nlx).hypot(my - nly) * inv_lam).exp();
sr += amt * (-(mx - nrx).hypot(my - nry) * inv_lam).exp();
}
}
} else {
for &(fx, fy, amt) in &smell_ref.forager_food {
if (fx - a.x).abs() <= cut && (fy - a.y).abs() <= cut {
sl += amt * (-(fx - nlx).hypot(fy - nly) * inv_lam).exp();
sr += amt * (-(fx - nrx).hypot(fy - nry) * inv_lam).exp();
}
}
}
inp[29] = 1.0 - (-sl).exp();
inp[30] = 1.0 - (-sr).exp();
}
inp[31] = (a.ang.sin() + 1.0) * 0.5;
inp[32] = (a.ang.cos() + 1.0) * 0.5;
Some(SenseOut { inp, w_hit, w_f, food, prey, mate })
})
.collect();
prof_add(2, _pt); let _pt = std::time::Instant::now();
// 4. Parallel brain ticks across all alive agents
let p_ref = &self.p;
let push_w = &self.push_weights;
let push_tgt = self.push_target_pmax_next;
let track_z = &self.track_zone;
let patch_pm = &self.patch_pmax;
let t_now = self.t;
let count_from = self.p.count_from;
self.agents
.par_iter_mut()
.zip(sense_outs.par_iter())
.for_each(|(a, so_opt)| {
let pred = a.is_pred();
let sb = if pred { &body_p } else { &body_f };
a.r = sb.size;
a.clock_ph += TAU * sb.clock_f * dt;
if let Some(so) = so_opt {
a.inp = so.inp;
a.w_hit = so.w_hit;
a.w_f = so.w_f;
let use_push = !pred && t_now >= count_from && !push_w.is_empty() && push_w.len() >= a.net.n && match (push_tgt, track_z.get(&a.id)) {
(Some(tgt), Some(&(st, ..))) if !patch_pm.is_empty() => {
let nxt = (st + 1) % patch_pm.len();
(patch_pm[nxt] - tgt).abs() < 1e-6
}
(None, _) => true,
_ => false,
};
run_brain_push(&mut a.net, &mut a.st, &mut a.tis, &mut a.rt, &a.inp, PlasticityCfg::from_body(&a.g.body), a.dopa, dt, p_ref, if use_push { Some(push_w.as_slice()) } else { None });
}
});
prof_add(3, _pt); let _pt = std::time::Instant::now();
// 5. Sequential physics, feeding, combat, mating, reproduction & death
let mut newborns: Vec<Agent> = Vec::new();
let mut births: Vec<Birth> = Vec::new();
let n_agents = self.agents.len();
for idx in 0..n_agents {
if self.agents[idx].dead || self.agents[idx].frozen { continue; }
let Some(ref so) = sense_outs[idx] else { continue; };
let pred = self.agents[idx].is_pred();
let sb = if pred { body_p } else { body_f };
let mut fwd = self.agents[idx].rt.motor_out(0);
let turn = self.agents[idx].rt.motor_out(1);
let mut eat = self.agents[idx].rt.motor_out(2);
if self.p.track_states > 0 && !self.p.track_policy.is_empty() && !pred {
// scripted reference policies (no brain): what a strategy without the tested capacity earns, and an upper bound
let a = &self.agents[idx];
let here = self.trees.iter().position(|t| (t.x - a.x).abs() < a.r + t.r + 3.0);
let (f, e, want) = match (self.p.track_policy.as_str(), here) {
("camp", _) => if here.is_some() { (0.0, 1.0, true) } else { (1.0, 0.0, false) },
("tour", Some(ti)) => if self.trees[ti].fruit >= 1.0 { (0.0, 1.0, true) } else { (1.0, 0.0, true) },
// patch task: stay and eat while the true p of the state is at least trackPolicyTheta (the single-threshold reference)
("patchTheta", _) => match so.food {
// stops only where the mouth reaches the fruit, as an animal must to eat
Some(StaticRef::Tree(ti)) if ti < self.patch_p.len() => if self.patch_p[ti] >= self.p.track_policy_theta { (0.0, 1.0, true) } else { (1.0, 0.0, true) },
_ => (1.0, 0.0, false),
},
("learn1", Some(ti)) | ("infer", Some(ti)) => {
// learn1: one-shot aversion per species within the epoch (no model of the world); infer: also knows which two species
// are coupled (not their sign): a toxic meal at one means the other is rich now, a rich meal at one means the other is toxic
let sp = self.trees[ti].sp;
let r = self.rule.clone().unwrap_or_default();
let mem = self.track_mem.get(&a.id).filter(|m| m.0 == r.epoch).map(|m| m.1).unwrap_or([0; 3]);
let mut bad = sp < 3 && mem[sp] < 0;
if self.p.track_policy == "infer" && r.family == "coupled" && (sp == r.sp || sp == r.prev) {
let other = if sp == r.sp { r.prev } else { r.sp };
if other < 3 && mem[other] == 2 { bad = true; }
if other < 3 && mem[other] < 0 { bad = false; }
}
if self.p.track_policy == "infer" && r.family == "precond" && self.precond_switched {
if sp == r.sp || sp == r.prev {
let other = if sp == r.sp { r.prev } else { r.sp };
if other < 3 && mem[other] < 0 { bad = true; }
if other < 3 && mem[other] >= 1 { bad = false; }
} else if r.sp < 3 && r.prev < 3 {
if mem[r.sp] == 2 || mem[r.prev] == 2 { bad = true; }
if mem[r.sp] < 0 || mem[r.prev] < 0 { bad = false; }
}
}
if !bad && self.trees[ti].fruit >= 1.0 { (0.0, 1.0, true) } else { (1.0, 0.0, !bad) }
}
("oracle", Some(ti)) => {
let sp = self.trees[ti].sp;
let r = self.rule.clone().unwrap_or_default();
let seq_bad = r.family == "sequence" && r.sp == sp
&& !a.meal_t.get(r.prev).map_or(false, |&t| self.t - t <= self.p.rule_seq_window);
let bad = self.is_toxic(sp) || seq_bad || (r.family == "delayed" && r.sp == sp);
if !bad && self.trees[ti].fruit >= 1.0 { (0.0, 1.0, true) } else { (1.0, 0.0, !bad) }
}
_ => (1.0, 0.0, false),
};
fwd = f; eat = e;
if want { if let Some(z) = self.track_zone.get_mut(&self.agents[idx].id) { z.5 = true; } }
} else if self.p.track_states > 0 && eat > 0.0 && fwd < self.p.track_stop && !pred {
if let Some(z) = self.track_zone.get_mut(&self.agents[idx].id) { z.5 = true; }
}
if self.p.patch_task && self.p.patch_force && !pred {
let here_st = self.track_zone.get(&self.agents[idx].id).map(|z| z.0);
if let Some(st) = here_st {
let med = self.p.patch_force_med.get(st).copied().unwrap_or(0.0);
if med > 0.0 {
let ag = &mut self.agents[idx];
let dt_v = self.t - ag.visit_t_in;
if ag.visit_force_mode == 1 && dt_v >= 0.4 * med {
if fwd < self.p.track_stop { ag.visit_force_chg = true; }
fwd = 1.0;
eat = 0.0;
if let Some(z) = self.track_zone.get_mut(&ag.id) { z.5 = false; }
} else if ag.visit_force_mode == 2 && dt_v < 1.6 * med {
if fwd >= self.p.track_stop || eat <= 0.0 { ag.visit_force_chg = true; }
fwd = 0.0;
eat = 1.0;
if let Some(z) = self.track_zone.get_mut(&ag.id) { z.5 = true; }
}
}
}
}
let bite = self.agents[idx].rt.motor_out(3);
let repro = self.agents[idx].rt.motor_out(4);
let want_mate = self.agents[idx].rt.motor_out(5);
let spikes = self.agents[idx].rt.spikes;
let a = &mut self.agents[idx];
a.last_fwd = fwd;
let track = self.p.track_states > 0;
if track {
// 1D track: forward only, on the middle line, around the ring
a.ang = 0.0;
let sp = fwd.max(0.0) * self.p.max_speed * sb.speed * (8.0 / sb.size).powf(0.3);
a.x = (a.x + sp * dt).rem_euclid(self.p.w);
a.y = self.p.h * 0.5;
} else {
a.ang += turn.clamp(-1.0, 1.0) * self.p.max_turn * dt;
let sp = (if fwd > 0.0 { fwd } else { fwd * 0.4 })
* self.p.max_speed * sb.speed * (8.0 / sb.size).powf(0.3);
a.x += a.ang.cos() * sp * dt;
a.y += a.ang.sin() * sp * dt;
}
let mut cost = self.p.metab * (if pred { self.p.pred_metab } else { 1.0 }) * (sb.size / 8.0).powi(2)
+ self.p.move_cost * fwd.clamp(-1.0, 1.0).abs() * sb.speed * sb.speed
+ self.p.brain_upkeep
+ self.p.syn_cost * (a.net.e as f64)
+ self.p.cell_cost * (a.net.n_dev as f64)
+ if self.p.plast_cost != 0.0 { self.p.plast_cost * a.g.body.eta.max(0.0) * (a.net.plastic.len() as f64) } else { 0.0 };
if !a.pending.is_empty() && self.t >= a.pending[0].0 {
let q = a.pending.remove(0);
a.energy += q.1;
a.dopa -= 2.0;
a.bad = 1.0;
}
let drop_seed = if !a.gut.is_empty() && self.t >= a.gut[0].0 {
let q = a.gut.remove(0);
Some((q.1, a.x, a.y, q.2))
} else { None };
a.age += dt;
a.bump *= (-dt / 0.3).exp();
a.dopa *= (-dt / 1.0).exp();
a.good *= (-dt / 1.5).exp();
a.bad *= (-dt / 1.5).exp();
if self.p.patch_task {
// patch task: an attempt needs patchIsi s of standing still and eating in the state (moving loses the attempt under way)
if a.eat_cd > 0.0 && eat > 0.0 && fwd < self.p.track_stop { a.eat_cd -= dt; }
} else if a.eat_cd > 0.0 { a.eat_cd -= dt; }
if a.mate_cd > 0.0 { a.mate_cd -= dt; }
if let Some((sp_i, gx, gy, own)) = drop_seed {
if self.plant_seed(sp_i, gx, gy, own) { self.carried += 1; }
}
// Eating (on the 1D track only when nearly stopped)
if eat > 0.0 && self.agents[idx].eat_cd <= 0.0 && (self.p.track_states == 0 || fwd < self.p.track_stop) {
if let Some(fref) = so.food {
let mut e = 0.0;
let mut bad = false;
let mut carried_seed = None;
let mut delay = self.p.toxic_delay;
let mut sweet = 0.0f64;
let mut patch_try = false;
match fref {
StaticRef::Tree(ti) if self.p.patch_task => {
// patch task: one attempt; a reward with probability p of the state, which then depletes
if !pred && ti < self.patch_p.len() {
patch_try = true;
self.agents[idx].tries += 1;
if self.rng.next_f64() < self.patch_p[ti] {
e = self.p.patch_energy;
self.patch_p[ti] = (self.p.patch_d * self.patch_p[ti]).max(self.p.patch_p_min);
let sp_i = self.trees[ti].sp;
{ let mt = &mut self.agents[idx].meal_t; if mt.len() <= sp_i { mt.resize(sp_i + 1, -1e9); } mt[sp_i] = self.t; }
{ let sm = &mut self.agents[idx].sp_meals; if sm.len() <= sp_i { sm.resize(sp_i + 1, 0); } sm[sp_i] += 1; }
}
}
}
StaticRef::Tree(ti) => {
if !pred && ti < self.trees.len() && self.trees[ti].fruit >= 1.0 {
self.trees[ti].fruit -= 1.0;
let sp_i = self.trees[ti].sp;
let anim = tree_param!(&self.trees[ti], self.species, animal);
if self.p.tree_seeds && self.rng.next_f64() < anim {
carried_seed = Some((self.t + self.rng.range(4.0, 25.0), sp_i, self.trees[ti].own.clone()));
}
let mut en = tree_param!(&self.trees[ti], self.species, energy) * self.p.fruit_mul;
let seq_bad = self.p.rule_epoch > 0.0 && self.rule.as_ref().map(|r| r.family == "sequence" && r.sp == sp_i
&& !self.agents[idx].meal_t.get(r.prev).map_or(false, |&t| self.t - t <= self.p.rule_seq_window)).unwrap_or(false);
{ let mt = &mut self.agents[idx].meal_t; if mt.len() <= sp_i { mt.resize(sp_i + 1, -1e9); } mt[sp_i] = self.t; }
{ let sm = &mut self.agents[idx].sp_meals; if sm.len() <= sp_i { sm.resize(sp_i + 1, 0); } sm[sp_i] += 1; }
// "sequence": eat `prev`, then `sp` within the window: rich; `sp` at any other time: toxic (avoiding `prev` or `sp` always is no solution)
let rich = self.p.rule_epoch > 0.0 && !seq_bad && self.rule.as_ref().map(|r| {
(r.family == "rich" || r.family == "sequence" || r.family == "coupled") && r.sp == sp_i
|| (r.family == "precond" && self.precond_switched && (if r.night { sp_i != r.sp && sp_i != r.prev } else { sp_i == r.sp || sp_i == r.prev }))
}).unwrap_or(false);
if rich { en *= self.p.rule_rich_mul; self.agents[idx].rich_meals += 1; }
if self.p.rule_epoch > 0.0 && self.rule.as_ref().map(|r| r.family == "delayed" && r.sp == sp_i).unwrap_or(false) {
delay = self.p.rule_delay;
}
if self.is_toxic(sp_i) || seq_bad {
e = -en * self.toxic_harm_now();
sweet = en;
bad = true;
} else {
e = en;
if rich { self.rich_meals += 1; }
}
if !self.p.track_policy.is_empty() && sp_i < 3 {
// what the scripted policies remember (only they read it); a delayed harm is not known at the meal
let id = self.agents[idx].id;
let ep = self.rule.as_ref().map(|r| r.epoch).unwrap_or(0);
let m = self.track_mem.entry(id).or_insert((ep, [0; 3]));
if m.0 != ep { *m = (ep, [0; 3]); }
let delayed = bad && delay > 0.0;
m.1[sp_i] = if bad && !delayed { -1 } else if rich { 2 } else { 1 };
}
}
}
StaticRef::Pellet(pi) => {
if pi < self.pellets.len() && !self.pellets[pi].dead {
let edible = if self.pellets[pi].meat { pred || self.p.foragers_eat_meat } else { !pred };
if edible {
self.pellets[pi].dead = true;
e = self.pellets[pi].e;
}
}
}
}
if let Some(cs) = carried_seed {
let gut = &mut self.agents[idx].gut;
gut.push(cs);
gut.sort_by(|p, q| p.0.total_cmp(&q.0));
}
if patch_try {
// the next attempt comes after the inter-site interval, plus handling after a reward
self.agents[idx].eat_cd = self.p.patch_isi + if e != 0.0 { self.p.patch_handling } else { 0.0 };
if e == 0.0 {
// a failed attempt is an event the brain receives, as the reward 0 of a step in foraging_wm/env.py: a negative reward
// prediction error (the running meal average then tracks the success rate) and the "bad" input (no toxic rule here)
let rate = self.p.reward_rpe;
let a = &mut self.agents[idx];
a.dopa += rpe_signal(a, 0.0, rate);
a.bad = 1.0;
}
}
if e != 0.0 {
let a = &mut self.agents[idx];
if !patch_try { a.eat_cd = 0.3; }
self.meals += 1;
a.food_e += e;
if bad {
a.poisoned += 1;
self.toxic_meals += 1;
if delay > 0.0 {
a.pending.push((self.t + delay, e));
if self.p.delay_sweet {
let need = if self.p.reward_by_need { 2.0 * (1.0 - a.energy / self.p.max_energy).clamp(0.0, 1.0) } else { 1.0 };
let v = (if self.p.reward_by_energy { sweet / 25.0 } else { 1.0 }) * need;
a.dopa += rpe_signal(a, v, self.p.reward_rpe);
a.good = 1.0;
}
} else {
a.energy += e;
a.dopa -= 2.0;
a.bad = 1.0;
}
} else {
let need = if self.p.reward_by_need { 2.0 * (1.0 - a.energy / self.p.max_energy).clamp(0.0, 1.0) } else { 1.0 };
a.energy = (a.energy + e).min(self.p.max_energy);
let v = (if self.p.reward_by_energy { e / 25.0 } else { 1.0 }) * need;
a.dopa += rpe_signal(a, v, self.p.reward_rpe);
a.good = 1.0;
a.eaten += 1;
}
}
}
}
// Biting
if bite > 0.0 {
if let Some(pi) = so.prey {
if !self.agents[pi].dead && !self.agents[pi].immortal {
let br = if pred { self.p.pred_bite_rate } else { self.p.bite_rate };
let be = if pred { self.p.pred_bite_eff } else { self.p.bite_eff };
let take = self.agents[pi].energy.max(0.0).min(br * dt * bite);
self.agents[pi].energy -= take;
self.agents[pi].dopa -= 2.0 * dt;
self.agents[pi].bump = 1.0;
self.agents[idx].energy = (self.agents[idx].energy + take * be).min(self.p.max_energy);
self.agents[idx].dopa += take / 20.0;
cost += 0.5 * bite;
if self.agents[pi].energy <= 0.0 {
self.kill_agent_idx(pi, true);
self.agents[idx].kills += 1;
self.kills += 1;
}
}
}
}
if !self.agents[idx].immortal {
self.agents[idx].energy -= cost * dt + self.p.spike_cost * (spikes as f64);
}
// Mating
let total_pop = self.agents.len() + newborns.len() + births.len();
let room = total_pop < self.p.max_pop && (!pred || n_pred < self.p.pred_max);
if room {
if let Some(mi) = so.mate {
if !self.agents[mi].dead
&& self.agents[idx].mate_cd <= 0.0
&& self.agents[mi].mate_cd <= 0.0
&& self.agents[idx].energy >= self.p.mate_threshold
&& self.agents[mi].energy >= self.p.mate_threshold
&& (self.p.mate_mode == "auto" || (want_mate > 0.0 && self.agents[mi].rt.motor_out(5) > 0.0))
{
let (p1, p2) = if self.agents[idx].energy >= self.agents[mi].energy { (idx, mi) } else { (mi, idx) };
let mut g_child = crossover(&self.agents[p1].g, &self.agents[p2].g, &self.p, &mut self.rng);
mutate(&mut g_child, 1.0, &self.p, &mut self.rng);
let ea = self.agents[idx].energy.max(0.0) * self.p.child_frac * 0.5;
let eb = self.agents[mi].energy.max(0.0) * self.p.child_frac * 0.5;
self.agents[idx].energy -= ea + self.p.repro_cost * 0.5;
self.agents[mi].energy -= eb + self.p.repro_cost * 0.5;
let la = self.agents[idx].lineage;
let lb = self.agents[mi].lineage;
let chosen_l = if self.rng.next_f64() < 0.5 { la } else { lb };
let cx = (self.agents[idx].x + self.agents[mi].x) * 0.5 + self.rng.gauss() * 4.0;
let cy = (self.agents[idx].y + self.agents[mi].y) * 0.5 + self.rng.gauss() * 4.0;
let pa = self.prepare_agent(g_child, cx, cy, chosen_l, ea + eb, None);
let gen = self.agents[idx].gen.max(self.agents[mi].gen) + 1;
let (pid, pid2) = (self.agents[idx].id, self.agents[mi].id);
self.agents[idx].mate_cd = self.p.mate_cooldown;
self.agents[mi].mate_cd = self.p.mate_cooldown;
// the brain grows at the end of the step, with the other births, in parallel
births.push(Birth { pa: Some(pa), gen, parent: pid, parent2: pid2, ang: None, a: idx, b: Some(mi), la, lb, chosen: chosen_l, pred });
}
}
}
// Asexual reproduction
let room2 = (self.agents.len() + newborns.len() + births.len()) < self.p.max_pop && (!pred || n_pred < self.p.pred_max);
let asex_ok = room2 && (self.p.sex_mode == "asexual" || self.p.sex_mode == "mixed");
let thr = self.p.repro_threshold * if self.p.sex_mode == "mixed" { self.p.asex_factor } else { 1.0 };
if asex_ok && self.agents[idx].energy >= thr && (self.p.repro_mode == "auto" || repro > 0.0) {
let ce = self.agents[idx].energy * self.p.child_frac;
self.agents[idx].energy -= ce + self.p.repro_cost;
let back = self.agents[idx].ang + std::f64::consts::PI + self.rng.range(-0.6, 0.6);
let dist = self.agents[idx].r * 2.4;
let cx = self.agents[idx].x + back.cos() * dist;
let cy = self.agents[idx].y + back.sin() * dist;
let mut gg = self.agents[idx].g.clone();
mutate(&mut gg, 1.0, &self.p, &mut self.rng);
gg.body.sex = self.rng.rint(2) as u8;
gg.body.eta = gg.body.eta.max(self.p.floor_eta);
let par_lin = self.agents[idx].lineage;
let pa = self.prepare_agent(gg, cx, cy, par_lin, ce, None);
let gen = self.agents[idx].gen + 1;
let pid = self.agents[idx].id;
let ang = self.agents[idx].ang + self.rng.range(-1.0, 1.0);
births.push(Birth { pa: Some(pa), gen, parent: pid, parent2: 0, ang: Some(ang), a: idx, b: None, la: par_lin, lb: par_lin, chosen: par_lin, pred });
if pred { n_pred += 1; } // counted at once, stillborn or not, as in the HTML version
}
if !self.agents[idx].immortal
&& (self.agents[idx].energy <= 0.0 || (self.p.lifespan > 0.0 && self.agents[idx].age > self.p.lifespan))
{
self.kill_agent_idx(idx, true);
}
}
// grow the brains of this step's births in parallel, then admit them in the order they were conceived
let p_ref = &self.p;
let pas: Vec<PreparedAgent> = births.iter_mut().map(|b| b.pa.take().expect("prepared agent")).collect();
let grown: Vec<Agent> = pas.into_par_iter().map(|pa| grow_agent(pa, p_ref)).collect();
for (bi, mut child) in births.into_iter().zip(grown) {
child.gen = bi.gen; child.parent = bi.parent; child.parent2 = bi.parent2;
if let Some(a) = bi.ang { child.ang = a; }
if !self.viable(&child) { self.stillborn += 1; SB[(bi.pred as usize) * 2 + (bi.b.is_some() as usize)].fetch_add(1, std::sync::atomic::Ordering::Relaxed); continue; }
BN[(bi.pred as usize) * 2 + (bi.b.is_some() as usize)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
match bi.b {
Some(mi) => {
let parents = if bi.la == bi.lb { vec![bi.la] } else { vec![bi.chosen, if bi.chosen == bi.la { bi.lb } else { bi.la }] };
self.speciate(&mut child, &parents);
self.agents[bi.a].kids += 1; self.agents[mi].kids += 1;
self.agents[bi.a].dopa += 0.5; self.agents[mi].dopa += 0.5;
self.sex_births += 1;
if bi.la != bi.lb { self.hybrids += 1; }
}
None => { self.speciate(&mut child, &[bi.la]); self.agents[bi.a].kids += 1; }
}
self.births += 1;
if let Some(l) = self.lineages.get_mut(&child.lineage) { l.max_gen = l.max_gen.max(child.gen); }
newborns.push(child);
}
self.agents.extend(newborns);
prof_add(4, _pt); let _pt = std::time::Instant::now();
// 6. Collisions
let n_all = self.agents.len();
for i in 0..n_all {
if self.agents[i].dead { continue; }
if self.p.track_states > 0 { continue; } // 1D track: the animal passes through the states; the ring has no walls
let mut ax = self.agents[i].x;
let mut ay = self.agents[i].y;
let r = self.agents[i].r;
let mut bumped = false;
self.grid_s.query(ax, ay, r + MAXOBJ_R, |tag| {
let (kind, oi) = decode_static(tag);
if kind == 2 { return; } // pellets don't block
let (ox, oy, orr) = if kind == 0 {
(self.trees[oi].x, self.trees[oi].y, self.trees[oi].r)
} else {
(self.rocks[oi].x, self.rocks[oi].y, self.rocks[oi].r)
};
let dx = ax - ox;
let dy = ay - oy;
let dd = dx.hypot(dy);
let m = r + orr;
if dd < m && dd > 1e-6 {
ax = ox + dx / dd * m;
ay = oy + dy / dd * m;
bumped = true;
}
});
self.grid_a.query(ax, ay, r + 16.0, |oid| {
let j = oid as usize;
if j == i || j >= n_all || self.agents[j].dead { return; }
let dx = ax - self.agents[j].x;
let dy = ay - self.agents[j].y;
let dd = dx.hypot(dy);
let m = r + self.agents[j].r;
if dd < m && dd > 1e-6 {
let push = (m - dd) * 0.5;
ax += dx / dd * push;
ay += dy / dd * push;
}
});
if ax < r { ax = r; bumped = true; } else if ax > self.p.w - r { ax = self.p.w - r; bumped = true; }
if ay < r { ay = r; bumped = true; } else if ay > self.p.h - r { ay = self.p.h - r; bumped = true; }
self.agents[i].x = ax;
self.agents[i].y = ay;
if bumped { self.agents[i].bump = 1.0; }
}
if self.p.track_states > 0 { self.track_visits(); }
prof_add(6, _pt); let _pt = std::time::Instant::now();
// Clean dead agents and pellets
self.agents.retain(|a| !a.dead);
self.pellets.retain(|p| !p.dead);
// 7. Reseed if population drops below floor
if self.p.reseed {
let pred_indices: Vec<usize> = self.agents.iter().enumerate().filter(|(_, a)| a.is_pred()).map(|(i, _)| i).collect();
if pred_indices.len() < self.p.pred_min && self.agents.len() < self.p.max_pop {
let x = self.rng.range(20.0, self.p.w - 20.0);
let y = self.rng.range(20.0, self.p.h - 20.0);
if !pred_indices.is_empty() {
let src_i = pred_indices[self.rng.rint(pred_indices.len())];
let g = self.agents[src_i].g.clone();
let lid = self.agents[src_i].lineage;
let gen = self.agents[src_i].gen;
self.spawn_at_floor(&g, x, y, lid, true, gen);
} else if let Some(fi) = self.founders.lineages.iter().position(|f| f.genome_list().first().map(|g| g.is_pred()).unwrap_or(false)) {
let gs = self.founders.lineages[fi].genome_list();
let g = gs[self.rng.rint(gs.len())].clone();
let lid = self.founder_lineage(fi);
self.spawn_at_floor(&g, x, y, lid, false, 0);
}
self.reseeds += 1;
}
let for_indices: Vec<usize> = self.agents.iter().enumerate().filter(|(_, a)| !a.is_pred()).map(|(i, _)| i).collect();
if for_indices.len() < self.p.min_pop && self.agents.len() < self.p.max_pop {
let x = self.rng.range(20.0, self.p.w - 20.0);
let y = self.rng.range(20.0, self.p.h - 20.0);
if !for_indices.is_empty() && self.rng.next_f64() < 0.5 {
let src_i = for_indices[self.rng.rint(for_indices.len())];
let g = self.agents[src_i].g.clone();
let lid = self.agents[src_i].lineage;
let gen = self.agents[src_i].gen;
self.spawn_at_floor(&g, x, y, lid, true, gen);
} else {
let fl: Vec<usize> = (0..self.founders.lineages.len())
.filter(|&i| self.founders.lineages[i].genome_list().first().map(|g| !g.is_pred()).unwrap_or(false))
.collect();
if !fl.is_empty() {
let fi = fl[self.rng.rint(fl.len())];
let gs = self.founders.lineages[fi].genome_list();
let g = gs[self.rng.rint(gs.len())].clone();
let lid = self.founder_lineage(fi);
self.spawn_at_floor(&g, x, y, lid, true, 0);
}
}
self.reseeds += 1;
}
}
prof_add(7, _pt); let _pt = std::time::Instant::now();
// 8. Sample statistics every 2 seconds
if (self.t / 2.0).floor() != ((self.t - dt) / 2.0).floor() {
self.sample();
}
prof_add(8, _pt);
}
pub fn sample(&mut self) {
let mut by: BTreeMap<u32, usize> = BTreeMap::new();
let (mut e, mut syn, mut gen, mut integ, mut indir, mut recur, mut da_c, mut learn) =
(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
let mut np = 0usize;
for a in &self.agents {
if a.is_pred() { np += 1; }
*by.entry(a.lineage).or_insert(0) += 1;
e += a.energy;
syn += a.net.e as f64;
da_c += a.net.da.len() as f64;
learn += a.changed_syn() as f64;
integ += a.cx.integ as f64;
indir += a.cx.indir;
if a.cx.recur > 0 { recur += 1.0; }
gen += a.gen as f64;
}
let n = self.agents.len();
let nf = n.max(1) as f64;
let mut fruit = 0u64;
let mut tr = vec![0usize; self.species.len()];
for t in &self.trees {
fruit += t.fruit.floor().max(0.0) as u64;
if t.sp < tr.len() { tr[t.sp] += 1; }
}
for l in self.lineages.values_mut() {
l.alive = by.get(&l.id).copied().unwrap_or(0);
l.peak = l.peak.max(l.alive);
}
self.history.push(HistorySample {
t: self.t, n, pred: np, prey: n - np, by, fruit, tr,
pellets: self.pellets.len(),
e: if n > 0 { e / nf } else { 0.0 },
syn: if n > 0 { syn / nf } else { 0.0 },
gen: if n > 0 { gen / nf } else { 0.0 },
integ: if n > 0 { integ / nf } else { 0.0 },
indir: if n > 0 { indir / nf } else { 0.0 },
recur: if n > 0 { recur / nf } else { 0.0 },
da: if n > 0 { da_c / nf } else { 0.0 },
learn: if n > 0 { learn / nf } else { 0.0 },
});
if self.history.len() > 1800 {
let mut keep = Vec::with_capacity(900);
for (i, item) in self.history.drain(..).enumerate() {
if i % 2 == 0 { keep.push(item); }
}
self.history = keep;
}
}
}
fn make_habitat(rng: &mut Mulberry32) -> Habitat {
let mut bumps = Vec::with_capacity(7);
for _ in 0..7 {
let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
bumps.push([
(rng.next_f64() * 1000.0).round() / 1000.0,
(rng.next_f64() * 1000.0).round() / 1000.0,
(rng.range(0.08, 0.2) * 1000.0).round() / 1000.0,
(sign * rng.range(0.15, 0.35) * 1000.0).round() / 1000.0,
]);
}
Habitat { th: (rng.range(0.0, TAU) * 1000.0).round() / 1000.0, bumps }
}

pub struct PreparedAgent { pub g: Genome, pub x: f64, pub y: f64, pub lineage: u32, pub energy: f64, pub ds: u32, pub ang: f64, pub clock_ph: f64, pub id: u64 }
/// Grows the brain of a prepared agent. It draws nothing from the world's random stream, so births can grow in parallel.
pub fn grow_agent(pa: PreparedAgent, p: &Params) -> Agent {
let PreparedAgent { g, x, y, lineage, energy, ds, ang, clock_ph, id } = pa;
let _pd = std::time::Instant::now();
// as in the HTML game: a genome whose development fails gets a blank brain (which then fails the floor: stillborn)
let tis = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| develop(&g, ds, p))) {
Ok(t) => t,
Err(_) => { let mut blank = g.clone(); blank.dev.schedule.clear(); develop(&blank, 1, p) }
};
prof_add(5, _pd);
let w0tis = tis.syn.w.clone();
let cx = tis.brain_stats();
let net = compile_net(&tis, p);
let st = new_net_state(&net, ds ^ 0x9e3779b9);
let r = if g.is_pred() { p.pred_size } else { p.body_size };
Agent {
id,
x: x.clamp(0.0, p.w),
y: y.clamp(0.0, p.h),
ang, r, energy, age: 0.0, gen: 0, lineage, parent: 0, parent2: 0,
eat_cd: 0.0, mate_cd: 0.0, kills: 0, good: 0.0, bad: 0.0, bump: 0.0, dopa: 0.0,
kids: 0, eaten: 0, poisoned: 0, tries: 0, visit_count: 0, visit_t_in: 0.0, visit_meals_in: 0, visit_tries_in: 0, visit_force_mode: 0, visit_force_chg: false, prev_visit_forced: false, frozen: false, immortal: false, dead: false,
clock_ph, last_fwd: 0.0, meal_t: Vec::new(), sp_meals: Vec::new(), food_e: 0.0, rich_meals: 0, meal_avg: 0.0, pending: Vec::new(), gut: Vec::new(),
inp: [0.0; NIN], w_hit: [0.0; 4], w_f: [0; 4],
g, dev_seed: ds, tis, w0tis, cx, net, st, rt: BrainRuntime::default(),
}
}

/// A birth decided during a step; its brain grows at the end of the step.
struct Birth { pa: Option<PreparedAgent>, gen: u32, parent: u64, parent2: u64, ang: Option<f64>, a: usize, b: Option<usize>, la: u32, lb: u32, chosen: u32, pred: bool }

#[cfg(test)]
mod taste_tests {
use super::*;
use crate::genome::{default_founders, FoundersFile};
use crate::params::default_species;
/// The taste inputs name the species of the fruit under the mouth, and only that one.
#[test]
fn taste_inputs_name_the_species_under_the_mouth() {
for sp in 0..3 {
let mut p = Params::default();
p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false;
let mut w = World::from_empty(1, p, default_species(), FoundersFile { world: None, lineages: vec![] });
w.add_tree(500.0, 500.0, sp, Some(16.0), false, Some(1000.0), None);
let n = w.trees.len();
w.trees[n - 1].fruit = 4.0;
let g = default_founders().lineages[0].genome_list()[0].clone();
let lid = w.new_lineage("taste test".into(), 0.0, &g, 0);
let mut a = w.build_agent(g, 500.0 - 16.0 - 6.0, 500.0, lid, 100.0, Some(1));
a.ang = 0.0;
w.agents.push(a);
w.tick();
let inp = &w.agents[0].inp;
assert_eq!(inp[2], 1.0, "mouth");
for k in 0..3 { assert_eq!(inp[TASTE0 + k], if k == sp { 1.0 } else { 0.0 }, "taste{} next to a tree of species {}", k, sp); }
}
}
/// Rule epochs: a new rule at every epoch, never twice the same in a row, several families, and toxicity as the rule says.
#[test]
fn rule_epochs_change_the_rule_and_set_toxicity() {
let mut p = Params::default();
p.rule_epoch = 2.0; p.rule_families = "species,time,conj,rich,delayed".into();
p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false;
let mut w = World::from_empty(3, p, default_species(), FoundersFile { world: None, lineages: vec![] });
let (mut epochs, mut fams, mut last): (Vec<u64>, std::collections::BTreeSet<String>, Option<Rule>) = (vec![], Default::default(), None);
for _ in 0..(30 * 24) {
w.tick();
let r = w.rule.clone().expect("a rule from the first step");
let day = w.is_day();
for sp in 0..3 {
let expect = match r.family.as_str() { "species" | "delayed" => sp == r.sp, "time" => r.night != day, "conj" => sp == r.sp && r.night != day, _ => false };
assert_eq!(w.is_toxic(sp), expect, "{:?}, day {}, species {}", r, day, sp);
}
if epochs.last() != Some(&r.epoch) {
if let Some(l) = &last { assert!(!(l.family == r.family && l.sp == r.sp && l.night == r.night), "same rule twice: {:?}", r); }
epochs.push(r.epoch);
fams.insert(r.family.clone());
last = Some(r);
}
}
assert!(epochs.len() >= 11, "a new rule every 2 s: {:?}", epochs);
assert!(fams.len() >= 3, "several families: {:?}", fams);
}
/// senseLinks: the rule generalist reads no energy input; "energy" links it once (two switchable projections), a second
/// call adds nothing, and "unconnected" finds every base input it does not read; with p0 = 0 the brain grows the same.
#[test]
fn sense_links_add_switchable_projections_once() {
let ff: FoundersFile = serde_json::from_str(include_str!("../lab/rule_generalist.json")).unwrap();
let g0 = ff.lineages[0].genome_list()[0].clone();
let mut g = g0.clone();
assert_eq!(crate::genome::add_sense_links(&mut g, "energy"), 1);
assert_eq!(crate::genome::add_sense_links(&mut g, "energy"), 0, "idempotent");
let n = g.dev.schedule.iter().filter_map(|e| e.params.get("projections").and_then(|v| v.as_array()))
.flat_map(|a| a.iter()).filter(|p| p.get("tag").and_then(|t| t.as_str()) == Some("sense")).count();
assert_eq!(n, 2);
let mut gu = g0.clone();
assert_eq!(crate::genome::add_sense_links(&mut gu, "unconnected"), 13);
assert_eq!(crate::genome::add_sense_links(&mut gu, "bias,day,taste0"), 0, "inputs already read are left alone");
}
/// ruleSeeded: two worlds of the same seed whose random numbers differ (here mixed trees in one) meet the same rules at
/// the same times; without it, their rules differ.
#[test]
fn rule_seeded_gives_the_same_rules_in_every_world_of_a_seed() {
let rules = |seeded: bool, mix: f64| {
let mut p = Params::default();
p.rule_epoch = 2.0; p.rule_families = "species,time,conj,rich,delayed,timetable".into(); p.rule_seeded = seeded;
p.tree_mix = mix; p.reseed = false; p.min_pop = 0;
let mut w = World::new(9, p, default_species(), FoundersFile { world: None, lineages: vec![] });
let mut out: Vec<(u64, String, usize, bool)> = vec![];
for _ in 0..(30 * 80) {
w.tick();
let r = w.rule.clone().unwrap();
if out.last().map(|x| x.0) != Some(r.epoch) { out.push((r.epoch, r.family, r.sp, r.night)); }
}
out
};
let (a, b) = (rules(true, 0.0), rules(true, 1.0));
assert!(a.len() >= 39, "a rule every 2 s: {}", a.len());
assert_eq!(a, b, "same seed, same rules");
assert_ne!(rules(false, 0.0), rules(false, 1.0), "without ruleSeeded, the world's random numbers decide");
}
/// treeMix: with 0, a tree's nearest neighbour is mostly of its own species (one-species patches); with 1, species are mixed
/// (same species about one time in three), at the start and among the trees born from seeds.
#[test]
fn tree_mix_mixes_species_at_the_start_and_from_seeds() {
let same = |w: &World| {
let t = &w.trees;
let mut k = 0usize;
for (i, a) in t.iter().enumerate() {
let j = (0..t.len()).filter(|&j| j != i).min_by(|&x, &y| {
let dx = (t[x].x - a.x).hypot(t[x].y - a.y); let dy = (t[y].x - a.x).hypot(t[y].y - a.y); dx.partial_cmp(&dy).unwrap() }).unwrap();
if t[j].sp == a.sp { k += 1; }
}
k as f64 / t.len() as f64
};
for (mix, lo, hi) in [(0.0, 0.65, 1.01), (1.0, 0.15, 0.5)] {
let mut p = Params::default();
p.tree_mix = mix; p.habitat_on = false; p.reseed = false; p.min_pop = 0;
let mut w = World::new(5, p, default_species(), FoundersFile { world: None, lineages: vec![] });
let s0 = same(&w);
assert!(s0 >= lo && s0 < hi, "treeMix {}: share of nearest neighbours of the same species at the start {:.2}", mix, s0);
let n0 = w.trees.len();
w.trees.truncate(n0 / 4);
for _ in 0..(30 * 600) { w.tick(); }
let born: Vec<_> = w.trees.iter().filter(|t| t.age < 590.0).map(|t| t.sp).collect();
assert!(born.len() >= 20, "trees born from seeds: {}", born.len());
let s1 = same(&w);
assert!(s1 >= lo - 0.1 && s1 < hi, "treeMix {}: same-species share after 600 s of seeding {:.2} ({} trees, {} born)", mix, s1, w.trees.len(), born.len());
}
}
/// The social inputs see a forager that has just eaten on the correct side, only in brains with the social_cells stage.
#[test]
fn social_inputs_see_an_eater_on_the_correct_side() {
use crate::genome::StageEntry;
for (side, bearing) in [(0usize, -std::f64::consts::FRAC_PI_3), (1usize, std::f64::consts::FRAC_PI_3)] {
let mut p = Params::default();
p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false;
let mut w = World::from_empty(1, p, default_species(), FoundersFile { world: None, lineages: vec![] });
let plain = default_founders().lineages[0].genome_list()[0].clone();
let mut seer = plain.clone();
seer.dev.schedule.insert(0, StageEntry { op: "social_cells".into(), params: Default::default(), repeat: None, on: None, hidden: None });
seer.rebuild_cache();
let lid = w.new_lineage("social test".into(), 0.0, &seer, 0);
for g in [seer.clone(), plain.clone()] {
let mut a = w.build_agent(g, 500.0, 500.0, lid, 100.0, Some(1));
a.ang = 0.0;
w.agents.push(a);
}
let mut e = w.build_agent(plain.clone(), 500.0 + 100.0 * bearing.cos(), 500.0 + 100.0 * bearing.sin(), lid, 100.0, Some(2));
e.good = 1.0;
w.agents.push(e);
w.tick();
let inp = &w.agents[0].inp;
// 100 units away (range 200), 60 degrees to one side, just ate: 1 - exp(-2 * 0.5) = 0.632 (the HTML game gives the same)
assert!((inp[SEE0 + side] - (1.0 - (-1.0f64).exp())).abs() < 1e-9, "eater on side {}: {:?}", side, &inp[SEE0..SEE0 + 2]);
assert_eq!(inp[SEE0 + 1 - side], 0.0, "the other eye sees nothing");
let blind = &w.agents[1].inp;
assert_eq!((blind[SEE0], blind[SEE0 + 1]), (0.0, 0.0), "brains without the stage get no social input");
}
}
}

/// The signal of a good meal of value `v`: `v` itself, or with rewardRpe > 0 `v` minus the running mean of past values
/// (then the mean moves toward `v`).
fn rpe_signal(a: &mut Agent, v: f64, rate: f64) -> f64 {
    if rate <= 0.0 { return v; }
    let s = v - a.meal_avg;
    a.meal_avg += rate.min(1.0) * s;
    s
}

#[cfg(test)]
mod track_tests {
use super::*;
use crate::genome::default_founders;
use crate::params::default_species;
fn track_world(seed: u32, fams: &str) -> World {
let mut p = Params::default();
p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false; p.predation = false; p.pred_min = 0; p.pred_max = 0;
p.repro_threshold = 1e9; p.mate_threshold = 1e9;
p.w = 900.0; p.h = 200.0; p.track_states = 6; p.track_log = true;
p.rule_epoch = 2.0; p.rule_families = fams.into(); p.rule_seeded = true;
let ff = default_founders();
let one = FoundersFile { world: None, lineages: vec![crate::genome::FounderLineage { name: "f".into(), count: 1, genome: Some(ff.lineages[0].genome_list()[0].clone()), genomes: None }] };
World::new(seed, p, default_species(), one)
}
/// The track: six states in a line (species 0, 1, 2, 0, 1, 2), no rocks; the animal stays on the line, facing forward,
/// never leaves the ring, and each visit of a state is recorded with the state's species.
#[test]
fn track_keeps_the_animal_on_the_ring_and_records_visits() {
let mut w = track_world(7, "species");
assert_eq!(w.trees.len(), 6);
assert!(w.rocks.is_empty());
for (k, t) in w.trees.iter().enumerate() { assert_eq!(t.sp, k % 3); assert_eq!(t.y, 100.0); }
assert_eq!(w.agents.len(), 1);
for _ in 0..(120 * 24) {
w.agents[0].immortal = true;
w.tick();
let a = &w.agents[0];
assert_eq!(a.ang, 0.0); assert_eq!(a.y, 100.0);
assert!(a.x >= 0.0 && a.x < 900.0, "x {}", a.x);
}
for v in &w.visits { assert_eq!(v.sp, w.trees[v.state].sp); assert!(v.t_out >= v.t_in); }
}
/// Standing in a state, the animal smells its species even when the state has no fruit left (no fruit signal ahead).
#[test]
fn track_taste_names_the_state_even_without_fruit() {
let mut w = track_world(7, "species");
let x = w.trees[1].x;
w.trees[1].fruit = 0.0;
w.agents[0].x = x; w.agents[0].immortal = true;
w.tick();
let inp = &w.agents[0].inp;
assert_eq!(inp[2], 1.0, "mouth");
for k in 0..3 { assert_eq!(inp[TASTE0 + k], if k == 1 { 1.0 } else { 0.0 }); }
}
/// Rule family "coupled": the same pair of species all life; in every epoch one of the pair is rich and the other toxic,
/// both orders occur, and the third species is never toxic.
#[test]
fn coupled_rule_keeps_its_pair_and_flips_its_sign() {
for seed in [1u32, 2, 3, 4] {
let mut w = track_world(seed, "coupled");
let mut pair: Option<(usize, usize)> = None;
let mut orders = std::collections::BTreeSet::new();
for _ in 0..(200 * 24) {
w.agents[0].immortal = true;
w.tick();
let r = w.rule.clone().unwrap();
assert_eq!(r.family, "coupled");
assert_ne!(r.sp, r.prev);
let p2 = (r.sp.min(r.prev), r.sp.max(r.prev));
if let Some(pp) = pair { assert_eq!(pp, p2, "the pair changed"); } else { pair = Some(p2); }
orders.insert(r.sp);
for sp in 0..3 { assert_eq!(w.is_toxic(sp), sp == r.prev); }
}
assert_eq!(orders.len(), 2, "both signs of the pair occur (seed {})", seed);
}
}
/// Sensory preconditioning ("precond"): Phase 1 is safe (zero poison) with paired species (a,b) close together;
/// at precondPhase1, states jump to uniform 150px spacing and shuffled species, and "infer" beats "learn1" and "tour".
#[test]
fn precond_phase_transition_and_references() {
let run_pol = |pol: &str, seed: u32| -> (f64, u64, bool, Vec<f64>) {
let mut p = Params::default();
p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false; p.predation = false; p.pred_min = 0; p.pred_max = 0;
p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.w = 900.0; p.h = 200.0; p.track_states = 6; p.track_log = true;
p.rule_epoch = 60.0; p.rule_families = "precond".into(); p.rule_seeded = true; p.precond_phase1 = 240.0; p.toxic_harm = 5.0; p.rule_rich_mul = 3.0;
p.track_policy = pol.into();
let ff = default_founders();
let one = FoundersFile { world: None, lineages: vec![crate::genome::FounderLineage { name: "f".into(), count: 1, genome: Some(ff.lineages[0].genome_list()[0].clone()), genomes: None }] };
let mut w = World::new(seed, p, default_species(), one);
w.agents[0].immortal = true;
for _ in 0..(30 * 239) { w.tick(); }
assert!(!w.precond_switched, "phase 2 switched too early");
assert_eq!(w.toxic_meals, 0, "phase 1 must have zero toxic meals");
assert!((w.trees[1].x - w.trees[0].x - 57.0).abs() < 1e-6);
for _ in 0..(30 * 361) { w.tick(); }
assert!(w.precond_switched, "phase 2 did not switch");
let xs: Vec<f64> = w.trees.iter().map(|t| t.x).collect();
(w.agents[0].food_e, w.toxic_meals, w.precond_switched, xs)
};
let mut sum_tour = 0.0;
let mut sum_learn1 = 0.0;
let mut sum_infer = 0.0;
for seed in 1u32..=12 {
let (et, _, _, _) = run_pol("tour", seed);
let (el, _, _, _) = run_pol("learn1", seed);
let (ei, _, sw, xs) = run_pol("infer", seed);
assert!(sw);
for (k, &x) in xs.iter().enumerate() { assert!((x - (k as f64 + 0.5) * 150.0).abs() < 1e-6); }
sum_tour += et; sum_learn1 += el; sum_infer += ei;
}
assert!(sum_infer > sum_learn1 && sum_learn1 > sum_tour, "expected infer ({}) > learn1 ({}) > tour ({})", sum_infer, sum_learn1, sum_tour);
}
#[test]
fn precond_epoch8_night_is_balanced() {
let ff = default_founders();
let one = FoundersFile { world: None, lineages: vec![crate::genome::FounderLineage { name: "f".into(), count: 1, genome: Some(ff.lineages[0].genome_list()[0].clone()), genomes: None }] };
let mut n_true = 0usize;
for seed in 1_000_001u32..1_000_049 {
let mut p = Params::default();
p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false; p.predation = false; p.pred_min = 0; p.pred_max = 0;
p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.w = 900.0; p.h = 200.0; p.track_states = 6; p.track_log = true;
p.rule_epoch = 30.0; p.rule_families = "precond".into(); p.rule_seeded = true; p.precond_phase1 = 240.0; p.toxic_harm = 16.0; p.rule_rich_mul = 3.0;
let mut w = World::new(seed, p, default_species(), one.clone());
w.agents[0].immortal = true;
w.t = 240.0;
w.switch_precond_phase2();
if w.rule.as_ref().unwrap().night { n_true += 1; }
}
assert!((16..=32).contains(&n_true), "expected balanced epoch 8 night across 48 seeds, got {}/48", n_true);
}
}

#[cfg(test)]
mod patch_tests {
use super::*;
fn patch_world(seed: u32, shuffle: bool) -> World {
let mut p = Params::default();
p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.w = 525.0; p.h = 200.0; p.track_states = 3;
p.patch_task = true; p.patch_shuffle = shuffle; p.toxic_rule = "none".into(); p.min_pop = 0; p.reseed = false;
let ff: FoundersFile = serde_json::from_str(include_str!("../lab/wm_founders.json")).unwrap();
World::new(seed, p, crate::params::default_species(), ff)
}
/// Late in a life (after 1000 s), a reward still gives a positive reward prediction error and a failed attempt a
/// negative one, with the "bad" input on (review of batch pt1, 2026-12-11: before the fix, the meal average locked at 1 and
/// dopamine stayed at 0 on hits and misses)
#[test]
fn patch_task_hits_and_misses_both_move_dopamine_late_in_life() {
let mut w = patch_world(5, false);
w.p.reward_rpe = 0.2; w.p.reward_by_energy = true;
w.p.track_policy = "patchTheta".into(); w.p.track_policy_theta = 0.0;
w.agents.retain(|a| !a.is_pred()); w.agents.truncate(1);
assert_eq!(w.agents.len(), 1, "one forager");
for a in w.agents.iter_mut() { a.immortal = true; }
let (mut up, mut down, mut bad_on) = (0, 0, 0);
let mut prev = 0.0;
for _ in 0..((1100.0 / DT) as usize) {
w.tick();
if w.t < 1000.0 { continue; }
let a = w.agents.iter().find(|a| !a.is_pred()).unwrap();
if a.dopa > prev + 0.05 { up += 1; }
if a.dopa < prev - 0.05 { down += 1; }
if a.bad > 0.99 { bad_on += 1; }
prev = a.dopa;
}
assert!(up >= 3 && down >= 3 && bad_on >= 3, "late hits raise and misses lower dopamine: up {} down {} bad {}", up, down, bad_on);
}
/// Visits of the patch task log their attempts and the p of the state at leaving (batch pt2 behavioural reading): a
/// threshold policy leaves at p below its threshold, makes at least as many attempts as meals, and almost every attempt falls inside a visit
#[test]
fn patch_visits_log_attempts_and_leaving_p() {
let mut w = patch_world(7, true);
w.p.track_log = true;
w.p.track_policy = "patchTheta".into(); w.p.track_policy_theta = 0.5;
w.agents.retain(|a| !a.is_pred()); w.agents.truncate(1);
for a in w.agents.iter_mut() { a.immortal = true; }
for _ in 0..((600.0 / DT) as usize) { w.tick(); }
w.track_flush();
let tries_all = w.agents[0].tries;
let vs: Vec<&Visit> = w.visits.iter().filter(|v| v.tries > 0).collect();
assert!(vs.len() >= 10, "visits with attempts: {}", vs.len());
for v in &vs {
assert!(v.tries >= v.good, "attempts {} >= meals {}", v.tries, v.good);
assert!(v.p_out >= 0.2 - 1e-9 && v.p_out <= 1.0 + 1e-9, "p at leaving {}", v.p_out);
}
let left: Vec<&&Visit> = vs.iter().filter(|v| v.t_out < w.t - 1e-6).collect();
let below = left.iter().filter(|v| v.p_out < 0.5).count();
assert!(below * 10 >= left.len() * 9, "a threshold policy leaves below its threshold: {}/{}", below, left.len());
let logged: u32 = w.visits.iter().map(|v| v.tries).sum();
// food contact reaches a little beyond the zone edge, so an attempt can fall outside a visit (1 of 52 here)
assert!(logged <= tries_all && logged * 20 >= tries_all * 19, "attempts inside visits: {} of {}", logged, tries_all);
}
/// patchTauSet (batch pt2): each life draws its regrowth time from the set, the same for the same seed
#[test]
fn patch_tau_set_draws_the_regrowth_time_per_life() {
let mut seen = std::collections::BTreeSet::new();
for seed in 1..60 {
let mut p = Params::default();
p.w = 525.0; p.h = 200.0; p.track_states = 3; p.patch_task = true; p.toxic_rule = "none".into();
p.min_pop = 0; p.reseed = false; p.patch_tau_set = vec![18.0, 36.0, 72.0];
let ff: FoundersFile = serde_json::from_str(include_str!("../lab/wm_founders.json")).unwrap();
let w1 = World::new(seed, p.clone(), crate::params::default_species(), ff.clone());
let w2 = World::new(seed, p, crate::params::default_species(), ff);
assert_eq!(w1.p.patch_tau, w2.p.patch_tau);
assert!([18.0, 36.0, 72.0].contains(&w1.p.patch_tau));
seen.insert(w1.p.patch_tau as i64);
}
assert_eq!(seen.len(), 3, "all three regrowth times occur: {:?}", seen);
}
/// Forced visits (`patchForce`): at each arrival ~25% short (leave by 0.4*med), ~25% long (stay >= 1.6*med), ~50% normal
#[test]
fn patch_force_overrides_short_and_long_stays() {
let mut w = patch_world(9, true);
w.p.patch_force = true;
w.p.patch_force_med = vec![50.0, 50.0, 50.0];
w.p.track_log = true;
w.agents.retain(|a| !a.is_pred()); w.agents.truncate(1);
for a in w.agents.iter_mut() { a.immortal = true; }
let mut seen_short = 0usize;
let mut seen_long = 0usize;
for _ in 0..((1200.0 / DT) as usize) {
w.tick();
let a = &w.agents[0];
if a.visit_force_mode == 1 { seen_short += 1; }
if a.visit_force_mode == 2 { seen_long += 1; }
}
w.track_flush();
assert!(seen_short > 0 && seen_long > 0, "both short {} and long {} modes occurred", seen_short, seen_long);
let prev_forced = w.visits.iter().filter(|v| v.t_out - v.t_in >= 1.55 * 50.0).count();
assert!(prev_forced >= 1, "at least one forced long visit reached >= 1.6*med: {}", prev_forced);
}
/// Perturbation current (`push_weights`) acts only once the agent enters the state preceding `push_target_pmax_next`
#[test]
fn push_current_only_acts_in_target_state() {
let mut w1 = patch_world(11, false);
w1.p.track_policy = "patchTheta".into(); w1.p.track_policy_theta = 0.99;
for a in w1.agents.iter_mut() { a.immortal = true; }
let mut w2 = patch_world(11, false);
w2.p.track_policy = "patchTheta".into(); w2.p.track_policy_theta = 0.99;
for a in w2.agents.iter_mut() { a.immortal = true; }
let n = w1.agents[0].net.n;
w2.push_weights = vec![2000; n];
w2.push_target_pmax_next = Some(1.0); // only when next state has p_max == 1.0 (i.e. currently in state 0)
let mut entered_state0 = false;
let mut diff_before = 0i64;
let mut diff_state0 = 0i64;
for _ in 0..((120.0 / DT) as usize) {
w1.tick();
w2.tick();
let st1 = w1.agent_track_state(w1.agents[0].id);
let st2 = w2.agent_track_state(w2.agents[0].id);
assert_eq!(st1, st2);
if st1 == Some(0) { entered_state0 = true; }
let d = (w2.agents[0].rt.spikes as i64 - w1.agents[0].rt.spikes as i64).abs();
if !entered_state0 { diff_before += d; }
else if st1 == Some(0) { diff_state0 += d; }
}
assert_eq!(w1.patch_pmax, vec![0.7, 1.0, 0.3]);
assert_eq!(diff_before, 0, "no push applied before entering target state: {}", diff_before);
assert!(entered_state0 && diff_state0 > 0, "push acted in target state: entered {} diff {}", entered_state0, diff_state0);
}
/// The patch task: the maxima are those of the settings (permuted at each life with patchShuffle), and a state with
/// nobody in it replenishes towards its maximum
#[test]
fn patch_task_sets_and_replenishes_the_states() {
let w = patch_world(3, false);
assert_eq!(w.patch_pmax, vec![0.7, 1.0, 0.3]);
let mut seen = std::collections::BTreeSet::new();
for seed in 1..40 {
let w = patch_world(seed, true);
let mut s = w.patch_pmax.clone(); s.sort_by(|a, b| a.total_cmp(b));
assert_eq!(s, vec![0.3, 0.7, 1.0]);
seen.insert(format!("{:?}", w.patch_pmax));
}
assert!(seen.len() >= 4, "shuffling gives several orders: {:?}", seen);
let mut w = patch_world(3, false);
w.patch_p = vec![0.2, 0.2, 0.2];
w.track_zone.clear(); w.track_tries_in.clear();
w.agents.clear();
for _ in 0..((36.0 / DT) as usize) { w.tick(); }
for j in 0..3 {
let want = w.patch_pmax[j] - (w.patch_pmax[j] - 0.2) * 0.9;
assert!((w.patch_p[j] - want).abs() < 1e-6, "state {} replenishes as p_max - (p_max - p) R^(t/tau): {} vs {}", j, w.patch_p[j], want);
}
}
}
