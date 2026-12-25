use crate::jsmath::JsMath;
use crate::expr::compile_expr;
use crate::genome::{resolve_f64, resolve_genes, Genome};
use crate::lif::{coactivity, compile_net, new_net_state, run_brain, sim_tissue, spike_counts, BrainRuntime, PlasticityCfg};
use crate::params::{
io_position, io_tag, receptor_index, transmitter_index, Params, DT, IN_LABELS, MOTOR_TYPE,
NIN, NIN_BASE, BAND0, NOUT, OUT_LABELS, SEE0, TASTE0, RECEPTORS, SENSOR_TYPE, TAG_K,
};
use crate::rng::Stream;
use crate::tissue::{clip01, clip_w, norm3, sigm, to_delay, CellInit, FieldDef, SecretedCue, Tissue};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
fn p_f64(m: &Map<String, Value>, k: &str, def: f64) -> f64 {
m.get(k).and_then(resolve_f64).unwrap_or(def)
}
fn p_usize(m: &Map<String, Value>, k: &str, def: usize) -> usize {
m.get(k).and_then(resolve_f64).map(|v| v.round().max(0.0) as usize).unwrap_or(def)
}
fn p_i32(m: &Map<String, Value>, k: &str, def: i32) -> i32 {
m.get(k).and_then(resolve_f64).map(|v| v.round() as i32).unwrap_or(def)
}
fn p_bool(m: &Map<String, Value>, k: &str, def: bool) -> bool {
m.get(k).and_then(|v| v.as_bool()).unwrap_or(def)
}
fn p_str<'a>(m: &'a Map<String, Value>, k: &str, def: &'a str) -> &'a str {
m.get(k).and_then(|v| v.as_str()).unwrap_or(def)
}
fn p_vec3(m: &Map<String, Value>, k: &str, def: [f64; 3]) -> [f64; 3] {
if let Some(arr) = m.get(k).and_then(|v| v.as_array()) {
[
arr.get(0).and_then(resolve_f64).unwrap_or(def[0]),
arr.get(1).and_then(resolve_f64).unwrap_or(def[1]),
arr.get(2).and_then(resolve_f64).unwrap_or(def[2]),
]
} else {
def
}
}
/// Sensory cells for the inputs `ks` that are made by a stage, not at the start of development (none twice)
fn add_sensor_cells(t: &mut Tissue, ks: std::ops::Range<usize>) {
for k in ks {
if (0..t.n).any(|i| t.role[i] == 1 && t.io[i] == k as i32) { continue; }
let q = io_position(1, k);
let mut c = CellInit::default_cell();
c.x = q[0]; c.y = q[1]; c.z = q[2];
c.role = 1; c.io = k as i32; c.typ = SENSOR_TYPE;
c.mode = 1; c.cyc = 0; c.tx = 1; c.expr = Some(io_tag(1, k));
t.add_cell(c);
}
}
pub fn develop(g: &Genome, seed: u32, p: &Params) -> Tissue {
let mut t = Tissue::new();
t.da_space = g.body.da_space;
t.da_rec_out = g.body.da_rec_out;
t.da_rec_hid = g.body.da_rec_hid;
t.da_cut = g.body.da_cut;
t.set_k(TAG_K);
for k in 0..NIN_BASE {
let q = io_position(1, k);
let mut c = CellInit::default_cell();
c.x = q[0]; c.y = q[1]; c.z = q[2];
c.role = 1; c.io = k as i32; c.typ = SENSOR_TYPE;
c.mode = 1; c.cyc = 0; c.tx = 1; c.expr = Some(io_tag(1, k));
t.add_cell(c);
}
for k in 0..NOUT {
let q = io_position(2, k);
let mut c = CellInit::default_cell();
c.x = q[0]; c.y = q[1]; c.z = q[2];
c.role = 2; c.io = k as i32; c.typ = MOTOR_TYPE;
c.cyc = 0; c.tx = 1; c.expr = Some(io_tag(2, k));
t.add_cell(c);
}
for (name, src) in &g.dev.fields {
if let Ok(Some(expr)) = compile_expr(src) {
t.fields.insert(name.clone(), FieldDef::Analytic(expr));
}
}
let mut last_raster = None;
let mut dump_count: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
for (si, entry) in g.dev.schedule.iter().enumerate() {
if entry.on == Some(false) {
continue;
}
let reps = entry.repeat.as_ref()
.and_then(resolve_f64)
.map(|v| v.round().clamp(0.0, 30.0) as usize)
.unwrap_or(1);
for r in 0..reps {
t.stage = (si as f64) + (r as f64) / 100.0;
let mut strm = Stream::new(seed, &format!("{}#{}#{}", entry.op, si, r));
run_stage(&entry.op, &entry.params, &mut t, &mut strm, g, p, &mut last_raster);
t.compact();
if let Ok(dump_spec) = std::env::var("WO_DUMP") { let (dump_op, dump_n) = dump_spec.split_once(':').map(|(a, b)| (a.to_string(), b.parse::<usize>().unwrap_or(1))).unwrap_or((dump_spec.clone(), 1));
if dump_op == entry.op { *dump_count.entry(entry.op.clone()).or_insert(0) += 1; }
if dump_op == entry.op && dump_count.get(&entry.op) == Some(&dump_n) {
let cells: Vec<serde_json::Value> = (0..t.n).map(|i| serde_json::json!({"x": t.x[i], "y": t.y[i], "z": t.z[i], "e": t.expr[i], "thr": t.thr[i], "sign": t.sign[i], "tx": t.tx[i], "ib": t.ib[i], "alive": t.alive[i], "role": t.role[i], "type": t.typ[i], "gen": t.gen[i], "cyc": t.cyc[i], "region": t.region[i], "parent": t.parent[i], "birth": t.birth[i]})).collect();
let syn: Vec<serde_json::Value> = (0..t.syn.pre.len()).map(|k| serde_json::json!([t.syn.pre[k], t.syn.post[k], t.syn.w[k], t.syn.d[k], t.syn.plastic[k]])).collect();
eprintln!("DUMP {}", serde_json::json!({"cells": cells, "syn": syn, "nodes": [t.nodes.x.clone(), t.nodes.y.clone(), t.nodes.z.clone()], "comp": t.nodes.comp.clone(), "path": t.nodes.path.clone()}));
} }
if std::env::var_os("WO_TRACE").is_some() {
let sx: f64 = t.x.iter().sum::<f64>() + t.y.iter().sum::<f64>() + t.z.iter().sum::<f64>();
let sw: i64 = t.syn.w.iter().map(|&w| w as i64).sum();
let se: f64 = t.expr.iter().map(|e| e.iter().sum::<f64>()).sum();
let sth: i64 = t.thr.iter().map(|&v| v as i64).sum();
let stx: i64 = t.tx.iter().map(|&v| v as i64).sum::<i64>() * 1000 + t.sign.iter().map(|&v| v as i64).sum::<i64>();
let sib: i64 = t.ib.iter().map(|&v| v as i64).sum();
eprintln!("TRACE {} {}#{} n={} E={} nodes={} sx={:.6} sw={} se={:.6} sth={} stx={} sib={}", seed, entry.op, r, t.n, t.syn.pre.len(), t.nodes.x.len(), sx, sw, se, sth, stx, sib);
}
}
}
// Final freeze
for k in 0..t.syn.pre.len() {
t.syn.w[k] = clip_w(t.syn.w[k] as f64);
t.syn.d[k] = t.syn.d[k].clamp(1, 31);
}
t
}
fn run_stage(
op: &str,
pm: &Map<String, Value>,
t: &mut Tissue,
r: &mut Stream,
g: &Genome,
cfg: &Params,
last_raster: &mut Option<crate::lif::SimResult>,
) {
match op {
"lineage_grn" => {
// Phase 1 (2026-12-21): bounded recursive Lineage-GRN with maternal pre-pattern, Notch-Delta E/I mosaic,
// Protocadherin self-avoidant 3D dendrites, and DDC module duplication.
let max_n = p_usize(pm, "max_neurons", 120).min(cfg.dev_max_cells.saturating_sub(t.n));
if max_n < 8 { return; }
let mods: Vec<crate::morpho::MorphoModule> = pm.get("modules")
    .and_then(|v| serde_json::from_value(v.clone()).ok())
    .unwrap_or_else(|| vec![crate::morpho::MorphoModule::default_root()]);
let mt = crate::morpho::develop_lineage_grn(&mods, r.next_u32(), max_n);
let base = t.n;
for c in &mt.cells {
    let mut ci = CellInit::default_cell();
    ci.x = c.pos[0] as f64;
    ci.y = c.pos[1] as f64;
    ci.z = c.pos[2] as f64;
    ci.region = 20 + (c.module_id as i32 % 10);
    ci.sign = if c.subtype == crate::morpho::CellSubtype::Pyr { 1 } else { -1 };
    ci.typ = match c.subtype {
        crate::morpho::CellSubtype::Pyr => 2,
        crate::morpho::CellSubtype::Pv => 4,
        crate::morpho::CellSubtype::Sst => 4,
        crate::morpho::CellSubtype::Vip => 4,
    };
    ci.cyc = 1;
    t.add_cell(ci);
}
for s in &mt.net.syns {
    let pre = base + s.meta_tag as usize;
    let post = base + s.post();
    if pre < t.n && post < t.n && t.syn.pre.len() < cfg.dev_max_syn {
        let sign = if s.is_inh() { -1.0 } else { 1.0 };
        let wv = clip_w(sign * (s.weight as f64) * 400.0);
        t.add_syn(pre, post, wv, s.delay(), 1, -1, -1);
    }
}
}
"taste_cells" => {
// sensory cells of the taste inputs (fruit of species k under the mouth); brains without this stage have none
add_sensor_cells(t, TASTE0..TASTE0 + 3);
}
"odour_band_cells" => {
// batch rq4: sensory cells of the 15 odour-band inputs (receptors tuned to intensity bands)
add_sensor_cells(t, BAND0..BAND0 + 15);
}
"social_cells" => {
// sensory cells of the social inputs (other foragers seen eating, left / right); brains without this stage have none
add_sensor_cells(t, SEE0..SEE0 + 2);
}
"seed_cells" => {
let n = p_usize(pm, "N", 0);
let center = p_vec3(pm, "center", [0.5, 0.5, 0.5]);
let radii = p_vec3(pm, "radii", [0.15, 0.15, 0.15]);
let cell_type = p_i32(pm, "cell_type", 0);
let region = p_i32(pm, "region", 0);
let sign: i8 = if p_i32(pm, "sign", 1) >= 0 { 1 } else { -1 };
let jitter = p_f64(pm, "jitter", 0.0);
// batch rq4 (2026-12-20): "row": cells evenly spaced along x across the seed's x radius (a regular row, as a
// topographic sheet), y and z at the centre; two rows seeded alike are aligned cell for cell (1:1 partners)
let row = pm.get("row").and_then(|v| v.as_bool()).unwrap_or(false);
for q in 0..n {
if t.n >= cfg.dev_max_cells { break; }
if row {
let f = if n > 1 { q as f64 / (n - 1) as f64 * 2.0 - 1.0 } else { 0.0 };
let mut c = CellInit::default_cell();
c.x = clip01(center[0] + f * radii[0]); c.y = clip01(center[1]); c.z = clip01(center[2]);
c.typ = cell_type; c.region = region; c.sign = sign; c.cyc = 1;
t.add_cell(c);
continue;
}
let (mut x, mut y, mut z);
loop {
x = r.uniform(-1.0, 1.0);
y = r.uniform(-1.0, 1.0);
z = r.uniform(-1.0, 1.0);
if x * x + y * y + z * z <= 1.0 { break; }
}
let mut c = CellInit::default_cell();
c.x = clip01(center[0] + x * radii[0] + r.normal() * jitter);
c.y = clip01(center[1] + y * radii[1] + r.normal() * jitter);
c.z = clip01(center[2] + z * radii[2] + r.normal() * jitter);
c.typ = cell_type; c.region = region; c.sign = sign; c.cyc = 1;
t.add_cell(c);
}
}
"place_by_hand" => {
let cell_type = p_i32(pm, "cell_type", 0);
let region = p_i32(pm, "region", 0);
let sign: i8 = if p_i32(pm, "sign", 1) >= 0 { 1 } else { -1 };
let thr = p_i32(pm, "threshold", 1024).clamp(1, 2047) as i16;
if let Some(pos_arr) = pm.get("positions").and_then(|v| v.as_array()) {
for q in pos_arr {
if t.n >= cfg.dev_max_cells { break; }
if let Some(qa) = q.as_array() {
let mut c = CellInit::default_cell();
c.x = clip01(qa.get(0).and_then(resolve_f64).unwrap_or(0.5));
c.y = clip01(qa.get(1).and_then(resolve_f64).unwrap_or(0.5));
c.z = clip01(qa.get(2).and_then(resolve_f64).unwrap_or(0.5));
c.typ = cell_type; c.region = region; c.sign = sign; c.thr = thr; c.cyc = 0;
t.add_cell(c);
}
}
}
if let Some(cells) = pm.get("cells").and_then(|v| v.as_array()) {
for cv in cells {
if t.n >= cfg.dev_max_cells { break; }
if let Some(co) = cv.as_object() {
let q = p_vec3(co, "pos", [0.5, 0.5, 0.5]);
let mut c = CellInit::default_cell();
c.x = clip01(q[0]); c.y = clip01(q[1]); c.z = clip01(q[2]);
c.typ = p_i32(co, "type", 0);
c.region = p_i32(co, "region", 0);
c.sign = if p_i32(co, "sign", 1) >= 0 { 1 } else { -1 };
c.thr = p_i32(co, "threshold", 1024).clamp(1, 2047) as i16;
c.sv = p_usize(co, "shift_v", 5).min(15) as u8;
c.ss = p_usize(co, "shift_s", 4).min(15) as u8;
c.refr = p_usize(co, "refractory", 2).min(255) as u8;
c.mode = p_usize(co, "mode", 0).min(2) as u8;
c.hz = p_f64(co, "poisson_hz", 0.0);
c.cyc = 0;
c.nm = p_str(co, "name", "").to_string();
t.add_cell(c);
}
}
}
}
"cell_cycle_clock" => {
let k = p_f64(pm, "k", 0.0);
let a = p_f64(pm, "a", 1.97);
if !(k > 0.0) { return; }
for i in 0..t.n {
if t.alive[i] == 0 || t.cyc[i] == 0 || t.role[i] != 0 { continue; }
t.gen[i] += 1;
t.btime[i] = t.stage;
if r.random() < (k * (t.gen[i] as f64).jpowf(a)).min(1.0) {
t.cyc[i] = 0;
}
}
}
"proliferate" => {
let prob = p_f64(pm, "prob", 0.0);
if !(prob > 0.0) { return; }
let jitter = p_f64(pm, "jitter", 0.04);
let max_cells = p_usize(pm, "max_cells", 120);
let new_type = p_i32(pm, "new_type", -1);
let asym_prob = p_f64(pm, "asymmetric_prob", 0.0);
let daughter_type = p_i32(pm, "daughter_type", 1);
let expr_noise = p_f64(pm, "expression_noise", 0.0);
let crowd_r = p_f64(pm, "crowding_radius", 0.0);
let crowd_k = p_f64(pm, "crowding_k", 6.0).max(1.0);
let crowd_min = p_f64(pm, "crowding_min", 0.0);
let budget = p_i32(pm, "budget", 0);
let cand: Vec<usize> = t.select(p_str(pm, "cells", "")).into_iter().filter(|&i| t.cyc[i] != 0).collect();
let nb = if crowd_r > 0.0 { Some(t.neighbour_lists(crowd_r, &t.select(""))) } else { None };
let cap = (max_cells + NIN_BASE + NOUT).min(cfg.dev_max_cells);
for i in cand {
if t.n >= cap { break; }
if budget > 0 && t.budget[i] >= budget {
t.cyc[i] = 0;
continue;
}
let mut pr = prob;
if let Some(ref map) = nb {
let cnt = map.get(&i).map(|v| v.len()).unwrap_or(0) as f64;
pr *= 1.0 - (1.0 - crowd_min) * (cnt / crowd_k).min(1.0);
}
if r.random() >= pr { continue; }
let asym = asym_prob > 0.0 && r.random() < asym_prob;
let e_child: Vec<f64> = t.expr[i].iter()
.map(|&v| if expr_noise != 0.0 { (v + r.normal() * expr_noise).max(0.0) } else { v })
.collect();
let mut c = CellInit::default_cell();
c.x = clip01(t.x[i] + r.normal() * jitter);
c.y = clip01(t.y[i] + r.normal() * jitter);
c.z = clip01(t.z[i] + r.normal() * jitter);
c.typ = if asym { daughter_type } else if new_type >= 0 { new_type } else { t.typ[i] };
c.region = t.region[i]; c.sign = t.sign[i]; c.thr = t.thr[i];
c.sv = t.sv[i]; c.ss = t.ss[i]; c.refr = t.refr[i];
c.gen = t.gen[i] + 1;
c.cyc = if asym { 0 } else { 1 };
c.parent = i as i32; c.clone = Some(t.clone[i]);
c.expr = Some(e_child); c.rec = Some(t.rec[i]);
c.tx = t.tx[i]; c.budget = if asym { 0 } else { t.budget[i] + 1 };
t.add_cell(c);
t.gen[i] += 1;
t.budget[i] += 1;
if !asym && new_type >= 0 { t.typ[i] = new_type; }
if expr_noise != 0.0 {
for v in &mut t.expr[i] {
*v = (*v + r.normal() * expr_noise).max(0.0);
}
}
}
}
"apoptosis" => {
let prob = p_f64(pm, "prob", 0.0);
let dens_r = p_f64(pm, "density_radius", 0.0);
let max_d = p_usize(pm, "max_density", 10);
let min_in = p_i32(pm, "min_inputs", 0);
let min_out = p_i32(pm, "min_outputs", 0);
let idx: Vec<usize> = t.select(p_str(pm, "cells", "")).into_iter().filter(|&i| t.role[i] == 0).collect();
let nb = if dens_r > 0.0 { Some(t.neighbour_lists(dens_r, &t.select(""))) } else { None };
let (inn, out) = if min_in > 0 || min_out > 0 {
let mut a = vec![0i32; t.n];
let mut b = vec![0i32; t.n];
for k in 0..t.syn.pre.len() { b[t.syn.pre[k]] += 1; a[t.syn.post[k]] += 1; }
(Some(a), Some(b))
} else { (None, None) };
for i in idx {
if prob > 0.0 && r.random() < prob { t.alive[i] = 0; }
if let Some(ref map) = nb {
if map.get(&i).map(|v| v.len()).unwrap_or(0) > max_d { t.alive[i] = 0; }
}
if let (Some(ref a), Some(ref b)) = (&inn, &out) {
if (min_in > 0 && a[i] < min_in) || (min_out > 0 && b[i] < min_out) {
t.alive[i] = 0;
}
}
}
t.compact();
}
"tissue_expand" => {
let kappa = p_f64(pm, "kappa", 0.0);
let idx = t.select("");
let prev = t.expand_n.unwrap_or(idx.len());
t.expand_n = Some(idx.len());
if !(kappa > 0.0) || idx.is_empty() { return; }
let f = 1.0 + kappa * ((idx.len().saturating_sub(prev)) as f64) / (idx.len() as f64);
let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
for &i in &idx { cx += t.x[i]; cy += t.y[i]; cz += t.z[i]; }
let inv = 1.0 / (idx.len() as f64);
cx *= inv; cy *= inv; cz *= inv;
for &i in &idx {
t.x[i] = clip01(cx + (t.x[i] - cx) * f);
t.y[i] = clip01(cy + (t.y[i] - cy) * f);
t.z[i] = clip01(cz + (t.z[i] - cz) * f);
}
}
"migrate" => {
let steps = p_usize(pm, "steps", 1);
let speed = p_f64(pm, "speed", 0.0);
let dir0 = norm3(p_vec3(pm, "direction", [0.0, 0.0, 1.0]));
let radial = p_bool(pm, "radial", false);
let tangential = p_bool(pm, "tangential", false);
let target = p_vec3(pm, "target", [0.5, 0.5, 0.5]);
let chemo = p_f64(pm, "chemotaxis", 0.0);
let min_d = p_f64(pm, "min_distance", 0.0);
let idx: Vec<usize> = t.select(p_str(pm, "cells", "")).into_iter().filter(|&i| t.role[i] == 0).collect();
if idx.is_empty() { return; }
let cf = if chemo != 0.0 { t.field_def(p_str(pm, "chemotaxis_field", "")) } else { None };
let sf = t.field_def(p_str(pm, "stop_field", ""));
for _ in 0..steps {
for &i in &idx {
let mut d = dir0;
let rv = norm3([t.x[i] - target[0], t.y[i] - target[1], t.z[i] - target[2]]);
if radial { d = rv; }
if tangential {
let dot = d[0] * rv[0] + d[1] * rv[1] + d[2] * rv[2];
d = norm3([d[0] - dot * rv[0], d[1] - dot * rv[1], d[2] - dot * rv[2]]);
}
let (mut dx, mut dy, mut dz) = (d[0] * speed, d[1] * speed, d[2] * speed);
if let Some(ref f) = cf {
let gr = norm3(f.gradient(t.x[i], t.y[i], t.z[i]));
dx += gr[0] * chemo; dy += gr[1] * chemo; dz += gr[2] * chemo;
}
let nx = clip01(t.x[i] + dx);
let ny = clip01(t.y[i] + dy);
let nz = clip01(t.z[i] + dz);
if let Some(ref s) = sf {
if s.eval(nx, ny, nz) > 0.0 { continue; }
}
t.x[i] = nx; t.y[i] = ny; t.z[i] = nz;
}
if min_d > 0.0 {
t.repel(&idx, min_d, 1.0);
}
}
}
"sort" => {
let key = p_str(pm, "key", "none");
let ax = norm3(p_vec3(pm, "axis", [0.0, 0.0, 1.0]));
let radius = p_f64(pm, "radius", 0.1);
let rate = p_f64(pm, "rate", 0.1);
let steps = p_usize(pm, "steps", 1);
let idx: Vec<usize> = t.select(p_str(pm, "cells", "")).into_iter().filter(|&i| t.role[i] == 0).collect();
if idx.is_empty() { return; }
if key != "none" {
let mut pos: Vec<f64> = idx.iter().map(|&i| t.x[i] * ax[0] + t.y[i] * ax[1] + t.z[i] * ax[2]).collect();
pos.sort_by(|a, b| a.total_cmp(b));
let mut ord = idx.clone();
ord.sort_by(|&a, &b| {
let ka = match key {
"birth" => t.birth[a],
"generation" => t.gen[a] as f64,
"type" => t.typ[a] as f64,
_ => t.expr[a].get(0).copied().unwrap_or(0.0),
};
let kb = match key {
"birth" => t.birth[b],
"generation" => t.gen[b] as f64,
"type" => t.typ[b] as f64,
_ => t.expr[b].get(0).copied().unwrap_or(0.0),
};
ka.total_cmp(&kb).then_with(|| a.cmp(&b))
});
for (k, &i) in ord.iter().enumerate() {
let dlt = pos[k] - (t.x[i] * ax[0] + t.y[i] * ax[1] + t.z[i] * ax[2]);
t.x[i] = clip01(t.x[i] + dlt * ax[0]);
t.y[i] = clip01(t.y[i] + dlt * ax[1]);
t.z[i] = clip01(t.z[i] + dlt * ax[2]);
}
}
if let Some(adh_v) = pm.get("adhesion").map(resolve_genes) {
if let Some(adh) = adh_v.as_array() {
if !adh.is_empty() {
for _ in 0..steps {
let nb = t.neighbour_lists(radius, &idx);
let mut mv: Vec<(usize, [f64; 3])> = Vec::with_capacity(idx.len());
for &i in &idx {
let (mut fx, mut fy, mut fz) = (0.0, 0.0, 0.0);
if let Some(list) = nb.get(&i) {
for &j in list {
let a = adh.get(t.typ[i] as usize)
.and_then(|r| r.as_array())
.and_then(|r| r.get(t.typ[j] as usize))
.and_then(|x| x.as_f64())
.unwrap_or(0.0);
let dd = t.dist3(i, j).max(1e-6);
let ux = (t.x[j] - t.x[i]) / dd;
let uy = (t.y[j] - t.y[i]) / dd;
let uz = (t.z[j] - t.z[i]) / dd;
let f = if dd < radius * 0.5 { -(radius * 0.5 - dd) } else { a * (dd - radius * 0.5) };
fx += f * ux; fy += f * uy; fz += f * uz;
}
}
mv.push((i, [fx * rate, fy * rate, fz * rate]));
}
for (i, m) in mv {
t.x[i] = clip01(t.x[i] + m[0]);
t.y[i] = clip01(t.y[i] + m[1]);
t.z[i] = clip01(t.z[i] + m[2]);
}
}
}
}
}
}
"mosaic" => {
let radius = p_f64(pm, "radius", 0.0);
if !(radius > 0.0) { return; }
let steps = p_usize(pm, "steps", 1);
let rate = p_f64(pm, "rate", 1.0);
let jitter = p_f64(pm, "jitter", 0.0);
let idx: Vec<usize> = t.select(p_str(pm, "cells", "")).into_iter().filter(|&i| t.role[i] == 0).collect();
for _ in 0..steps {
let nb = t.neighbour_lists(radius, &idx);
for &i in &idx {
if let Some(list) = nb.get(&i) {
for &j in list {
if j < i || t.typ[j] != t.typ[i] { continue; }
let dd = t.dist3(i, j).max(1e-6);
let o = (radius - dd) * 0.5 * rate;
let ux = (t.x[j] - t.x[i]) / dd;
let uy = (t.y[j] - t.y[i]) / dd;
let uz = (t.z[j] - t.z[i]) / dd;
t.x[i] = clip01(t.x[i] - ux * o);
t.y[i] = clip01(t.y[i] - uy * o);
t.z[i] = clip01(t.z[i] - uz * o);
t.x[j] = clip01(t.x[j] + ux * o);
t.y[j] = clip01(t.y[j] + uy * o);
t.z[j] = clip01(t.z[j] + uz * o);
}
}
}
if jitter != 0.0 {
for &i in &idx {
t.x[i] = clip01(t.x[i] + r.normal() * jitter);
t.y[i] = clip01(t.y[i] + r.normal() * jitter);
t.z[i] = clip01(t.z[i] + r.normal() * jitter);
}
}
}
}
"express" => {
let k_val = p_usize(pm, "K", 0);
if k_val == 0 { return; }
t.set_k(k_val);
let k = t.k_expr;
if let Some(names) = pm.get("names").and_then(|v| v.as_array()) {
if names.len() == k {
t.names = names.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
}
}
let extract_mat = |key: &str| -> Vec<Vec<f64>> {
pm.get(key).and_then(|v| v.as_array()).map(|rows| {
rows.iter().map(|row| {
row.as_array().map(|a| a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect()).unwrap_or_default()
}).collect()
}).unwrap_or_default()
};
let wm = extract_mat("weights");
let wn = extract_mat("neighbor_weights");
let mut morph: Vec<(FieldDef, Vec<f64>)> = Vec::new();
if let Some(ms) = pm.get("morphogens").and_then(|v| v.as_array()) {
for m in ms {
if let Some(mo) = m.as_object() {
if let Some(fd) = t.field_def(p_str(mo, "field", "")) {
let w: Vec<f64> = mo.get("weights").and_then(|v| v.as_array())
.map(|a| a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect())
.unwrap_or_default();
morph.push((fd, w));
}
}
}
}
let mut ko: Vec<usize> = Vec::new();
if let Some(arr) = pm.get("knockout").and_then(|v| v.as_array()) {
for v in arr {
if let Some(n) = v.as_u64() {
ko.push(n as usize);
} else if let Some(s) = v.as_str() {
if let Some(pos) = t.names.iter().position(|x| x == s) { ko.push(pos); }
}
}
}
let only: Option<HashSet<usize>> = pm.get("channels").and_then(|v| v.as_array()).and_then(|a| {
if a.is_empty() { None } else { Some(a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect()) }
});
let radius = p_f64(pm, "radius", 0.0);
let dt = p_f64(pm, "dt", 1.0);
let decay = p_f64(pm, "decay", 0.0);
let is_hill = p_str(pm, "activation", "sigmoid") == "hill";
let hill_n = p_f64(pm, "hill_n", 2.0);
let hill_k = p_f64(pm, "hill_k", 1.0);
let steps = p_usize(pm, "steps", 1).max(1);
let act = |x: f64| -> f64 {
if is_hill {
if x > 0.0 { x.jpowf(hill_n) / (hill_k.jpowf(hill_n) + x.jpowf(hill_n)) } else { 0.0 }
} else {
sigm(x)
}
};
for _ in 0..steps {
let idx: Vec<usize> = (0..t.n).filter(|&i| t.alive[i] != 0).collect();
let nb = if radius > 0.0 { Some(t.neighbour_lists(radius, &idx)) } else { None };
let mut next: Vec<(usize, Vec<f64>)> = Vec::with_capacity(idx.len());
for &i in &idx {
let e = &t.expr[i];
let mut ns = vec![0.0; k];
if let Some(ref map) = nb {
if let Some(list) = map.get(&i) {
for &j in list {
for c in 0..k { ns[c] += t.expr[j][c]; }
}
}
}
let mut out = vec![0.0; k];
for a in 0..k {
let mut u = 0.0;
let wma = wm.get(a);
let wna = wn.get(a);
for b in 0..k {
u += wma.and_then(|r| r.get(b)).copied().unwrap_or(0.0) * e[b]
+ wna.and_then(|r| r.get(b)).copied().unwrap_or(0.0) * ns[b];
}
for (fd, mw) in &morph {
let w = mw.get(a).copied().unwrap_or(0.0);
if w != 0.0 {
u += fd.eval(t.x[i], t.y[i], t.z[i]) * w;
}
}
out[a] = e[a] * (1.0 - decay * dt) + act(u) * dt;
}
for &c in &ko { if c < k { out[c] = 0.0; } }
next.push((i, out));
}
for (i, o) in next {
if t.role[i] == 0 {
if let Some(ref set) = only {
t.expr[i] = o.into_iter().enumerate().map(|(c, v)| if set.contains(&c) { v } else { 0.0 }).collect();
} else {
t.expr[i] = o;
}
}
}
}
}
"temporal_competence" => {
if let Some(ch) = pm.get("channels").and_then(|v| v.as_array()) {
if ch.is_empty() { return; }
let need = ch.iter().map(|c| c.get("channel").and_then(resolve_f64).unwrap_or(0.0) as usize + 1).max().unwrap_or(0);
if need > t.k_expr { t.set_k(need); }
let driver = p_str(pm, "driver", "generation");
for i in 0..t.n {
if t.alive[i] == 0 || t.role[i] != 0 || t.cyc[i] == 0 { continue; }
let dv = match driver {
"birth" => t.birth[i],
"btime" => t.btime[i],
_ => t.gen[i] as f64,
};
for c in ch {
let k = c.get("channel").and_then(resolve_f64).unwrap_or(0.0) as usize;
let until = c.get("until").and_then(resolve_f64).unwrap_or(1.0);
if t.expr[i][k] == 0.0 && t.comp_init { continue; }
t.expr[i][k] = if dv > until { 0.0 } else { 1.0 };
}
}
t.comp_init = true;
}
}
"differentiate" => {
if let Some(types) = pm.get("types").and_then(|v| v.as_array()) {
for rv in types {
if let Some(ro) = rv.as_object() {
let idx = t.select(p_str(ro, "condition", ""));
let type_id = ro.get("type_id").and_then(resolve_f64).map(|v| v.round() as i32);
let sign = ro.get("sign").and_then(resolve_f64).map(|v| if v >= 0.0 { 1i8 } else { -1i8 });
let thr = ro.get("threshold").and_then(resolve_f64).map(|v| v.round().clamp(1.0, 2047.0) as i16);
let sv = ro.get("shift_v").and_then(resolve_f64).map(|v| v.round().clamp(0.0, 15.0) as u8);
let ss = ro.get("shift_s").and_then(resolve_f64).map(|v| v.round().clamp(0.0, 15.0) as u8);
let refr = ro.get("refractory").and_then(resolve_f64).map(|v| v.round().clamp(0.0, 255.0) as u8);
let mode = ro.get("mode").and_then(resolve_f64).map(|v| v.round().clamp(0.0, 2.0) as u8);
let hz = ro.get("poisson_hz").and_then(resolve_f64);
let bp = ro.get("burst_period").and_then(resolve_f64).map(|v| v.round().max(1.0) as u16);
let bd = ro.get("burst_duty").and_then(resolve_f64).map(|v| v.round().max(0.0) as u16);
let reg = ro.get("region").and_then(resolve_f64).map(|v| v.round() as i32);
let bw = ro.get("base_weight").and_then(resolve_f64);
let cyc = ro.get("cycling").and_then(|v| v.as_bool()).map(|b| if b { 1u8 } else { 0u8 });
// batch rq4 (2026-12-19): threshold gradient over position, thr += gx x + gy y + gz z (one shared gene grades a row of cells)
// batch rq4 (2026-12-19): short-term depression at the input synapses (Tsodyks-Markram vesicle depletion), release
// probability U = std_u x exp(g . position): one gene grades U along a row of cells (target-cell-specific release)
let su: Option<f64> = ro.get("std_u").and_then(resolve_f64);
// batch rq4: learning compartment and D2 sign for plain-differentiated cells
let c_tau = ro.get("cmp_tau").and_then(resolve_f64); let c_eta = ro.get("cmp_eta").and_then(resolve_f64);
let c_gate = ro.get("cmp_gate").and_then(resolve_f64); let c_rel = ro.get("cmp_relax").and_then(resolve_f64);
let c_d2 = ro.get("d2").and_then(|v| v.as_bool());
let c_bidir = ro.get("cmp_bidir").and_then(resolve_f64);
let c_hab = ro.get("cmp_hab").and_then(resolve_f64); let c_nov = ro.get("cmp_nov").and_then(resolve_f64); let c_surp = ro.get("cmp_surp").and_then(resolve_f64);
let apf = |k: &str| ro.get(k).and_then(resolve_f64);
let (n_g, n_k, n_v) = (apf("nmda_g"), apf("nmda_k"), apf("nmda_vmg"));
let c_hebb = apf("cmp_hebb");
// batch rq5c (2026-12-20): target firing rate (Hz) for intrinsic threshold homeostasis (world homeoRate), so cells
// under feedback inhibition neither fall silent nor saturate (SORN-style intrinsic plasticity); absent = none
let c_tgt = apf("target_hz");
let (a_thr, a_leak, a_cpl, a_win, a_len, a_drv) = (apf("ap_thr"), apf("ap_leak"), apf("ap_cpl"), apf("ap_win"), apf("ap_len"), apf("ap_drive"));
let sg: [f64; 3] = ro.get("std_u_log_grad").and_then(|v| v.as_array()).map(|a| [0, 1, 2].map(|k| a.get(k).and_then(resolve_f64).unwrap_or(0.0))).unwrap_or([0.0; 3]);
let tg: Option<[f64; 3]> = ro.get("thr_grad").and_then(|v| v.as_array()).map(|a| [0, 1, 2].map(|k| a.get(k).and_then(resolve_f64).unwrap_or(0.0)));
// batch rq4 (2026-12-19): spike-frequency adaptation (increment per spike, and its decay shift: tau = 2^shift ticks)
let adi = ro.get("adapt").and_then(resolve_f64).map(|v| v.round().clamp(0.0, 500.0) as i16);
let ads = ro.get("adapt_shift").and_then(resolve_f64).map(|v| v.round().clamp(1.0, 12.0) as u8);
for i in idx {
if let Some(v) = adi { if t.ad_i.len() > i { t.ad_i[i] = v; } }
if let Some(v) = ads { if t.ad_s.len() > i { t.ad_s[i] = v; } }
let fixed = t.role[i] != 0;
if let Some(v) = type_id { if !fixed { t.typ[i] = v; } }
if let Some(v) = sign { t.sign[i] = v; }
if let Some(v) = thr { t.thr[i] = v; }
if let Some(v) = c_tgt { if t.thr_t.len() > i { t.thr_t[i] = v.clamp(0.0, 300.0); } }
if t.cmp_tau.len() > i {
if let Some(v) = c_tau { t.cmp_tau[i] = v.max(0.0) as f32; }
if let Some(v) = c_eta { t.cmp_eta[i] = v.max(0.0) as f32; }
if let Some(v) = c_gate { t.cmp_gate[i] = v.round().clamp(0.0, 2.0) as u8; }
if let Some(v) = c_rel { t.cmp_relax[i] = v.max(0.0) as f32; }
if let Some(v) = c_hab { if t.cmp_hab.len() > i { t.cmp_hab[i] = v.max(0.0) as f32; } }
if t.ap_thr.len() > i {
if let Some(v) = a_thr { t.ap_thr[i] = v.round().clamp(0.0, 30000.0) as i32; }
if let Some(v) = a_leak { t.ap_leak[i] = v.round().clamp(1.0, 12.0) as u8; }
if let Some(v) = a_cpl { t.ap_cpl[i] = v.round().clamp(0.0, 15.0) as u8; }
if let Some(v) = a_win { t.ap_win[i] = v.round().clamp(0.0, 60.0) as u8; }
if let Some(v) = a_len { t.ap_len[i] = v.round().clamp(0.0, 60.0) as u8; }
if let Some(v) = a_drv { t.ap_drive[i] = v.round().clamp(0.0, 4000.0) as i32; }
if let Some(v) = c_hebb { if t.cmp_hebb.len() > i { t.cmp_hebb[i] = if v > 0.5 { 1 } else { 0 }; } }
if let Some(v) = n_g { t.nmda_g[i] = v.round().clamp(0.0, 2000.0) as i32; }
if let Some(v) = n_k { t.nmda_k[i] = v.round().clamp(1.0, 12.0) as u8; }
if let Some(v) = n_v { t.nmda_vmg[i] = v.round().clamp(-2048.0, 2048.0) as i32; }
}
if let Some(v) = c_surp { if t.cmp_surp.len() > i { t.cmp_surp[i] = if v > 0.5 { 1 } else { 0 }; } }
if let Some(v) = c_nov { if t.cmp_nov.len() > i { t.cmp_nov[i] = if v > 0.5 { 1 } else { 0 }; } }
if let Some(v) = c_bidir { if t.cmp_bidir.len() > i { t.cmp_bidir[i] = if v > 0.5 { 1 } else { 0 }; } }
}
if let Some(b) = c_d2 { if t.dsg.len() > i { t.dsg[i] = if b { -1 } else { 1 }; } }
if let Some(u) = su { if t.stdu.len() > i { t.stdu[i] = (u * (sg[0] * t.x[i] + sg[1] * t.y[i] + sg[2] * t.z[i]).exp()).clamp(0.0, 1.0) as f32; } }
if let Some(g) = tg { t.thr[i] = (t.thr[i] as f64 + g[0] * t.x[i] + g[1] * t.y[i] + g[2] * t.z[i]).round().clamp(1.0, 2047.0) as i16; }
if let Some(v) = sv { t.sv[i] = v; }
if let Some(v) = ss { t.ss[i] = v; }
if let Some(v) = refr { t.refr[i] = v; }
if let Some(v) = mode { if !fixed { t.mode[i] = v; } }
if let Some(v) = hz { t.hz[i] = v; }
if let Some(v) = bp { t.bp[i] = v; }
if let Some(v) = bd { t.bd[i] = v; }
if let Some(v) = reg { t.region[i] = v; }
if let Some(v) = bw { t.bw[i] = v; }
if let Some(v) = cyc { t.cyc[i] = v; }
}
}
}
}
}
"label_cells" => {
// batch rq4 (2026-12-19): fixed label vectors (expression) for selected cells, e.g. the body's sensors and muscles and
// the reflex-core cells, so that label-affinity wiring (wire_by_affinity) can find them. {"rules": [{"cells": SEL,
// "expr": [K values]}]}; the label count is the tissue's (set by express) or the longest vector given
if let Some(rules) = pm.get("rules").and_then(|v| v.as_array()) {
for rv in rules {
let Some(ro) = rv.as_object() else { continue; };
let ev: Vec<f64> = ro.get("expr").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect()).unwrap_or_default();
if ev.len() > t.k_expr { t.set_k(ev.len()); }
let k = t.k_expr;
for i in t.select(p_str(ro, "cells", "")) {
let mut e = ev.clone(); e.resize(k, 0.0);
t.expr[i] = e;
}
}
}
}
"differentiate_by_expression" => {
let inh_ch = p_usize(pm, "inh_channel", 6);
let da_ch = p_usize(pm, "da_channel", 7);
let nm_ch = p_usize(pm, "nm_channel", 8);
// batch rq4: cells whose label d2_channel is above level learn with the reward signal's sign reversed (D2-like)
let d2_ch: Option<usize> = pm.get("d2_channel").and_then(|v| v.as_u64()).map(|x| x as usize);
let level = p_f64(pm, "level", 0.5);
let read_vec = |k: &str, def: f64| -> Vec<f64> {
match pm.get(k) {
Some(Value::Array(a)) => a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect(),
Some(v) => vec![resolve_f64(v).unwrap_or(def)],
None => vec![def],
}
};
let v_thr = read_vec("threshold", 1024.0);
let v_ib = read_vec("ibias", 0.0);
let v_tgt = read_vec("target_hz", 20.0);
let v_ad = read_vec("adapt", 0.0);
let v_sv = read_vec("shift_v", 4.0);
let lin = |v: &[f64], expr: &[f64]| -> f64 {
let mut s = v.get(0).copied().unwrap_or(0.0);
for (c, &ec) in expr.iter().enumerate() {
s += v.get(c + 1).copied().unwrap_or(0.0) * ec;
}
s
};
for i in 0..t.n {
if t.alive[i] == 0 || t.role[i] != 0 { continue; }
let e = &t.expr[i];
let inh = e.get(inh_ch).copied().unwrap_or(0.0) > level;
let da = !inh && e.get(da_ch).copied().unwrap_or(0.0) > level;
let nm = !inh && !da && e.get(nm_ch).copied().unwrap_or(0.0) > level;
t.sign[i] = if inh { -1 } else { 1 };
t.tx[i] = if inh { 2 } else if da { 4 } else if nm { if t.x[i] < 0.5 { 8 } else { 16 } } else { 1 };
t.typ[i] = if inh { 4 } else if da { 7 } else if nm { if t.x[i] < 0.5 { 1 } else { 6 } } else { 2 };
t.thr[i] = lin(&v_thr, e).round().clamp(50.0, 2047.0) as i16;
t.ib[i] = lin(&v_ib, e).round().clamp(-200.0, 400.0) as i16;
t.thr_t[i] = lin(&v_tgt, e).clamp(0.0, 300.0);
t.ad_i[i] = lin(&v_ad, e).round().clamp(0.0, 500.0) as i16;
t.sv[i] = lin(&v_sv, e).round().clamp(1.0, 10.0) as u8;
if let Some(dc) = d2_ch { if t.dsg.len() > i { t.dsg[i] = if e.get(dc).copied().unwrap_or(0.0) > level { -1 } else { 1 }; } }
}
}
"grow_axons" => {
let vel = p_f64(pm, "conduction_velocity", 0.1);
let max_d = p_usize(pm, "max_delay", 31).clamp(1, 31) as u8;
let no_autapse = p_bool(pm, "no_autapse", true);
if let Some(projs) = pm.get("projections").and_then(|v| v.as_array()) {
for prv in projs {
let Some(pr) = prv.as_object() else { continue; };
let p0 = p_f64(pr, "p0", 0.0);
if !(p0 > 0.0) { continue; }
let src = t.select(p_str(pr, "src", ""));
let dst = t.select(p_str(pr, "dst", ""));
if src.is_empty() || dst.is_empty() { continue; }
let w = p_f64(pr, "w", 100.0);
let plastic = if pr.get("plastic").and_then(|v| v.as_bool()) == Some(false) { 0u8 } else { 1u8 };
// batch rq4: the projection targets the apical (tuft) compartment (a gene: > 0.5)
let apical = pr.get("apical").and_then(resolve_f64).map(|v| v > 0.5).unwrap_or(false);
let lamina = pr.get("lamina").and_then(resolve_f64);
let (sig_a, sig_s) = match pr.get("sigma") {
Some(Value::Array(a)) if a.len() >= 3 => (
Some([
a[0].as_f64().or_else(|| resolve_f64(&a[0])).unwrap_or(0.1).max(1e-3),
a[1].as_f64().or_else(|| resolve_f64(&a[1])).unwrap_or(0.1).max(1e-3),
a[2].as_f64().or_else(|| resolve_f64(&a[2])).unwrap_or(0.1).max(1e-3),
]),
1.0,
),
Some(v) => (None, resolve_f64(v).unwrap_or(0.1).max(1e-3)),
None => (None, 0.1),
};
let b_mat: Option<[[f64; 3]; 3]> = pr.get("B").and_then(|v| v.as_array()).map(|rows| {
let mut m = [[0.0; 3]; 3];
for rr in 0..3 {
if let Some(row) = rows.get(rr).and_then(|v| v.as_array()) {
for cc in 0..3 {
m[rr][cc] = row.get(cc).and_then(resolve_f64).unwrap_or(0.0);
}
}
}
m
});
let c_vec = p_vec3(pr, "c", [0.0, 0.0, 0.0]);
let bbox = |a: &[usize]| -> ([f64; 3], [f64; 3]) {
let mut lo = [1.0, 1.0, 1.0];
let mut hi = [0.0, 0.0, 0.0];
for &i in a {
let q = [t.x[i], t.y[i], t.z[i]];
for k in 0..3 {
if q[k] < lo[k] { lo[k] = q[k]; }
if q[k] > hi[k] { hi[k] = q[k]; }
}
}
(lo, [(hi[0] - lo[0]).max(1e-3), (hi[1] - lo[1]).max(1e-3), (hi[2] - lo[2]).max(1e-3)])
};
// batch rq5c (2026-12-20): one-to-one ("detonator", like hippocampal mossy-fibre) projection: the k-th source cell
// drives only the k-th target cell (with probability p0), so the targets copy the sources' tuning; absent = as before
if pr.get("one_to_one").and_then(|v| v.as_bool()) == Some(true) {
for (&i, &j) in src.iter().zip(dst.iter()) {
if r.random() >= p0 { continue; }
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let wv = clip_w((t.sign[i] as f64) * t.bw[i] * w.abs());
let del = to_delay(t.dist3(i, j), vel, max_d);
t.add_syn(i, j, wv, del, plastic, -1, -1);
if apical { if let Some(x) = t.syn.ap.last_mut() { *x = 1; } }
}
continue;
}
let (sl, ss) = bbox(&src);
let (dl, ds) = bbox(&dst);
for &i in &src {
let aim = b_mat.map(|bm| {
let u = [(t.x[i] - sl[0]) / ss[0] - 0.5, (t.y[i] - sl[1]) / ss[1] - 0.5, (t.z[i] - sl[2]) / ss[2] - 0.5];
[
sigm(4.0 * (bm[0][0] * u[0] + bm[0][1] * u[1] + bm[0][2] * u[2]) + c_vec[0]),
sigm(4.0 * (bm[1][0] * u[0] + bm[1][1] * u[1] + bm[1][2] * u[2]) + c_vec[1]),
sigm(4.0 * (bm[2][0] * u[0] + bm[2][1] * u[1] + bm[2][2] * u[2]) + c_vec[2]),
]
});
for &j in &dst {
if no_autapse && i == j { continue; }
let mut d2 = if let Some(a) = aim {
let v = [(t.x[j] - dl[0]) / ds[0] - a[0], (t.y[j] - dl[1]) / ds[1] - a[1], (t.z[j] - dl[2]) / ds[2] - a[2]];
if let Some(sa) = sig_a {
(v[0] / sa[0]).powi(2) + (v[1] / sa[1]).powi(2) + (v[2] / sa[2]).powi(2)
} else {
v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}
} else {
let dv = [t.x[j] - t.x[i], t.y[j] - t.y[i], t.z[j] - t.z[i]];
if let Some(sa) = sig_a {
(dv[0] / sa[0]).powi(2) + (dv[1] / sa[1]).powi(2) + (dv[2] / sa[2]).powi(2)
} else {
dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]
}
};
if let Some(lam) = lamina {
d2 += ((t.z[j] - lam) / sig_s).powi(2) * sig_s * sig_s;
}
let exponent = if sig_a.is_some() { d2 } else { d2 / (sig_s * sig_s) };
if r.random() >= p0 * (-exponent * 0.5).jexp() { continue; }
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let wv = clip_w((t.sign[i] as f64) * t.bw[i] * w.abs() * r.uniform(0.9, 1.1));
let del = to_delay(t.dist3(i, j), vel, max_d);
t.add_syn(i, j, wv, del, plastic, -1, -1);
if apical { if let Some(x) = t.syn.ap.last_mut() { *x = 1; } }
}
}
}
}
}
"connect_by_hand" => {
let resolve_ref = |t: &Tissue, v: &Value| -> Option<usize> {
if let Some(u) = v.as_u64() {
let i = u as usize;
return if i < t.n { Some(i) } else { None };
}
let s = v.as_str()?;
if let Some(nm) = s.strip_prefix("h:") {
return t.nm.iter().position(|x| x == nm);
}
if let Some(lbl) = s.strip_prefix("in:") {
let io = IN_LABELS.iter().position(|&x| x == lbl)? as i32;
return (0..t.n).find(|&i| t.role[i] == 1 && t.io[i] == io);
}
if let Some(lbl) = s.strip_prefix("out:") {
let io = OUT_LABELS.iter().position(|&x| x == lbl)? as i32;
return (0..t.n).find(|&i| t.role[i] == 2 && t.io[i] == io);
}
None
};
if let Some(pairs) = pm.get("pairs").and_then(|v| v.as_array()) {
for qv in pairs {
let Some(q) = qv.as_array() else { continue; };
if q.len() < 3 { continue; }
let (Some(a), Some(b)) = (resolve_ref(t, &q[0]), resolve_ref(t, &q[1])) else { continue; };
let w = resolve_f64(&q[2]).unwrap_or(0.0);
if w == 0.0 { continue; }
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let d = q.get(3).and_then(resolve_f64).unwrap_or(1.0).round().clamp(1.0, 31.0) as u8;
let pl = if q.get(4).and_then(resolve_f64).unwrap_or(0.0) != 0.0 { 1u8 } else { 0u8 };
t.add_syn(a, b, clip_w(w), d, pl, -1, -1);
}
}
if let Some(rules) = pm.get("rules").and_then(|v| v.as_array()) {
for rv in rules {
let Some(ro) = rv.as_object() else { continue; };
let pr = p_f64(ro, "prob", 0.0);
if !(pr > 0.0) { continue; }
let a_list = t.select(p_str(ro, "pre", ""));
let b_list = t.select(p_str(ro, "post", ""));
let allow_aut = p_bool(ro, "allow_autapse", false);
let max_d = ro.get("max_distance").and_then(resolve_f64).unwrap_or(0.0);
let sigma = ro.get("sigma").and_then(resolve_f64).unwrap_or(0.0);
let dale = ro.get("dale").and_then(|v| v.as_bool()).unwrap_or(true);
let weight = p_f64(ro, "weight", 100.0);
let vel = ro.get("velocity").and_then(resolve_f64).unwrap_or(0.0);
let delay = p_usize(ro, "delay", 1).clamp(1, 31) as u8;
for &i in &a_list {
for &j in &b_list {
if i == j && !allow_aut { continue; }
let dd = t.dist3(i, j);
if max_d > 0.0 && dd > max_d { continue; }
let pp = pr * if sigma > 0.0 { (-dd * dd / (2.0 * sigma * sigma)).jexp() } else { 1.0 };
if r.random() >= pp { continue; }
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let w = if dale { (t.sign[i] as f64) * weight.abs() } else { weight } * t.bw[i];
let dl = if vel > 0.0 { to_delay(dd, vel, 31) } else { delay };
t.add_syn(i, j, clip_w(w), dl, 1, -1, -1);
}
}
}
}
}
"random_projection" => {
let fan_in = p_usize(pm, "fan_in", 0);
if fan_in == 0 { return; }
let s_list = t.select(p_str(pm, "sources", ""));
let t_list = t.select(p_str(pm, "targets", ""));
let weight = p_f64(pm, "weight", 100.0);
// weights_by_io: {"33": w, ...}: a weight of its own for the sources of that io (sensory cells), e.g. one per taste input
let wio = pm.get("weights_by_io").and_then(|v| v.as_object());
let delay = p_usize(pm, "delay", 1).clamp(1, 31) as u8;
let allow_self = p_bool(pm, "allow_self", false);
let plastic = if p_bool(pm, "plastic", false) { 1u8 } else { 0u8 };
for &j in &t_list {
let mut pool: Vec<usize> = s_list.iter().copied().filter(|&i| allow_self || i != j).collect();
for _ in 0..fan_in {
if pool.is_empty() { break; }
let idx = r.int(pool.len());
let i = pool.remove(idx);
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let wi = wio.and_then(|m| m.get(&format!("{}", t.io[i]))).and_then(resolve_f64).unwrap_or(weight);
let w = clip_w((t.sign[i] as f64) * t.bw[i] * wi.abs());
t.add_syn(i, j, w, delay, plastic, -1, -1);
}
}
}
"cluster_boutons" => {
if let Some(c) = pm.get("contacts").and_then(|v| v.as_object()) {
if c.is_empty() { return; }
for k in 0..t.syn.pre.len() {
let key = format!("{}>{}", t.typ[t.syn.pre[k]], t.typ[t.syn.post[k]]);
if let Some(m) = c.get(&key).and_then(resolve_f64) {
if m != 0.0 {
t.syn.w[k] = clip_w((t.syn.w[k] as f64) * m);
}
}
}
}
}
"partner_select" => {
if let Some(c) = pm.get("compat").and_then(|v| v.as_array()) {
if c.is_empty() { return; }
let by_expr = p_str(pm, "channels", "type") == "expression";
let ch = |t: &Tissue, i: usize| -> usize {
if by_expr && t.k_expr > 0 {
t.expr[i].iter().enumerate()
.max_by(|a, b| a.1.total_cmp(b.1))
.map(|(k, _)| k).unwrap_or(0)
} else {
t.typ[i].max(0) as usize
}
};
let pre = t.syn.pre.clone();
let post = t.syn.post.clone();
let mut keep_flags = vec![true; pre.len()];
for k in 0..pre.len() {
let a = ch(t, pre[k]);
let b = ch(t, post[k]);
if let Some(v) = c.get(a).and_then(|row| row.as_array()).and_then(|row| row.get(b)).and_then(resolve_f64) {
keep_flags[k] = r.random() < clip01(v);
}
}
t.keep_syn(|k| keep_flags[k]);
}
}
"bilinear_select" => {
let mat = |k: &str| -> Vec<Vec<f64>> {
pm.get(k).and_then(|v| v.as_array()).map(|rows| {
rows.iter().map(|row| row.as_array().map(|a| a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect()).unwrap_or_default()).collect()
}).unwrap_or_default()
};
let a_m = mat("A");
let b_m = mat("B");
if a_m.is_empty() || b_m.is_empty() || t.k_expr == 0 { return; }
let gain = p_f64(pm, "gain", 1.0);
let bias = p_f64(pm, "bias", 0.0);
let proj = |m: &[Vec<f64>], x: &[f64]| -> Vec<f64> {
let kk = m[0].len();
let mut o = vec![0.0; kk];
for a in 0..m.len().min(x.len()) {
for b in 0..kk { o[b] += x[a] * m[a].get(b).copied().unwrap_or(0.0); }
}
o
};
let mut keep_flags = vec![true; t.syn.pre.len()];
for k in 0..t.syn.pre.len() {
let u = proj(&a_m, &t.expr[t.syn.pre[k]]);
let v = proj(&b_m, &t.expr[t.syn.post[k]]);
let s: f64 = u.iter().zip(v.iter()).map(|(x, y)| x * y).sum();
keep_flags[k] = r.random() < sigm(gain * s + bias);
}
t.keep_syn(|k| keep_flags[k]);
}
"fasciculate" => {
let radius = p_f64(pm, "radius", 0.0);
let prob = p_f64(pm, "prob", 0.0);
if !(radius > 0.0 && prob > 0.0) { return; }
let idx = t.select(p_str(pm, "cells", ""));
let nb = t.neighbour_lists(radius, &idx);
let mut outs: HashMap<usize, Vec<usize>> = HashMap::new();
for k in 0..t.syn.pre.len() {
outs.entry(t.syn.pre[k]).or_default().push(t.syn.post[k]);
}
for k in 0..t.syn.pre.len() {
let a = t.syn.pre[k];
let Some(nlist) = nb.get(&a) else { continue; };
if r.random() >= prob { continue; }
let pion = nlist.iter().copied()
.filter(|&j| j < a && t.typ[j] == t.typ[a] && outs.contains_key(&j))
.min_by(|&x, &y| t.dist3(a, x).total_cmp(&t.dist3(a, y)));
if let Some(p_idx) = pion {
let tg = &outs[&p_idx];
t.syn.post[k] = tg[r.int(tg.len())];
}
}
}
"choice_point" => {
let prob = p_f64(pm, "prob", 0.0);
if !(prob > 0.0) { return; }
let axis = p_str(pm, "axis", "x");
let pos = p_f64(pm, "position", 0.5);
let block = p_str(pm, "mode", "block") == "block";
let sel: HashSet<usize> = t.select(p_str(pm, "cells", "")).into_iter().collect();
let mut keep_flags = vec![true; t.syn.pre.len()];
for k in 0..t.syn.pre.len() {
let a = t.syn.pre[k];
let b = t.syn.post[k];
if !sel.contains(&a) { continue; }
let (va, vb) = match axis {
"y" => (t.y[a], t.y[b]),
"z" => (t.z[a], t.z[b]),
_ => (t.x[a], t.x[b]),
};
let cross = (va - pos) * (vb - pos) < 0.0;
let bad = if block { cross } else { !cross };
if bad && r.random() < prob { keep_flags[k] = false; }
}
t.keep_syn(|k| keep_flags[k]);
}
"wire_by_affinity" => {
let p0 = p_f64(pm, "p0", 0.0);
if !(p0 > 0.0) { return; }
let l_len = p_f64(pm, "L", 0.45);
let sg = match pm.get("sigma") {
Some(Value::Array(a)) if a.len() >= 3 => [
resolve_f64(&a[0]).unwrap_or(0.2).max(0.01),
resolve_f64(&a[1]).unwrap_or(0.2).max(0.01),
resolve_f64(&a[2]).unwrap_or(0.15).max(0.01),
],
Some(v) => { let s = resolve_f64(v).unwrap_or(0.2).max(0.01); [s, s, s] }
None => [0.2, 0.2, 0.15],
};
let gain = p_f64(pm, "gain", 6.0);
let bias = p_f64(pm, "bias", -3.0);
let w = p_f64(pm, "w", 300.0);
let plastic = if p_bool(pm, "plastic", true) { 1u8 } else { 0u8 };
let vel = p_f64(pm, "velocity", 0.2);
let parse_mat = |v: Option<&Value>| -> Option<Vec<Vec<f64>>> {
let arr = v?.as_array()?;
if arr.is_empty() { return None; }
Some(arr.iter().map(|row| {
row.as_array().map(|a| a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect()).unwrap_or_default()
}).collect())
};
let (a_mat, b_mat) = if pm.get("A").and_then(|v| v.as_str()) == Some("same") || parse_mat(pm.get("A")).is_none() {
match (&t.last_a, &t.last_b) {
(Some(a), Some(b)) => (a.clone(), b.clone()),
_ => return,
}
} else {
let a = parse_mat(pm.get("A")).unwrap();
let Some(b) = parse_mat(pm.get("B")) else { return; };
t.last_a = Some(a.clone());
t.last_b = Some(b.clone());
(a, b)
};
let r_dim = a_mat.first().map(|x| x.len()).unwrap_or(0).min(b_mat.first().map(|x| x.len()).unwrap_or(0));
if r_dim == 0 { return; }
let k = t.k_expr;
let proj = |m: &[Vec<f64>], e: &[f64]| -> Vec<f64> {
let mut o = vec![0.0; r_dim];
for c in 0..k.min(m.len()) {
let ec = e[c];
if ec == 0.0 { continue; }
for q in 0..r_dim { o[q] += ec * m[c].get(q).copied().unwrap_or(0.0); }
}
o
};
let pa: Vec<Vec<f64>> = (0..t.n).map(|i| proj(&a_mat, &t.expr[i])).collect();
let pb: Vec<Vec<f64>> = (0..t.n).map(|i| proj(&b_mat, &t.expr[i])).collect();
let ap_rule = pm.get("apical").and_then(resolve_f64).map(|v| v > 0.5).unwrap_or(false);
let cr: Vec<f64> = pm.get("cross").and_then(|v| v.as_array())
.map(|a| a.iter().map(|x| resolve_f64(x).unwrap_or(0.0)).collect())
.unwrap_or_default();
for i in 0..t.n {
if t.alive[i] == 0 || t.role[i] == 2 { continue; }
let mut cs = cr.get(k).copied().unwrap_or(0.0);
for c in 0..k { cs += cr.get(c).copied().unwrap_or(0.0) * t.expr[i][c]; }
let tx = t.x[i] + l_len;
let ty = if !cr.is_empty() && r.random() < sigm(cs) { 1.0 - t.y[i] } else { t.y[i] };
let tz = t.z[i];
for j in 0..t.n {
if j == i || t.alive[j] == 0 || t.role[j] == 1 { continue; }
let dx = (t.x[j] - tx) / sg[0];
let dy = (t.y[j] - ty) / sg[1];
let dz = (t.z[j] - tz) / sg[2];
let d2 = dx * dx + dy * dy + dz * dz;
if d2 > 30.0 { continue; }
let mut s = 0.0;
for q in 0..r_dim { s += pa[i][q] * pb[j][q]; }
if r.random() >= p0 * (-d2 * 0.5).jexp() * sigm(gain * s + bias) { continue; }
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let wv = clip_w((t.sign[i] as f64) * t.bw[i] * w);
let dl = to_delay(t.dist3(i, j), vel, 31);
t.add_syn(i, j, wv, dl, plastic, -1, -1);
if ap_rule { if let Some(x) = t.syn.ap.last_mut() { *x = 1; } }
}
}
}
"secrete_cue" => {
let name = p_str(pm, "name", "");
if name.is_empty() { return; }
let idx_v = t.select(p_str(pm, "cells", ""));
let idx: HashSet<usize> = idx_v.iter().copied().collect();
let amount = p_f64(pm, "amount", 1.0);
let length = p_f64(pm, "length", 0.1).max(1e-4);
let mut pts = Vec::new();
if p_str(pm, "source", "soma") == "terminals" {
let has_child: HashSet<i32> = t.nodes.parent.iter().copied().collect();
for n in 0..t.nodes.x.len() {
if idx.contains(&t.nodes.cell[n]) && !has_child.contains(&(n as i32)) && t.nodes.parent[n] >= 0 {
pts.push([t.nodes.x[n], t.nodes.y[n], t.nodes.z[n]]);
}
}
} else {
for &i in &idx_v { pts.push([t.x[i], t.y[i], t.z[i]]); }
}
t.fields.insert(name.to_string(), FieldDef::Cue(SecretedCue { pts, amount, length, cut: 5.0 * length }));
}
"grow_arbors" => {
let steps = p_usize(pm, "steps", 0);
if steps == 0 { return; }
let idx = t.select(p_str(pm, "cells", ""));
let comp: u8 = if p_str(pm, "compartment", "axon") == "axon" { 2 } else { 3 };
let n_neur = p_usize(pm, "n_neurites", 1);
let step_len = p_f64(pm, "step_length", 0.03);
let angle_noise = p_f64(pm, "angle_noise", 0.3);
let branch_prob = p_f64(pm, "branch_prob", 0.0);
let branch_angle = p_f64(pm, "branch_angle", 0.6);
let stop_prob = p_f64(pm, "stop_prob", 0.0);
let dir0 = norm3(p_vec3(pm, "direction", [0.0, 0.0, 0.0]));
let tgt_thr = p_f64(pm, "target_threshold", 0.5);
let arbor_bp = p_f64(pm, "arbor_branch_prob", 0.3);
let arbor_sl = p_f64(pm, "arbor_step_length", 0.015);
let cap = p_usize(pm, "max_nodes", 2000).min(cfg.dev_max_nodes);
let tgt = t.field_def(p_str(pm, "target_field", ""));
let mut guides = Vec::new();
if let Some(gs) = pm.get("guidance").and_then(|v| v.as_array()) {
for gv in gs {
if let Some(go) = gv.as_object() {
if let Some(f) = t.field_def(p_str(go, "field", "")) {
let gain = p_f64(go, "gain", 0.0);
if gain != 0.0 { guides.push((f, gain)); }
}
}
}
}
let start = t.nodes.x.len();
struct Tip { n: i32, x: f64, y: f64, z: f64, d: [f64; 3], c: usize, arbor: bool, path: f64 }
let mut tips = Vec::new();
for &i in &idx {
for _ in 0..n_neur {
let d = if dir0 == [0.0, 0.0, 0.0] { norm3([r.normal(), r.normal(), r.normal()]) } else { dir0 };
let nid = t.nodes.x.len() as i32;
t.nodes.x.push(t.x[i]); t.nodes.y.push(t.y[i]); t.nodes.z.push(t.z[i]);
t.nodes.parent.push(-1); t.nodes.cell.push(i); t.nodes.comp.push(comp); t.nodes.path.push(0.0);
let arbor = tgt.as_ref().map(|f| f.eval(t.x[i], t.y[i], t.z[i]) >= tgt_thr).unwrap_or(false);
tips.push(Tip { n: nid, x: t.x[i], y: t.y[i], z: t.z[i], d, c: i, arbor, path: 0.0 });
}
}
for _ in 0..steps {
if tips.is_empty() { break; }
tips.retain(|_| r.random() >= stop_prob);
let mut next = Vec::new();
for tp in tips {
if t.nodes.x.len() - start >= cap { break; }
let mut d = norm3([tp.d[0] + r.normal() * angle_noise, tp.d[1] + r.normal() * angle_noise, tp.d[2] + r.normal() * angle_noise]);
if !tp.arbor {
for (gf, gain) in &guides {
let u = norm3(gf.gradient(tp.x, tp.y, tp.z));
d = norm3([d[0] + gain * u[0], d[1] + gain * u[1], d[2] + gain * u[2]]);
}
}
let sl = if tp.arbor { arbor_sl } else { step_len };
let (x, y, z) = (tp.x + d[0] * sl, tp.y + d[1] * sl, tp.z + d[2] * sl);
if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) || !(0.0..=1.0).contains(&z) { continue; }
let mut arbor = tp.arbor;
if let Some(ref f) = tgt {
let inside = f.eval(x, y, z) >= tgt_thr;
if tp.arbor && !inside { continue; }
arbor = arbor || inside;
}
let nid = t.nodes.x.len() as i32;
let path = tp.path + sl;
t.nodes.x.push(x); t.nodes.y.push(y); t.nodes.z.push(z);
t.nodes.parent.push(tp.n); t.nodes.cell.push(tp.c); t.nodes.comp.push(comp); t.nodes.path.push(path);
let bp_cur = if arbor { arbor_bp } else { branch_prob };
next.push(Tip { n: nid, x, y, z, d, c: tp.c, arbor, path }); // the tip first, then its branch (order of the HTML version)
if r.random() < bp_cur {
let rv = norm3([r.normal(), r.normal(), r.normal()]);
let dot = rv[0] * d[0] + rv[1] * d[1] + rv[2] * d[2];
let perp = norm3([rv[0] - dot * d[0], rv[1] - dot * d[1], rv[2] - dot * d[2]]);
let a = branch_angle;
let bd = norm3([a.jcos() * d[0] + a.jsin() * perp[0], a.jcos() * d[1] + a.jsin() * perp[1], a.jcos() * d[2] + a.jsin() * perp[2]]);
next.push(Tip { n: nid, x, y, z, d: bd, c: tp.c, arbor, path });
}
}
tips = next;
}
}
"arbor_synapses" => {
let rad = p_f64(pm, "contact_distance", 0.0);
if !(rad > 0.0) { return; }
let p_c = p_f64(pm, "p_contact", 1.0);
let max_pair = p_usize(pm, "max_per_pair", 1);
let weight = p_f64(pm, "weight", 100.0);
let vel = p_f64(pm, "axon_velocity", 0.05);
let max_d = p_usize(pm, "max_delay", 31).clamp(1, 31) as u8;
let post_cond = p_str(pm, "post", "");
let posts_v = t.select(if post_cond.is_empty() { "role!=1" } else { post_cond });
let posts: HashSet<usize> = posts_v.iter().copied().collect();
let mut targets: Vec<(f64, f64, f64, usize, f64)> = Vec::new();
for &i in &posts_v { targets.push((t.x[i], t.y[i], t.z[i], i, 0.0)); }
for n in 0..t.nodes.x.len() {
if t.nodes.comp[n] == 3 && posts.contains(&t.nodes.cell[n]) {
targets.push((t.nodes.x[n], t.nodes.y[n], t.nodes.z[n], t.nodes.cell[n], t.nodes.path[n]));
}
}
let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
for (k, q) in targets.iter().enumerate() {
grid.entry(((q.0 / rad).floor() as i32, (q.1 / rad).floor() as i32, (q.2 / rad).floor() as i32)).or_default().push(k);
}
// pairs in order of first contact, as a JavaScript Map iterates
let mut best_idx: HashMap<(usize, usize), usize> = HashMap::new();
let mut best: Vec<((usize, usize), Vec<(f64, usize, f64)>)> = Vec::new();
let r2 = rad * rad;
for n in 0..t.nodes.x.len() {
if t.nodes.comp[n] != 2 || t.nodes.parent[n] < 0 { continue; }
let a = t.nodes.cell[n];
let gx = (t.nodes.x[n] / rad).floor() as i32;
let gy = (t.nodes.y[n] / rad).floor() as i32;
let gz = (t.nodes.z[n] / rad).floor() as i32;
for dx in -1..=1 {
for dy in -1..=1 {
for dz in -1..=1 {
if let Some(cell) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
for &k in cell {
let q = targets[k];
if q.3 == a { continue; }
let d2 = (q.0 - t.nodes.x[n]).powi(2) + (q.1 - t.nodes.y[n]).powi(2) + (q.2 - t.nodes.z[n]).powi(2);
if d2 > r2 || r.random() >= p_c { continue; }
let bi = *best_idx.entry((a, q.3)).or_insert_with(|| { best.push(((a, q.3), Vec::new())); best.len() - 1 });
best[bi].1.push((d2, n, q.4));
}
}
}
}
}
}
for ((a, b), mut list) in best {
list.sort_by(|u, v| u.0.total_cmp(&v.0));
for &(_, n, dpath) in list.iter().take(max_pair) {
if t.syn.pre.len() >= cfg.dev_max_syn { return; }
let wv = clip_w((t.sign[a] as f64) * t.bw[a] * weight);
let dl = to_delay(t.nodes.path[n] + dpath, vel, max_d);
t.add_syn(a, b, wv, dl, 1, -1, n as i32);
}
}
}
"prune" => {
let thr = p_f64(pm, "threshold", 0.0);
let min_co = p_i32(pm, "min_coactivity", 0);
if thr > 0.0 {
let w = t.syn.w.clone();
let pl = t.syn.plastic.clone();
t.keep_syn(|k| (w[k] as f64).abs() >= thr || pl[k] == 0);
}
if min_co > 0 {
let ticks = p_usize(pm, "ticks", 200);
let win = p_usize(pm, "window", 5);
let drive = p_f64(pm, "drive_hz", 100.0);
let sim = sim_tissue(t, ticks, r, drive, false, 0.01, cfg);
let co = coactivity(t, &sim, win);
let pl = t.syn.plastic.clone();
t.keep_syn(|k| co[k] >= min_co || pl[k] == 0);
}
}
"scale" => {
let target = p_f64(pm, "target", 0.0);
if !(target > 0.0) { return; }
let rate = p_f64(pm, "rate", 1.0);
let cond = p_str(pm, "cells", "");
let sel: HashSet<usize> = t.select(if cond.is_empty() { "role!=1" } else { cond }).into_iter().collect();
let mut sum = vec![0.0f64; t.n];
for k in 0..t.syn.pre.len() { sum[t.syn.post[k]] += (t.syn.w[k] as f64).abs(); }
for k in 0..t.syn.pre.len() {
let j = t.syn.post[k];
if !sel.contains(&j) || sum[j] == 0.0 || t.syn.plastic[k] == 0 { continue; }
let f = 1.0 + rate * (target / sum[j] - 1.0);
t.syn.w[k] = clip_w((t.syn.w[k] as f64) * f);
}
}
"refine_by_activity" => {
let ticks = p_usize(pm, "ticks", 0);
if ticks == 0 { return; }
let rule = p_str(pm, "rule", "stdp");
let eta = p_f64(pm, "eta", 0.01);
let a_plus = p_f64(pm, "A_plus", 4.0);
let a_minus = p_f64(pm, "A_minus", 4.0);
let tau = p_f64(pm, "tau", 20.0).max(1.0);
let w_max = p_f64(pm, "w_max", 1000.0);
let norm_target = p_f64(pm, "norm_target", 1000.0);
let mut mod_v = p_f64(pm, "modulator", 1.0);
let mod_cells = p_str(pm, "modulator_cells", "");
let drive = p_f64(pm, "drive_hz", 100.0);
let waves = p_bool(pm, "waves", false);
let wave_speed = p_f64(pm, "wave_speed", 0.01);
let record = p_bool(pm, "record", false);
let sim = sim_tissue(t, ticks, r, drive, waves, wave_speed, cfg);
let e = t.syn.pre.len();
let mut dw = vec![0.0f64; e];
if rule == "stdp" {
let dec = (-1.0 / tau).jexp();
let mut xp = vec![0.0f64; e];
let mut yp = vec![0.0f64; sim.n];
for k in 0..sim.t_ticks {
for y in &mut yp { *y *= dec; }
for ei in 0..e {
xp[ei] *= dec;
let dd = (t.syn.d[ei] as usize).clamp(1, 31);
if k >= dd && sim.raster[(k - dd) * sim.n + t.syn.pre[ei]] != 0 {
xp[ei] += 1.0;
dw[ei] -= a_minus * yp[t.syn.post[ei]];
}
}
for ei in 0..e {
if sim.raster[k * sim.n + t.syn.post[ei]] != 0 {
dw[ei] += a_plus * xp[ei];
}
}
for i in 0..sim.n {
if sim.raster[k * sim.n + i] != 0 { yp[i] += 1.0; }
}
}
} else {
let c = spike_counts(&sim);
if rule == "three_factor" && !mod_cells.is_empty() {
let m = t.select(mod_cells);
let sum: f64 = m.iter().map(|&i| c[i]).sum();
mod_v = sum / (m.len().max(1) as f64) / (sim.t_ticks.max(1) as f64) * 10.0;
}
let mult = if rule == "three_factor" { mod_v } else { 1.0 };
for ei in 0..e {
dw[ei] = eta * (c[t.syn.pre[ei]] * c[t.syn.post[ei]]) / (sim.t_ticks.max(1) as f64) * mult * 10.0;
}
}
for ei in 0..e {
if t.syn.plastic[ei] != 0 {
let m = ((t.syn.w[ei] as f64).abs() + dw[ei]).clamp(0.0, w_max);
let sg = if t.syn.w[ei] < 0 { -1 } else { 1 };
t.syn.w[ei] = sg * (m.round() as i16);
}
}
if rule == "hebbian" && norm_target > 0.0 {
let mut sum = vec![0.0f64; t.n];
for ei in 0..e { sum[t.syn.post[ei]] += (t.syn.w[ei] as f64).abs(); }
for ei in 0..e {
if t.syn.plastic[ei] != 0 && sum[t.syn.post[ei]] > 0.0 {
t.syn.w[ei] = clip_w((t.syn.w[ei] as f64) * norm_target / sum[t.syn.post[ei]]);
}
}
}
if record { *last_raster = Some(sim); }
}
"competitive_elimination" => {
let frac = p_f64(pm, "fraction", 0.0);
if !(frac > 0.0) { return; }
let delta = p_f64(pm, "delta", 0.0);
let remove = p_bool(pm, "remove", false);
let win = p_usize(pm, "window", 5);
let min_sp = p_f64(pm, "min_target_spikes", 1.0);
let ticks = p_usize(pm, "ticks", 200);
let drive = p_f64(pm, "drive_hz", 100.0);
let sim_owned;
let sim = match last_raster.as_ref() {
Some(s) if s.n == t.n => s,
_ => { sim_owned = sim_tissue(t, ticks, r, drive, false, 0.01, cfg); &sim_owned }
};
let co = coactivity(t, sim, win);
let c = spike_counts(sim);
let mut best = vec![0i32; t.n];
for k in 0..t.syn.pre.len() { best[t.syn.post[k]] = best[t.syn.post[k]].max(co[k]); }
let lose: Vec<bool> = (0..t.syn.pre.len()).map(|k| {
let po = t.syn.post[k];
t.syn.plastic[k] != 0 && c[po] >= min_sp && best[po] > 0 && (co[k] as f64) < frac * (best[po] as f64)
}).collect();
if remove {
t.keep_syn(|k| !lose[k]);
} else {
for k in 0..t.syn.pre.len() {
if lose[k] { t.syn.w[k] = ((t.syn.w[k] as f64) * (1.0 - delta)).round() as i16; }
}
}
}
"critical_period_gate" => {
let act = p_str(pm, "action", "none");
if act == "none" { return; }
let cond = p_str(pm, "targets", "");
let sel: HashSet<usize> = t.select(if cond.is_empty() { "role!=1" } else { cond }).into_iter().collect();
let v = if act == "open" { 1u8 } else { 0u8 };
for k in 0..t.syn.pre.len() {
if sel.contains(&t.syn.post[k]) { t.syn.plastic[k] = v; }
}
}
"myelinate" => {
let factor = p_f64(pm, "factor", 1.0);
if factor == 1.0 { return; }
let min_d = p_usize(pm, "min_delay", 0) as u8;
let sel: HashSet<usize> = t.select(p_str(pm, "pre", "role>=0")).into_iter().collect();
for k in 0..t.syn.pre.len() {
if sel.contains(&t.syn.pre[k]) && t.syn.d[k] >= min_d {
t.syn.d[k] = ((t.syn.d[k] as f64) * factor).round().clamp(1.0, 31.0) as u8;
}
}
}
"set_transmitters" => {
if let Some(rules) = pm.get("rules").and_then(|v| v.as_array()) {
for rv in rules {
if let Some(ro) = rv.as_object() {
let mut bits = 0u8;
if let Some(txs) = ro.get("transmitters").and_then(|v| v.as_array()) {
for tv in txs {
if let Some(name) = tv.as_str() {
if let Some(idx) = transmitter_index(name) { bits |= 1u8 << idx; }
}
}
}
let add = p_bool(ro, "add", false);
for i in t.select(p_str(ro, "condition", "role>=0")) {
t.tx[i] = if add { t.tx[i] | bits } else { bits };
}
}
}
}
}
"express_receptors" => {
if let Some(rules) = pm.get("rules").and_then(|v| v.as_array()) {
for rv in rules {
if let Some(ro) = rv.as_object() {
let Some(k) = receptor_index(p_str(ro, "receptor", "")) else { continue; };
let level = p_f64(ro, "level", 1.0);
for i in t.select(p_str(ro, "condition", "role>=0")) {
t.rec[i][k] = level;
}
}
}
}
}
"assign_receptors" => {
let mode = p_str(pm, "mode", "none");
if mode == "none" { return; }
for k in 0..t.syn.pre.len() {
let tx = t.tx[t.syn.pre[k]];
let ex = &t.rec[t.syn.post[k]];
let mut cand: Vec<(usize, f64)> = Vec::new();
for (ri, spec) in RECEPTORS.iter().enumerate() {
if ((tx >> spec.tx_idx) & 1) != 0 && ex[ri] > 0.0 {
cand.push((ri, ex[ri]));
}
}
if cand.is_empty() { continue; }
if mode == "max" {
cand.sort_by(|a, b| b.1.total_cmp(&a.1));
t.syn.rc[k] = cand[0].0 as i8;
} else {
let sum: f64 = cand.iter().map(|c| c.1).sum();
let mut u = r.random() * sum;
for (ri, lvl) in cand {
u -= lvl;
if u <= 0.0 { t.syn.rc[k] = ri as i8; break; }
}
}
}
}
"pharmacology" => {
let ctx_m = p_str(pm, "context", "none");
if ctx_m == "none" { return; }
let req_tx = p_bool(pm, "require_transmitter", false);
for k in 0..t.syn.pre.len() {
let rc = t.syn.rc[k];
if rc < 0 { continue; }
let spec = &RECEPTORS[rc as usize];
if req_tx && ((t.tx[t.syn.pre[k]] >> spec.tx_idx) & 1) == 0 {
t.syn.w[k] = 0;
continue;
}
let sg = if ctx_m == "immature" { spec.immature } else { spec.sign };
t.syn.w[k] = clip_w(sg * (t.syn.w[k] as f64).abs() * spec.gain);
}
}
"transporter_switch" => {
if !p_bool(pm, "enabled", false) { return; }
let mid = p_f64(pm, "midpoint", 0.0);
let width = p_f64(pm, "width", 1.0).max(1e-4);
let e_im = p_f64(pm, "e_immature", -45.0);
let e_mat = p_f64(pm, "e_mature", -75.0);
let v_rest = p_f64(pm, "v_rest", -65.0);
let by_gen = p_str(pm, "clock", "birth") == "generation";
for i in 0..t.n {
let age = if by_gen { t.gen[i] as f64 } else { t.stage - t.birth[i] };
t.ecl[i] = e_im + (e_mat - e_im) * sigm((age - mid) / width);
}
let ga = receptor_index("GABA_A").unwrap() as i8;
for k in 0..t.syn.pre.len() {
if t.syn.rc[k] == ga {
let sg = if t.ecl[t.syn.post[k]] - v_rest > 0.0 { 1 } else { -1 };
t.syn.w[k] = sg * t.syn.w[k].abs();
}
}
}
"apply_drug" => {
let dose = p_f64(pm, "dose", 0.0);
if !(dose > 0.0) { return; }
let Some(ri) = receptor_index(p_str(pm, "receptor", "AMPA")) else { return; };
let eff = p_str(pm, "effect", "antagonist");
let f = match eff {
"antagonist" => 1.0 / (1.0 + dose),
"agonist" => 1.0 + dose,
_ => 1.0 + dose * 0.5,
};
for k in 0..t.syn.pre.len() {
if t.syn.rc[k] == ri as i8 {
t.syn.w[k] = clip_w((t.syn.w[k] as f64) * f);
}
}
}
"neuromodulate" => {
let ticks = p_usize(pm, "ticks", 0);
let mod_cells = p_str(pm, "modulator_cells", "");
if ticks == 0 || mod_cells.is_empty() { return; }
let sp = p_f64(pm, "space_constant", 0.3).max(1e-3);
let eta = p_f64(pm, "eta", 0.05);
let win = p_usize(pm, "window", 5);
let w_max = p_f64(pm, "w_max", 1000.0);
let drive = p_f64(pm, "drive_hz", 100.0);
let sim = sim_tissue(t, ticks, r, drive, false, 0.01, cfg);
let c = spike_counts(&sim);
let m = t.select(mod_cells);
if m.is_empty() { return; }
let mut lvl = vec![0.0f64; t.n];
for i in 0..t.n {
for &q in &m {
lvl[i] += c[q] / (sim.t_ticks as f64) * (-t.dist3(i, q) / sp).jexp();
}
}
let co = coactivity(t, &sim, win);
for k in 0..t.syn.pre.len() {
if t.syn.plastic[k] != 0 {
let mag = ((t.syn.w[k] as f64).abs() + eta * (co[k] as f64) * lvl[t.syn.post[k]] * 10.0).clamp(0.0, w_max);
let sg = if t.syn.w[k] < 0 { -1 } else { 1 };
t.syn.w[k] = sg * (mag.round() as i16);
}
}
}
"dendritic_attenuate" => {
let lc = p_f64(pm, "length_constant", 0.0);
if !(lc > 0.0) { return; }
let dvel = p_f64(pm, "dendrite_velocity", 0.0);
for k in 0..t.syn.pre.len() {
let d = t.dist3(t.syn.pre[k], t.syn.post[k]) * 0.5;
if t.syn.w[k] != 0 {
let w = (t.syn.w[k] as f64) * (-d / lc).jexp();
let sg = if w < 0.0 { -1 } else { 1 };
t.syn.w[k] = sg * (w.abs().round().max(1.0) as i16);
}
if dvel > 0.0 {
t.syn.d[k] = ((t.syn.d[k] as i32) + (d / dvel).round() as i32).clamp(1, 31) as u8;
}
}
}
"motor_babbling" => {
let trials = p_usize(pm, "trials", 0);
if trials == 0 { return; }
let steps = p_usize(pm, "steps", 75);
let twitch = p_f64(pm, "twitch", 150.0);
let twitch_prob = p_f64(pm, "twitch_prob", 0.1);
let near = p_f64(pm, "near", 30.0);
let far = p_f64(pm, "far", 120.0).max(near);
let obstacle = p_f64(pm, "obstacle", 0.0);
let eta_p = p_f64(pm, "eta", -1.0);
let eta = if eta_p >= 0.0 { eta_p } else { g.body.eta };
let shaping = p_f64(pm, "shaping", 0.0);
t.compact();
let mut net = compile_net(t, cfg);
let mut st = new_net_state(&net, r.next_u32());
let mut rt = BrainRuntime::default();
let motors: Vec<usize> = net.out_idx.iter().copied().filter(|&i| i >= 0).map(|i| i as usize).collect();
let ib0 = net.ib.clone();
net.use_ib = true;
let pred = g.is_pred();
let sb = cfg.species_body(pred);
let rad = sb.size;
let lam = cfg.smell_range.max(1.0);
let ray = |x: f64, y: f64, ux: f64, uy: f64, ox: f64, oy: f64, orr: f64, lmax: f64| -> f64 {
let dx = ox - x;
let dy = oy - y;
let tt = dx * ux + dy * uy;
let c2 = dx * dx + dy * dy - tt * tt;
if c2 > orr * orr { return -1.0; }
let hh = (orr * orr - c2).sqrt();
let mut th = tt - hh;
if th < 0.0 {
if tt + hh < 0.0 { return -1.0; }
th = 0.0;
}
if th <= lmax { th } else { -1.0 }
};
let mut inp = [0.0f64; NIN];
for _ in 0..trials {
let (mut x, mut y, mut ang, mut bump, mut last) = (0.0, 0.0, 0.0, 0.0, 0.0);
let mut done: i32 = -1;
let d0 = r.uniform(near, far);
let th0 = r.uniform(-std::f64::consts::PI, std::f64::consts::PI);
let food = (d0 * th0.jcos(), d0 * th0.jsin(), 16.0, false);
let mut objs = vec![food];
if r.random() < obstacle {
let d1 = r.uniform(40.0, 100.0);
let th1 = th0 + r.uniform(1.0, 5.0);
objs.push((d1 * th1.jcos(), d1 * th1.jsin(), 25.0, true));
}
let (mut good, mut dopa, mut smell0) = (0.0, 0.0, -1.0);
for s in 0..steps {
for &m in &motors {
net.ib[m] = if r.random() < twitch_prob { r.uniform(0.0, twitch).round() as i16 } else { 0 };
}
inp.fill(0.0);
inp[0] = 1.0; inp[1] = 0.5; inp[4] = ((s as f64) * 0.2).jsin(); inp[5] = last; inp[28] = 1.0;
let mut fmax = 0.0f64;
for wi in 0..4 {
let thw = ang + sb.w_ang[wi];
let (ux, uy) = (thw.jcos(), thw.jsin());
let lmax = rad + sb.w_len[wi];
for &(ox, oy, orr, is_rock) in &objs {
let h = ray(x, y, ux, uy, ox, oy, orr, lmax);
if h < 0.0 { continue; }
let sv = 1.0 - (h - rad).max(0.0) / sb.w_len[wi];
inp[6 + wi] = inp[6 + wi].max(sv);
if !is_rock {
if pred { inp[19 + wi] = inp[19 + wi].max(sv); }
else { inp[10 + wi] = inp[10 + wi].max(sv); fmax = fmax.max(sv); }
}
}
}
let df = (food.0 - x).jhypot(food.1 - y);
let mouth = df < rad + food.2 + 3.0;
inp[2] = if mouth { 1.0 } else { 0.0 };
inp[3] = bump;
if !pred { inp[25] = fmax.max(if mouth { 1.0 } else { 0.0 }); }
inp[26] = good;
let nlx = x + (ang - 0.7).jcos() * rad * 1.5;
let nly = y + (ang - 0.7).jsin() * rad * 1.5;
let nrx = x + (ang + 0.7).jcos() * rad * 1.5;
let nry = y + (ang + 0.7).jsin() * rad * 1.5;
inp[29] = 1.0 - (-(-(food.0 - nlx).jhypot(food.1 - nly) / lam).jexp()).jexp();
inp[30] = 1.0 - (-(-(food.0 - nrx).jhypot(food.1 - nry) / lam).jexp()).jexp();
inp[31] = (ang.jsin() + 1.0) * 0.5;
inp[32] = (ang.jcos() + 1.0) * 0.5;
if shaping > 0.0 {
let sm = inp[29] + inp[30];
if smell0 >= 0.0 {
let dv = ((sm - smell0) * shaping).round().clamp(-200.0, 200.0) as i16;
for &q in &net.da { net.ib[q] = ib0[q].saturating_add(dv); }
}
smell0 = sm;
}
run_brain(&mut net, &mut st, t, &mut rt, &inp, PlasticityCfg::eta_only(eta), dopa, DT, cfg);
let fwd = rt.motor_out(0);
let turn = rt.motor_out(1);
let eat = rt.motor_out(if pred { 3 } else { 2 });
last = fwd;
ang += turn.clamp(-1.0, 1.0) * cfg.max_turn * DT;
let sp = (if fwd > 0.0 { fwd } else { fwd * 0.4 }) * cfg.max_speed * sb.speed * (8.0 / sb.size).jpowf(0.3);
x += ang.jcos() * sp * DT;
y += ang.jsin() * sp * DT;
for &(ox, oy, orr, _) in &objs {
let dx = x - ox;
let dy = y - oy;
let dd = dx.jhypot(dy);
let m = rad + orr;
if dd < m && dd > 1e-6 {
x = ox + dx / dd * m;
y = oy + dy / dd * m;
bump = 1.0;
}
}
good *= (-DT / 1.5).jexp();
bump *= (-DT / 0.3).jexp();
dopa *= (-DT).jexp();
if done < 0 && mouth && (eat > 0.0 || rt.motor_out(2) > 0.0) {
good = 1.0; dopa += 1.0; done = s as i32;
}
if done >= 0 && (s as i32) - done > 20 { break; }
}
}
for &i in &net.hid {
t.thr[i] = net.thr_f[i].round().clamp(1.0, 2047.0) as i16;
}
}
"freeze" => {
let dale = p_bool(pm, "dale", false);
for k in 0..t.syn.pre.len() {
let w = if dale {
(t.sign[t.syn.pre[k]] as f64) * (t.syn.w[k] as f64).abs()
} else {
t.syn.w[k] as f64
};
t.syn.w[k] = clip_w(w);
t.syn.d[k] = t.syn.d[k].clamp(1, 31);
}
}
_ => {}
}
}
