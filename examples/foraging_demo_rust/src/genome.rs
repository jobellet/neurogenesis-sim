use crate::jsmath::JsMath;
use crate::params::{Params, IN_LABELS, OUT_LABELS, RECEPTORS, TAG_K, TRANSMITTERS};
use crate::rng::Mulberry32;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyGene {
pub hue: f64,
pub sex: u8,
pub diet: String,
pub eta: f64,
#[serde(default)]
pub eta_slow: f64,
#[serde(default)]
pub eta_hebb: f64,
#[serde(default)]
pub wm_tau: f64,
#[serde(default)]
pub wm_gain: f64,
/// how far the dopamine cells' signal spreads (tissue units); absent = the world's `daSpace` (batch da1, 2026-12-16)
#[serde(default, skip_serializing_if = "Option::is_none")]
pub da_space: Option<f64>,
/// receptor gain of the cells that receive dopamine, for output (role 2) and other cells: near = min(1, gain * da_near);
/// absent = the old rule (batch da2, 2026-12-16)
#[serde(default, skip_serializing_if = "Option::is_none")]
pub da_rec_out: Option<f64>,
#[serde(default, skip_serializing_if = "Option::is_none")]
pub da_rec_hid: Option<f64>,
/// value of the variable `da_cut` in development conditions (absent = 0.25): which region-5 cells become dopamine cells
/// in genomes whose conditions read it (batch da2)
#[serde(default, skip_serializing_if = "Option::is_none")]
pub da_cut: Option<f64>,
}
impl Default for BodyGene {
fn default() -> Self {
Self {
hue: 90.0,
sex: 0,
diet: "forager".into(),
eta: 0.0,
eta_slow: 0.0,
eta_hebb: 0.0,
wm_tau: 0.0,
wm_gain: 0.0,
da_space: None,
da_rec_out: None,
da_rec_hid: None,
da_cut: None,
}
}
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StageEntry {
pub op: String,
#[serde(default)]
pub params: Map<String, Value>,
#[serde(default, skip_serializing_if = "Option::is_none")]
pub repeat: Option<Value>,
#[serde(default, skip_serializing_if = "Option::is_none")]
pub on: Option<bool>,
#[serde(default, skip_serializing_if = "Option::is_none")]
pub hidden: Option<bool>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DevProgram {
#[serde(default)]
pub fields: std::collections::BTreeMap<String, String>,
#[serde(default)]
pub schedule: Vec<StageEntry>,
}
/// Pre-flattened sorted representation of a genome's schedule for ultra-fast O(N) genetic distance.
#[derive(Clone, Debug, Default)]
pub struct DistCache {
pub eta: f64,
pub eta_slow: f64,
pub eta_hebb: f64,
pub wm_tau: f64,
pub wm_gain: f64,
pub da_space: Option<f64>,
pub da_rec_out: Option<f64>,
pub da_rec_hid: Option<f64>,
pub da_cut: Option<f64>,
pub entries: Vec<(String, Vec<(String, f64, f64)>)>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Genome {
pub body: BodyGene,
pub dev: DevProgram,
#[serde(skip)]
pub dist_cache: Option<Arc<DistCache>>,
}
impl Genome {
pub fn ensure_cache(&mut self) {
if self.dist_cache.is_none() {
self.dist_cache = Some(Arc::new(build_dist_cache(self)));
}
}
pub fn rebuild_cache(&mut self) {
self.dist_cache = Some(Arc::new(build_dist_cache(self)));
}
#[inline]
pub fn is_pred(&self) -> bool {
self.body.diet == "pred"
}
}
// ---------- Genes: {"g": [val, lo, hi]} or {"g": [val, lo, hi, 1]} ----------
#[inline]
pub fn is_gene(v: &Value) -> bool {
v.as_object()
.and_then(|o| o.get("g"))
.and_then(|g| g.as_array())
.map(|a| a.len() >= 3)
.unwrap_or(false)
}
pub fn g_float(v: f64, lo: f64, hi: f64) -> Value {
json!({"g": [v, lo, hi]})
}
pub fn g_int(v: i64, lo: i64, hi: i64) -> Value {
json!({"g": [v, lo, hi, 1]})
}
pub fn resolve_genes(v: &Value) -> Value {
if let Some(arr) = v.as_object().and_then(|o| o.get("g")).and_then(|g| g.as_array()) {
if arr.len() >= 3 {
let val = arr[0].as_f64().unwrap_or(0.0);
let is_int = arr.get(3).and_then(|x| x.as_f64()).unwrap_or(0.0) != 0.0;
return if is_int { json!(val.round()) } else { json!(val) };
}
}
match v {
Value::Array(a) => Value::Array(a.iter().map(resolve_genes).collect()),
Value::Object(o) => {
let mut m = Map::with_capacity(o.len());
for (k, val) in o {
m.insert(k.clone(), resolve_genes(val));
}
Value::Object(m)
}
_ => v.clone(),
}
}
pub fn resolve_f64(v: &Value) -> Option<f64> {
if let Some(arr) = v.as_object().and_then(|o| o.get("g")).and_then(|g| g.as_array()) {
if arr.len() >= 3 {
let val = arr[0].as_f64()?;
let is_int = arr.get(3).and_then(|x| x.as_f64()).unwrap_or(0.0) != 0.0;
return Some(if is_int { val.round() } else { val });
}
}
v.as_f64()
}
// ---------- Genetic distance (fast cached merge) ----------
fn flat_nums(v: &Value, path: &str, out: &mut Vec<(String, f64, f64)>) {
if let Some(arr) = v.as_object().and_then(|o| o.get("g")).and_then(|g| g.as_array()) {
if arr.len() >= 3 {
let val = arr[0].as_f64().unwrap_or(0.0);
let lo = arr[1].as_f64().unwrap_or(0.0);
let hi = arr[2].as_f64().unwrap_or(1.0);
let sc = (hi - lo).abs();
out.push((path.to_string(), val, if sc > 0.0 { sc } else { 1.0 }));
return;
}
}
if let Some(num) = v.as_f64() {
out.push((path.to_string(), num, num.abs().max(1.0)));
return;
}
match v {
Value::Array(a) => {
if path.ends_with(".pairs") {
for q in a {
if let Some(qa) = q.as_array() {
if qa.len() >= 3 {
let p0 = qa[0].as_str().unwrap_or("");
let p1 = qa[1].as_str().unwrap_or("");
let sub = format!("{}[{}>{}]", path, p0, p1);
flat_nums(&qa[2], &sub, out);
}
}
}
} else if path.ends_with(".cells") {
for (i, c) in a.iter().enumerate() {
let cname = c.get("name").and_then(|x| x.as_str());
let sub = match cname {
Some(n) => format!("{}[{}]", path, n),
None => format!("{}[{}]", path, i),
};
flat_nums(c, &sub, out);
}
} else {
for (i, x) in a.iter().enumerate() {
let sub = format!("{}[{}]", path, i);
flat_nums(x, &sub, out);
}
}
}
Value::Object(o) => {
for (k, val) in o {
let sub = format!("{}.{}", path, k);
flat_nums(val, &sub, out);
}
}
_ => {}
}
}
pub fn build_dist_cache(g: &Genome) -> DistCache {
let mut counts: HashMap<&str, usize> = HashMap::new();
let mut entries: Vec<(String, Vec<(String, f64, f64)>)> = Vec::with_capacity(g.dev.schedule.len());
for e in &g.dev.schedule {
let c = counts.entry(e.op.as_str()).or_insert(0);
*c += 1;
let key = format!("{}#{}", e.op, *c);
let mut flat = Vec::new();
let params_val = Value::Object(e.params.clone());
flat_nums(&params_val, "", &mut flat);
flat.sort_by(|a, b| a.0.cmp(&b.0));
// Deduplicate keys (last wins, matching JS Map)
let mut dedup: Vec<(String, f64, f64)> = Vec::with_capacity(flat.len());
for item in flat {
if let Some(last) = dedup.last_mut() {
if last.0 == item.0 {
*last = item;
continue;
}
}
dedup.push(item);
}
entries.push((key, dedup));
}
entries.sort_by(|a, b| a.0.cmp(&b.0));
DistCache {
    eta: g.body.eta,
    eta_slow: g.body.eta_slow,
    eta_hebb: g.body.eta_hebb,
    wm_tau: g.body.wm_tau,
    wm_gain: g.body.wm_gain,
    da_space: g.body.da_space,
    da_rec_out: g.body.da_rec_out,
    da_rec_hid: g.body.da_rec_hid,
    da_cut: g.body.da_cut,
    entries,
}
}
fn entry_dist_cached(a: &[(String, f64, f64)], b: &[(String, f64, f64)]) -> f64 {
let mut i = 0;
let mut j = 0;
let mut un = 0usize;
let mut dd = 0.0f64;
let mut n = 0usize;
while i < a.len() && j < b.len() {
match a[i].0.cmp(&b[j].0) {
std::cmp::Ordering::Less => { un += 1; i += 1; }
std::cmp::Ordering::Greater => { un += 1; j += 1; }
std::cmp::Ordering::Equal => {
dd += ((a[i].1 - b[j].1).abs() / a[i].2.max(b[j].2)).min(1.0);
n += 1;
i += 1;
j += 1;
}
}
}
un += (a.len() - i) + (b.len() - j);
let denom = 1usize.max(a.len()).max(b.len()) as f64;
(un as f64) / denom + if n > 0 { dd / (n as f64) } else { 0.0 }
}
pub fn gen_dist(g1: &Genome, g2: &Genome) -> f64 {
let c1_owned;
let c1 = match &g1.dist_cache {
Some(c) => c.as_ref(),
None => { c1_owned = build_dist_cache(g1); &c1_owned }
};
let c2_owned;
let c2 = match &g2.dist_cache {
Some(c) => c.as_ref(),
None => { c2_owned = build_dist_cache(g2); &c2_owned }
};
let a = &c1.entries;
let b = &c2.entries;
let mut i = 0;
let mut j = 0;
let mut d = 0.0f64;
while i < a.len() && j < b.len() {
match a[i].0.cmp(&b[j].0) {
std::cmp::Ordering::Less => { d += 1.0; i += 1; }
std::cmp::Ordering::Greater => { d += 1.0; j += 1; }
std::cmp::Ordering::Equal => {
d += entry_dist_cached(&a[i].1, &b[j].1);
i += 1;
j += 1;
}
}
}
d += ((a.len() - i) + (b.len() - j)) as f64;
let n = 1usize.max(a.len()).max(b.len()) as f64;
let base = (d / n) * 2.0 + (c1.eta - c2.eta).abs()
    + (c1.eta_slow - c2.eta_slow).abs()
    + (c1.eta_hebb - c2.eta_hebb).abs()
    + ((c1.wm_tau - c2.wm_tau).abs() / 20.0)
    + (c1.wm_gain - c2.wm_gain).abs();
// da_space (batch da1): a term only when both genomes carry the gene, so old genomes keep their exact distances
let mut d = match (c1.da_space, c2.da_space) {
    (Some(a), Some(b)) => base + (a.max(1e-6).jln() - b.max(1e-6).jln()).abs() / 4.0,
    _ => base,
};
// batch da2: one term per new gene, only when both genomes carry it
if let (Some(a), Some(b)) = (c1.da_rec_out, c2.da_rec_out) { d += (a.max(1e-6).jln() - b.max(1e-6).jln()).abs() / 4.0; }
if let (Some(a), Some(b)) = (c1.da_rec_hid, c2.da_rec_hid) { d += (a.max(1e-6).jln() - b.max(1e-6).jln()).abs() / 4.0; }
if let (Some(a), Some(b)) = (c1.da_cut, c2.da_cut) { d += (a - b).abs(); }
d
}
// ---------- Mutation ----------
fn mutate_value_genes(v: &mut Value, m: f64, p: &Params, rng: &mut Mulberry32) {
if let Some(arr) = v.as_object_mut().and_then(|o| o.get_mut("g")).and_then(|g| g.as_array_mut()) {
if arr.len() >= 3 {
if rng.next_f64() < p.mut_w * m {
let cur = arr[0].as_f64().unwrap_or(0.0);
let lo = arr[1].as_f64().unwrap_or(0.0);
let hi = arr[2].as_f64().unwrap_or(1.0);
let is_int = arr.get(3).and_then(|x| x.as_f64()).unwrap_or(0.0) != 0.0;
let mut nv = (cur + rng.gauss() * p.mut_sd * (hi - lo)).clamp(lo.min(hi), lo.max(hi));
if is_int {
nv = nv.round();
}
arr[0] = json!(nv);
}
return;
}
}
match v {
Value::Array(a) => {
for x in a {
mutate_value_genes(x, m, p, rng);
}
}
Value::Object(o) => {
for (_, val) in o.iter_mut() {
mutate_value_genes(val, m, p, rng);
}
}
_ => {}
}
}
fn random_stage(sch: &[StageEntry], p: &Params, rng: &mut Mulberry32) -> StageEntry {
if !sch.is_empty() && rng.next_f64() < 0.5 {
let mut e = sch[rng.rint(sch.len())].clone();
e.hidden = Some(false);
let mut pv = Value::Object(e.params);
mutate_value_genes(&mut pv, 4.0, p, rng);
e.params = pv.as_object().cloned().unwrap_or_default();
return e;
}
const ALL_OPS: &[&str] = &[
"seed_cells", "cell_cycle_clock", "proliferate", "apoptosis", "tissue_expand",
"migrate", "sort", "mosaic", "express", "temporal_competence", "differentiate",
"differentiate_by_expression", "grow_axons", "random_projection", "cluster_boutons",
"partner_select", "bilinear_select", "fasciculate", "choice_point", "wire_by_affinity",
"secrete_cue", "grow_arbors", "arbor_synapses", "prune", "scale", "refine_by_activity",
"competitive_elimination", "critical_period_gate", "myelinate", "set_transmitters",
"express_receptors", "assign_receptors", "pharmacology", "transporter_switch",
"apply_drug", "neuromodulate", "dendritic_attenuate", "motor_babbling",
];
let op = ALL_OPS[rng.rint(ALL_OPS.len())].to_string();
let mut params = Map::new();
fn cond(rng: &mut Mulberry32) -> String {
let idx = rng.rint(6);
match idx {
0 => "role==0".into(),
1 => "role==1".into(),
2 => format!("e{}>0.5", 5 + rng.rint(4)),
3 => format!("e{}<0.5", 5 + rng.rint(4)),
4 => "sign<0".into(),
_ => "sign>0".into(),
}
}
fn gv(rng: &mut Mulberry32, lo: f64, hi: f64) -> Value {
let v = (rng.range(lo, hi) * 1000.0).round() / 1000.0;
g_float(v, lo, hi)
}
match op.as_str() {
"seed_cells" => { params.insert("N".into(), g_int(rng.range(0.0, 20.0).round() as i64, 0, 200)); }
"proliferate" => { params.insert("prob".into(), gv(rng, 0.0, 1.0)); params.insert("cells".into(), json!(cond(rng))); }
"cell_cycle_clock" => { params.insert("k".into(), gv(rng, 0.0, 1.0)); }
"mosaic" => { params.insert("radius".into(), gv(rng, 0.0, 0.3)); params.insert("cells".into(), json!(cond(rng))); }
"grow_axons" => {
params.insert("projections".into(), json!([{
"src": cond(rng), "dst": cond(rng), "sigma": gv(rng, 0.05, 1.0), "p0": gv(rng, 0.0, 1.0), "w": gv(rng, 0.0, 600.0)
}]));
}
"wire_by_affinity" => {
params.insert("A".into(), json!("same"));
params.insert("p0".into(), gv(rng, 0.0, 1.0));
params.insert("w".into(), gv(rng, 0.0, 1200.0));
}
"prune" => { params.insert("threshold".into(), gv(rng, 0.0, 300.0)); }
"scale" => { params.insert("target".into(), gv(rng, 0.0, 4000.0)); }
"set_transmitters" => {
params.insert("rules".into(), json!([{"condition": cond(rng), "transmitters": [TRANSMITTERS[rng.rint(TRANSMITTERS.len())]]}]));
}
"express_receptors" => {
params.insert("rules".into(), json!([{"condition": cond(rng), "receptor": RECEPTORS[rng.rint(RECEPTORS.len())].name, "level": gv(rng, 0.0, 2.0)}]));
}
"express" => {
let w: Vec<Value> = (0..TAG_K).map(|_| Value::Array((0..TAG_K).map(|_| gv(rng, -4.0, 4.0)).collect())).collect();
params.insert("K".into(), json!(TAG_K));
params.insert("weights".into(), Value::Array(w));
}
_ => {}
}
StageEntry { op, params, repeat: None, on: None, hidden: None }
}
fn named_cells(sch: &[StageEntry]) -> Vec<String> {
let mut out = Vec::new();
for e in sch {
if e.op == "place_by_hand" {
if let Some(cells) = e.params.get("cells").and_then(|v| v.as_array()) {
for c in cells {
if let Some(n) = c.get("name").and_then(|x| x.as_str()) {
out.push(n.to_string());
}
}
}
}
}
out
}
pub fn mutate(g: &mut Genome, strength: f64, p: &Params, rng: &mut Mulberry32) {
let m = p.mut_rate * strength;
for e in &mut g.dev.schedule {
let mut pv = Value::Object(std::mem::take(&mut e.params));
mutate_value_genes(&mut pv, m, p, rng);
e.params = pv.as_object().cloned().unwrap_or_default();
if let Some(ref mut rep) = e.repeat {
mutate_value_genes(rep, m, p, rng);
}
}
// By-hand wiring mutations (only active if mutAddSyn/mutDelSyn/mutAddNode/mutDelNode > 0)
if p.mut_add_syn > 0.0 || p.mut_del_syn > 0.0 || p.mut_add_node > 0.0 || p.mut_del_node > 0.0 {
let nodes = named_cells(&g.dev.schedule);
let hand_indices: Vec<usize> = g.dev.schedule.iter().enumerate()
.filter(|(_, e)| e.op == "connect_by_hand")
.map(|(i, _)| i)
.collect();
if rng.next_f64() < p.mut_add_syn * m {
let r1 = rng.next_f64();
let a = if !nodes.is_empty() && r1 < 0.35 {
format!("h:{}", nodes[rng.rint(nodes.len())])
} else if r1 < 0.92 {
format!("in:{}", IN_LABELS[rng.rint(IN_LABELS.len())])
} else {
format!("out:{}", OUT_LABELS[rng.rint(OUT_LABELS.len())])
};
let b = if !nodes.is_empty() && rng.next_f64() < 0.4 {
format!("h:{}", nodes[rng.rint(nodes.len())])
} else {
format!("out:{}", OUT_LABELS[rng.rint(OUT_LABELS.len())])
};
let w = (rng.gauss() * 200.0).round();
let new_pair = json!([a, b, g_float(w, -600.0, 600.0)]);
if hand_indices.is_empty() {
let mut params = Map::new();
params.insert("pairs".into(), json!([new_pair]));
g.dev.schedule.push(StageEntry { op: "connect_by_hand".into(), params, repeat: None, on: None, hidden: None });
} else {
let idx = hand_indices[rng.rint(hand_indices.len())];
let pairs = g.dev.schedule[idx].params.entry("pairs").or_insert_with(|| json!([]));
if let Some(arr) = pairs.as_array_mut() {
arr.push(new_pair);
}
}
}
if rng.next_f64() < p.mut_del_syn * m && !hand_indices.is_empty() {
let idx = hand_indices[rng.rint(hand_indices.len())];
if let Some(arr) = g.dev.schedule[idx].params.get_mut("pairs").and_then(|v| v.as_array_mut()) {
if !arr.is_empty() {
let k = rng.rint(arr.len());
arr.remove(k);
}
}
}
}
if !p.fixed_pipeline {
if rng.next_f64() < p.mut_stage_add * m {
let st = random_stage(&g.dev.schedule, p, rng);
let at = rng.rint(g.dev.schedule.len() + 1);
g.dev.schedule.insert(at, st);
}
if !g.dev.schedule.is_empty() && rng.next_f64() < p.mut_stage_del * m {
let k = rng.rint(g.dev.schedule.len());
g.dev.schedule.remove(k);
}
if !g.dev.schedule.is_empty() && rng.next_f64() < p.mut_stage_dup * m {
let k = rng.rint(g.dev.schedule.len());
if !g.dev.schedule[k].hidden.unwrap_or(false) {
let dup = g.dev.schedule[k].clone();
g.dev.schedule.insert(k + 1, dup);
}
}
if g.dev.schedule.len() > 1 && rng.next_f64() < p.mut_stage_swap * m {
let k = rng.rint(g.dev.schedule.len() - 1);
g.dev.schedule.swap(k, k + 1);
}
if !g.dev.schedule.is_empty() && rng.next_f64() < p.mut_stage_toggle * m {
let k = rng.rint(g.dev.schedule.len());
let cur = g.dev.schedule[k].on.unwrap_or(true);
g.dev.schedule[k].on = Some(!cur);
}
}
if p.mut_dup_module > 0.0 && rng.next_f64() < p.mut_dup_module * m {
for e in g.dev.schedule.iter_mut() {
if e.op == "lineage_grn" {
let mut mods: Vec<crate::morpho::MorphoModule> = e.params.get("modules")
    .and_then(|v| serde_json::from_value(v.clone()).ok())
    .unwrap_or_else(|| vec![crate::morpho::MorphoModule::default_root()]);
if !mods.is_empty() {
    let k = rng.rint(mods.len());
    let _ = crate::morpho::duplicate_module(&mut mods, k, rng);
    if let Ok(val) = serde_json::to_value(&mods) {
        e.params.insert("modules".into(), val);
    }
}
break;
}
}
}
g.body.hue = (g.body.hue + rng.gauss() * 2.0 + 360.0) % 360.0;
if rng.next_f64() < p.mut_eta * m {
g.body.eta = (g.body.eta + rng.gauss() * 0.05).clamp(-1.0, 1.0);
}
if p.elig_slow_tau > 0.0 && rng.next_f64() < p.mut_eta * m {
g.body.eta_slow = (g.body.eta_slow + rng.gauss() * 0.08).clamp(0.0, 1.0);
}
if p.hebb_scale > 0.0 && rng.next_f64() < p.mut_eta * m {
g.body.eta_hebb = (g.body.eta_hebb + rng.gauss() * 0.08).clamp(0.0, 1.0);
}
if p.wm_max_tau > 0.0 {
if rng.next_f64() < p.mut_eta * m {
g.body.wm_tau = (g.body.wm_tau + rng.gauss() * (0.1 * p.wm_max_tau)).clamp(0.0, p.wm_max_tau);
}
if rng.next_f64() < p.mut_eta * m {
g.body.wm_gain = (g.body.wm_gain + rng.gauss() * 0.08).clamp(0.0, 1.0);
}
}
// da_space (batch da1): ln(da_space) += N(0, mutDaSpace), clamped to [0.02, 20]; no random draw for a genome without
// the gene or when mutDaSpace = 0 (frozen arm), so old genomes mutate exactly as before
if let Some(ds) = g.body.da_space {
if p.mut_da_space > 0.0 && rng.next_f64() < p.mut_eta * m {
g.body.da_space = Some((ds.max(1e-6).jln() + rng.gauss() * p.mut_da_space).jexp().clamp(0.02, 20.0));
}
}
// batch da2: receptor gains (log scale) and the dopamine-cell cut-off (normal); no draw without the gene or when frozen
if let Some(v) = g.body.da_rec_out {
if p.mut_da_rec > 0.0 && rng.next_f64() < p.mut_eta * m {
g.body.da_rec_out = Some((v.max(1e-6).jln() + rng.gauss() * p.mut_da_rec).jexp().clamp(0.05, 20.0));
}
}
if let Some(v) = g.body.da_rec_hid {
if p.mut_da_rec > 0.0 && rng.next_f64() < p.mut_eta * m {
g.body.da_rec_hid = Some((v.max(1e-6).jln() + rng.gauss() * p.mut_da_rec).jexp().clamp(0.05, 20.0));
}
}
if let Some(v) = g.body.da_cut {
if p.mut_da_cut > 0.0 && rng.next_f64() < p.mut_eta * m {
g.body.da_cut = Some((v + rng.gauss() * p.mut_da_cut).clamp(0.05, 0.6));
}
}
g.body.eta = g.body.eta.max(p.floor_eta);
g.rebuild_cache();
}
// ---------- Crossover ----------
fn cross_pairs(a: &[Value], b: &[Value], p: &Params, rng: &mut Mulberry32) -> Value {
let key = |q: &Value| -> String {
let qa = q.as_array();
format!(
"{}>{}",
qa.and_then(|x| x.get(0)).and_then(|x| x.as_str()).unwrap_or(""),
qa.and_then(|x| x.get(1)).and_then(|x| x.as_str()).unwrap_or("")
)
};
let mb: HashMap<String, &Value> = b.iter().map(|q| (key(q), q)).collect();
let mut ma: HashSet<String> = HashSet::with_capacity(a.len());
let mut out = Vec::with_capacity(a.len());
for q in a {
let k = key(q);
ma.insert(k.clone());
if let Some(o) = mb.get(&k) {
if rng.next_f64() < 0.5 {
out.push((*o).clone());
} else {
out.push(q.clone());
}
} else {
out.push(q.clone());
}
}
for q in b {
if !ma.contains(&key(q)) && rng.next_f64() < p.mate_disjoint {
out.push(q.clone());
}
}
Value::Array(out)
}
fn cross_cells(a: &[Value], b: &[Value], p: &Params, rng: &mut Mulberry32) -> Value {
let mb: HashMap<&str, &Value> = b.iter()
.filter_map(|c| c.get("name").and_then(|n| n.as_str()).map(|n| (n, c)))
.collect();
let mut ma: HashSet<&str> = HashSet::new();
let mut out = Vec::with_capacity(a.len());
for c in a {
if let Some(n) = c.get("name").and_then(|x| x.as_str()) {
ma.insert(n);
if let Some(o) = mb.get(n) {
out.push(cross_value(c, o, p, rng));
continue;
}
}
out.push(c.clone());
}
for c in b {
if let Some(n) = c.get("name").and_then(|x| x.as_str()) {
if !ma.contains(n) {
out.push(c.clone());
}
}
}
Value::Array(out)
}
fn cross_value(a: &Value, b: &Value, p: &Params, rng: &mut Mulberry32) -> Value {
if is_gene(a) && is_gene(b) {
return if rng.next_f64() < 0.5 { a.clone() } else { b.clone() };
}
if let (Some(aa), Some(ba)) = (a.as_array(), b.as_array()) {
if aa.len() == ba.len() {
return Value::Array(aa.iter().zip(ba.iter()).map(|(x, y)| cross_value(x, y, p, rng)).collect());
}
}
if let (Some(ao), Some(bo)) = (a.as_object(), b.as_object()) {
let mut out = Map::with_capacity(ao.len());
for (k, av) in ao {
if let Some(bv) = bo.get(k) {
let cv = if k == "pairs" {
match (av.as_array(), bv.as_array()) {
(Some(x), Some(y)) => cross_pairs(x, y, p, rng),
_ => cross_value(av, bv, p, rng),
}
} else if k == "cells" {
match (av.as_array(), bv.as_array()) {
(Some(x), Some(y)) => cross_cells(x, y, p, rng),
_ => cross_value(av, bv, p, rng),
}
} else {
cross_value(av, bv, p, rng)
};
out.insert(k.clone(), cv);
} else {
out.insert(k.clone(), av.clone());
}
}
return Value::Object(out);
}
a.clone()
}
pub fn crossover(ga: &Genome, gb: &Genome, p: &Params, rng: &mut Mulberry32) -> Genome {
fn keyed(sch: &[StageEntry]) -> Vec<(String, &StageEntry)> {
let mut c: HashMap<&str, usize> = HashMap::new();
sch.iter().map(|e| {
let n = c.entry(e.op.as_str()).or_insert(0);
*n += 1;
(format!("{}#{}", e.op, *n), e)
}).collect()
}
let ka = keyed(&ga.dev.schedule);
let kb = keyed(&gb.dev.schedule);
let mb: HashMap<String, &StageEntry> = kb.iter().map(|(k, e)| (k.clone(), *e)).collect();
let ma: HashSet<String> = ka.iter().map(|(k, _)| k.clone()).collect();
let mut sch = Vec::with_capacity(ka.len());
for (k, a) in &ka {
if let Some(b) = mb.get(k) {
let pv = cross_value(&Value::Object(a.params.clone()), &Value::Object(b.params.clone()), p, rng);
let rep = match (&a.repeat, &b.repeat) {
(Some(ra), Some(rb)) => Some(cross_value(ra, rb, p, rng)),
(Some(ra), None) => Some(ra.clone()),
_ => None,
};
sch.push(StageEntry {
op: a.op.clone(),
params: pv.as_object().cloned().unwrap_or_default(),
repeat: rep,
on: a.on,
hidden: a.hidden,
});
} else {
sch.push((*a).clone());
}
}
for (i, (k, b)) in kb.iter().enumerate() {
if !ma.contains(k) && rng.next_f64() < p.mate_disjoint {
let at = i.min(sch.len());
sch.insert(at, (*b).clone());
}
}
let mut fields = gb.dev.fields.clone();
for (k, v) in &ga.dev.fields {
fields.insert(k.clone(), v.clone());
}
let mut body = ga.body.clone();
if rng.next_f64() < 0.5 {
body.eta = gb.body.eta;
}
if p.elig_slow_tau > 0.0 && rng.next_f64() < 0.5 {
body.eta_slow = gb.body.eta_slow;
}
if p.hebb_scale > 0.0 && rng.next_f64() < 0.5 {
body.eta_hebb = gb.body.eta_hebb;
}
if p.wm_max_tau > 0.0 {
if rng.next_f64() < 0.5 { body.wm_tau = gb.body.wm_tau; }
if rng.next_f64() < 0.5 { body.wm_gain = gb.body.wm_gain; }
}
// da_space (batch da1): a child of a carrier always carries the gene; drawn (one random number) only when both parents carry it
body.da_space = ga.body.da_space.or(gb.body.da_space);
if ga.body.da_space.is_some() && gb.body.da_space.is_some() {
if rng.next_f64() < 0.5 { body.da_space = gb.body.da_space; }
}
// batch da2: the same rule for the receptor gains and the cut-off
body.da_rec_out = ga.body.da_rec_out.or(gb.body.da_rec_out);
if ga.body.da_rec_out.is_some() && gb.body.da_rec_out.is_some() && rng.next_f64() < 0.5 { body.da_rec_out = gb.body.da_rec_out; }
body.da_rec_hid = ga.body.da_rec_hid.or(gb.body.da_rec_hid);
if ga.body.da_rec_hid.is_some() && gb.body.da_rec_hid.is_some() && rng.next_f64() < 0.5 { body.da_rec_hid = gb.body.da_rec_hid; }
body.da_cut = ga.body.da_cut.or(gb.body.da_cut);
if ga.body.da_cut.is_some() && gb.body.da_cut.is_some() && rng.next_f64() < 0.5 { body.da_cut = gb.body.da_cut; }
let dh = ((gb.body.hue - ga.body.hue + 540.0) % 360.0) - 180.0;
body.hue = (ga.body.hue + dh / 2.0 + 360.0) % 360.0;
body.sex = rng.rint(2) as u8;
let mut child = Genome {
body,
dev: DevProgram { fields, schedule: sch },
dist_cache: None,
};
child.rebuild_cache();
child
}
// ---------- Built-in Founders (gradientGenome + motor_babbling) & JSON Loader ----------
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FounderLineage {
pub name: String,
#[serde(default = "default_founder_count")]
pub count: usize,
#[serde(default)]
pub genome: Option<Genome>,
#[serde(default)]
pub genomes: Option<Vec<Genome>>,
}
fn default_founder_count() -> usize { 15 }
/// Adds, once, a plastic projection from each hidden region (1-5) to itself to the first grow_axons stage, with p0 = 0 as a
/// mutable gene in [0, 1] and weight a gene in [0, 900]. While p0 stays 0 nothing changes (the stage skips it without a draw).
pub fn add_recurrent(g: &mut Genome) -> bool {
for e in g.dev.schedule.iter_mut() {
if e.op != "grow_axons" { continue; }
let projs = e.params.entry("projections").or_insert_with(|| json!([]));
let Some(arr) = projs.as_array_mut() else { return false };
if arr.iter().any(|p| p.get("tag").and_then(|t| t.as_str()) == Some("recur")) { return false; }
for k in 1..=5 {
arr.push(json!({"tag": "recur", "src": format!("region=={}", k), "dst": format!("region=={}", k),
"sigma": 0.2, "p0": {"g": [0.0, 0.0, 1.0]}, "w": {"g": [100.0, 0.0, 900.0]}, "plastic": true}));
}
return true;
}
false
}
/// Adds, once, plastic associative and inhibitory-feedback projections between Kenyon cells (region 4), inhibitory
/// region 3, and the eat motor output, with p0 = 0 mutable. While p0 stays 0 nothing changes.
pub fn add_assoc(g: &mut Genome) -> bool {
for e in g.dev.schedule.iter_mut() {
if e.op != "grow_axons" { continue; }
let projs = e.params.entry("projections").or_insert_with(|| json!([]));
let Some(arr) = projs.as_array_mut() else { return false };
if arr.iter().any(|p| p.get("tag").and_then(|t| t.as_str()) == Some("assoc")) { return false; }
arr.push(json!({"tag": "assoc", "src": "region==4", "dst": "region==4", "sigma": 1000, "p0": {"g": [0.0, 0.0, 1.0]}, "w": {"g": [150.0, 0.0, 900.0]}, "plastic": true}));
arr.push(json!({"tag": "assoc", "src": "region==4", "dst": "region==3", "sigma": 1000, "p0": {"g": [0.0, 0.0, 1.0]}, "w": {"g": [150.0, 0.0, 900.0]}, "plastic": true}));
arr.push(json!({"tag": "assoc", "src": "region==3", "dst": "region==4", "sigma": 1000, "p0": {"g": [0.0, 0.0, 1.0]}, "w": {"g": [150.0, 0.0, 900.0]}, "plastic": true}));
arr.push(json!({"tag": "assoc", "src": "region==3", "dst": "role==2 && io==4", "sigma": 1000, "p0": {"g": [0.0, 0.0, 1.0]}, "w": {"g": [200.0, 0.0, 900.0]}, "plastic": true}));
return true;
}
false
}
/// senseLinks: for each sensory input of `spec` ("energy,clock", or "unconnected": every base input) that no projection or
/// random projection of the genome can read (its source evaluated for a sensory cell of that io), adds to the first grow_axons stage two plastic
/// projections tagged "sense", to the hidden cells and to the outputs, with p0 = 0 as a mutable gene in [0, 1] and weight a
/// gene in [0, 900]. While p0 stays 0 nothing changes (no synapse, no draw). Returns the number of inputs linked.
pub fn add_sense_links(g: &mut Genome, spec: &str) -> usize {
let spec = spec.trim();
if spec.is_empty() { return 0; }
let want: Vec<usize> = if spec == "unconnected" { (0..crate::params::NIN_BASE).collect() } else {
spec.split(',').filter_map(|l| crate::params::IN_LABELS.iter().position(|x| *x == l.trim())).collect()
};
let mut srcs: Vec<String> = Vec::new();
for e in g.dev.schedule.iter() {
if let Some(arr) = e.params.get("projections").and_then(|v| v.as_array()) {
for p in arr { if let Some(s) = p.get("src").and_then(|v| v.as_str()) { srcs.push(s.to_string()); } }
}
if let Some(s) = e.params.get("sources").and_then(|v| v.as_str()) { srcs.push(s.to_string()); }
}
let read = |k: usize| srcs.iter().any(|s| matches!(crate::expr::compile_expr(s), Ok(Some(e)) if e.eval_role_io(1.0, k as f64) != 0.0));
let ks: Vec<usize> = want.into_iter().filter(|&k| !read(k)).collect();
if ks.is_empty() { return 0; }
for e in g.dev.schedule.iter_mut() {
if e.op != "grow_axons" { continue; }
let projs = e.params.entry("projections").or_insert_with(|| json!([]));
let Some(arr) = projs.as_array_mut() else { return 0 };
for &k in &ks {
for dst in ["role==0", "role==2"] {
arr.push(json!({"tag": "sense", "src": format!("role==1 && io=={}", k), "dst": dst,
"sigma": 1000, "p0": {"g": [0.0, 0.0, 1.0]}, "w": {"g": [100.0, 0.0, 900.0]}, "plastic": true}));
}
}
return ks.len();
}
0
}
impl FounderLineage {
pub fn genome_list(&self) -> Vec<Genome> {
if let Some(gs) = &self.genomes {
if !gs.is_empty() {
return gs.clone();
}
}
if let Some(g) = &self.genome {
return vec![g.clone()];
}
Vec::new()
}
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FoundersFile {
#[serde(default)]
pub world: Option<Value>,
pub lineages: Vec<FounderLineage>,
}
pub fn gradient_genome(pred: bool, hue: f64, with_babbling: bool) -> Genome {
let lr = |s: Value| -> (Value, Value, Value) {
(json!([[0,0,0],[0,s,0],[0,0,0]]), json!([0,0,0]), json!([1000, g_float(0.22, 0.03, 1.0), 1000]))
};
let to_motor = |s: Value| -> (Value, Value, Value) {
(json!([[0,0,0],[0,s,0],[0,0,0]]), json!([0,0,0]), json!([1000, g_float(0.3, 0.03, 1.0), 1000]))
};
let p_map = |src: &str, dst: &str, (b, c, sig): (Value, Value, Value), p0: Value, w: Value, plastic: bool| -> Value {
json!({"src": src, "dst": dst, "B": b, "c": c, "sigma": sig, "p0": p0, "w": w, "plastic": plastic})
};
let p_diff = |src: &str, dst: &str, p0: Value, w: Value, plastic: bool| -> Value {
json!({"src": src, "dst": dst, "sigma": 1000, "p0": p0, "w": w, "plastic": plastic})
};
let r_pool = "region==1";
let r_loco = "region==2";
let r_stop = "region==3";
let r_kc = "region==4";
let r_da = "region==5 && e0<0.25";
let r_bad = "region==5 && e0>=0.25 && e0<0.45";
let r_dayrel = "region==5 && e0>=0.45 && e0<0.6";
let r_night = "region==5 && e0>=0.6";
let mut proj = vec![
p_map("role==1 && io>=6 && io<=9", r_pool, lr(g_float(-2.0, -4.0, 4.0)), g_float(0.7, 0.0, 1.0), g_float(300.0, 0.0, 900.0), false),
p_map("role==1 && io>=10 && io<=13", r_pool, lr(g_float(2.0, -4.0, 4.0)), g_float(0.7, 0.0, 1.0), g_float(400.0, 0.0, 900.0), false),
p_map("role==1 && io>=19 && io<=22", r_pool, lr(g_float(if pred { 2.0 } else { -2.0 }, -4.0, 4.0)), g_float(0.7, 0.0, 1.0), g_float(450.0, 0.0, 900.0), false),
p_map("role==1 && io>=14 && io<=17", r_pool, lr(g_float(2.0, -4.0, 4.0)), g_float(0.2, 0.0, 1.0), g_float(150.0, 0.0, 900.0), false),
p_map(r_pool, "role==2 && (io==2 || io==3)", to_motor(g_float(2.0, -4.0, 4.0)), g_float(0.8, 0.0, 1.0), g_float(350.0, 0.0, 900.0), pred),
p_diff("role==1 && io==0", r_loco, g_float(0.8, 0.0, 1.0), g_float(350.0, 0.0, 900.0), false),
p_diff("role==1 && io>=19 && io<=22", r_loco, g_float(0.5, 0.0, 1.0), g_float(300.0, 0.0, 900.0), false),
p_diff(r_loco, "role==2 && io==0", json!(1), g_float(250.0, 0.0, 900.0), false),
p_diff("role==1 && (io==2 || io==27)", r_stop, g_float(0.8, 0.0, 1.0), g_float(500.0, 0.0, 900.0), false),
p_diff(r_stop, "role==2 && io==0", json!(1), g_float(500.0, 0.0, 900.0), false),
p_diff("role==1 && io==0", r_da, g_float(0.8, 0.0, 1.0), g_float(200.0, 0.0, 600.0), false),
p_diff("role==1 && io==26", r_da, json!(1), g_float(600.0, 0.0, 900.0), false),
p_diff("role==1 && io==27", r_bad, json!(1), g_float(600.0, 0.0, 900.0), false),
p_diff(r_bad, r_da, json!(1), g_float(900.0, 0.0, 2000.0), false),
];
if pred {
proj.push(p_diff(r_loco, "role==2 && io==5", json!(1), g_float(250.0, 0.0, 900.0), false));
proj.push(p_diff("role==1 && io==2", "role==2 && io==4", json!(1), g_float(500.0, 0.0, 900.0), false));
} else {
proj.push(p_diff(r_kc, "role==2 && io==4", g_float(0.8, 0.0, 1.0), g_float(450.0, 0.0, 900.0), true));
proj.push(p_diff("role==1 && io==2", "role==2 && io==4", json!(1), g_float(250.0, 0.0, 900.0), false));
proj.push(p_diff("role==1 && io==0", r_night, g_float(0.8, 0.0, 1.0), g_float(500.0, 0.0, 900.0), false));
proj.push(p_diff("role==1 && io==28", r_dayrel, json!(1), g_float(600.0, 0.0, 900.0), false));
proj.push(p_diff(r_dayrel, r_night, json!(1), g_float(1200.0, 0.0, 2000.0), false));
}
let mk = |op: &str, v: Value| StageEntry {
op: op.into(),
params: v.as_object().cloned().unwrap_or_default(),
repeat: None, on: None, hidden: None,
};
let seed_st = |n: i64, c: [f64; 3], rad: [f64; 3], reg: i64, ct: i64| {
mk("seed_cells", json!({
"N": g_int(n, 1, n * 3),
"center": [g_float(c[0], 0.05, 0.95), g_float(c[1], 0.05, 0.95), g_float(c[2], 0.05, 0.95)],
"radii": rad, "region": reg, "cell_type": ct
}))
};
let mut sched = vec![
seed_st(8, [0.62, 0.5, 0.5], [0.08, 0.4, 0.12], 1, 2),
seed_st(2, [0.72, 0.5, 0.86], [0.06, 0.1, 0.05], 2, 3),
seed_st(2, [0.72, 0.5, 0.7], [0.06, 0.1, 0.05], 3, 4),
seed_st(if pred { 1 } else { 5 }, [0.45, 0.5, 0.3], [0.08, 0.25, 0.06], 4, 5),
seed_st(4, [0.4, 0.5, 0.12], [0.06, 0.32, 0.05], 5, 6),
mk("cell_cycle_clock", json!({"k": g_float(0.01, 0.0, 0.5), "a": 1.97})),
mk("proliferate", json!({"prob": g_float(0.95, 0.0, 1.0), "jitter": g_float(0.03, 0.0, 0.2), "max_cells": g_int(100, 20, 160)})),
mk("cell_cycle_clock", json!({"k": g_float(0.06, 0.0, 0.5), "a": 1.97})),
mk("proliferate", json!({"prob": g_float(0.95, 0.0, 1.0), "jitter": g_float(0.03, 0.0, 0.2), "max_cells": g_int(100, 20, 160)})),
mk("mosaic", json!({"radius": g_float(0.06, 0.0, 0.25), "steps": 3, "rate": 1})),
mk("express", json!({
"K": 3, "decay": 1, "dt": 1,
"morphogens": [
{"field": "y-0.5", "weights": [g_float(8.0, 1.0, 16.0), 0, 0]},
{"field": "z-0.5", "weights": [0, g_float(6.0, 1.0, 16.0), 0]},
{"field": "x-0.5", "weights": [0, 0, g_float(8.0, 1.0, 16.0)]}
]
})),
mk("differentiate", json!({"types": [
{"condition": "region==1", "type_id": 2, "sign": 1, "shift_v": g_int(3, 1, 8), "threshold": g_int(1024, 200, 2047)},
{"condition": "region==2", "type_id": 3, "sign": 1, "shift_v": g_int(4, 1, 8)},
{"condition": "region==3", "type_id": 4, "sign": -1, "shift_v": 3},
{"condition": "region==4", "type_id": 5, "sign": 1, "shift_v": 2, "threshold": g_int(1024, 200, 2047)},
{"condition": r_da, "type_id": 7, "sign": 1, "shift_v": g_int(4, 1, 8)},
{"condition": r_bad, "type_id": 4, "sign": -1, "shift_v": 3},
{"condition": r_dayrel, "type_id": 4, "sign": -1, "shift_v": 3},
{"condition": r_night, "type_id": 6, "sign": 1, "shift_v": 3},
{"condition": "role==2 && io==4", "threshold": g_int(1024, 200, 2047), "shift_v": g_int(if pred { 5 } else { 2 }, 1, 8)}
]})),
mk("set_transmitters", json!({"rules": [
{"condition": "role>=0 && sign>0", "transmitters": ["glu"]},
{"condition": "sign<0", "transmitters": ["gaba"]},
{"condition": "type==7", "transmitters": ["da"]}
]})),
mk("grow_axons", json!({"projections": proj, "conduction_velocity": g_float(0.2, 0.02, 1.0), "max_delay": 31})),
];
if !pred {
sched.push(mk("random_projection", json!({"sources": "role==1 && io>=23 && io<=25", "targets": r_kc, "fan_in": 1, "weight": g_float(250.0, 0.0, 900.0), "delay": 1})));
sched.push(mk("random_projection", json!({"sources": format!("(role==1 && io==28) || ({})", r_night), "targets": r_kc, "fan_in": 1, "weight": g_float(250.0, 0.0, 900.0), "delay": 1})));
if with_babbling {
sched.push(mk("motor_babbling", json!({
"trials": g_int(10, 0, 40), "steps": 75, "twitch": g_float(150.0, 0.0, 400.0),
"twitch_prob": g_float(0.1, 0.0, 1.0), "near": 30, "far": 120,
"obstacle": g_float(0.3, 0.0, 1.0), "eta": g_float(0.05, 0.0, 0.5),
"shaping": g_float(3000.0, 0.0, 20000.0)
})));
}
}
let mut g = Genome {
body: BodyGene { hue, sex: 0, diet: if pred { "pred".into() } else { "forager".into() }, eta: 0.3, ..BodyGene::default() },
dev: DevProgram { fields: std::collections::BTreeMap::new(), schedule: sched },
dist_cache: None,
};
g.rebuild_cache();
g
}
/// The founders of a new world: the same JSON as `founders.json` of the HTML game (BUILTIN_FOUNDERS).
pub fn default_founders() -> FoundersFile {
let mut ff: FoundersFile = serde_json::from_str(include_str!("../assets/founders.json")).expect("assets/founders.json");
for l in &mut ff.lineages {
if let Some(g) = &mut l.genome { g.rebuild_cache(); }
if let Some(gs) = &mut l.genomes { for g in gs { g.rebuild_cache(); } }
}
ff
}
/// The designed developmental programs before any evolution (the "designed program" templates of the game).
pub fn designed_founders() -> FoundersFile {
FoundersFile {
world: None,
lineages: vec![
FounderLineage { name: "Grown foragers".into(), count: 16, genome: Some(gradient_genome(false, 138.0, false)), genomes: None },
FounderLineage { name: "Grown learners".into(), count: 12, genome: Some(gradient_genome(false, 140.0, true)), genomes: None },
FounderLineage { name: "Grown stalkers".into(), count: 6, genome: Some(gradient_genome(true, 15.0, false)), genomes: None },
],
}
}
/// Extracts `const BUILTIN_FOUNDERS = {...};` directly from `Whisker Orchard.html` if provided.
pub fn extract_founders_from_html(html: &str) -> Result<FoundersFile, String> {
let marker = "const BUILTIN_FOUNDERS = ";
let start = html.find(marker).ok_or("BUILTIN_FOUNDERS not found in HTML")? + marker.len();
let rest = &html[start..];
let mut depth = 0i32;
let mut in_str = false;
let mut esc = false;
let mut end = None;
for (idx, ch) in rest.char_indices() {
if in_str {
if esc { esc = false; }
else if ch == '\\' { esc = true; }
else if ch == '"' { in_str = false; }
continue;
}
match ch {
'"' => in_str = true,
'{' => depth += 1,
'}' => {
depth -= 1;
if depth == 0 {
end = Some(idx + 1);
break;
}
}
_ => {}
}
}
let json_str = &rest[..end.ok_or("Unterminated BUILTIN_FOUNDERS JSON")?];
let mut ff: FoundersFile = serde_json::from_str(json_str).map_err(|e| e.to_string())?;
for l in &mut ff.lineages {
if let Some(g) = &mut l.genome { g.rebuild_cache(); }
if let Some(gs) = &mut l.genomes {
for g in gs { g.rebuild_cache(); }
}
}
Ok(ff)
}
