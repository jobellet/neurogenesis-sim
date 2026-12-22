use crate::jsmath::JsMath;
use crate::expr::{compile_expr, Expr};
use crate::params::RECEPTORS;
use std::collections::HashMap;
use std::sync::Arc;
#[derive(Clone, Debug)]
pub struct SecretedCue {
pub pts: Vec<[f64; 3]>,
pub amount: f64,
pub length: f64,
pub cut: f64,
}
impl SecretedCue {
#[inline]
pub fn eval(&self, x: f64, y: f64, z: f64) -> f64 {
let mut s = 0.0;
for q in &self.pts {
let r = crate::jsmath::hypot(&[x - q[0], y - q[1], z - q[2]]);
if r < self.cut {
s += self.amount * (-r / self.length).jexp();
}
}
s
}
}
#[derive(Clone, Debug)]
pub enum FieldDef {
Analytic(Arc<Expr>),
Cue(SecretedCue),
}
impl FieldDef {
#[inline]
pub fn eval(&self, x: f64, y: f64, z: f64) -> f64 {
match self {
FieldDef::Analytic(e) => e.eval_xyz(x, y, z),
FieldDef::Cue(c) => c.eval(x, y, z),
}
}
pub fn gradient(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
let h = 1e-3;
[
(self.eval(x + h, y, z) - self.eval(x - h, y, z)) / (2.0 * h),
(self.eval(x, y + h, z) - self.eval(x, y - h, z)) / (2.0 * h),
(self.eval(x, y, z + h) - self.eval(x, y, z - h)) / (2.0 * h),
]
}
}
#[derive(Clone, Debug, Default)]
pub struct Synapses {
pub pre: Vec<usize>,
pub post: Vec<usize>,
pub w: Vec<i16>,
pub d: Vec<u8>,
pub plastic: Vec<u8>,
pub rc: Vec<i8>,
pub node: Vec<i32>,
/// batch rq4 (2026-12-19): 1 = the synapse targets the postsynaptic cell's apical (tuft) compartment
#[allow(dead_code)]
pub ap: Vec<u8>,
}
#[derive(Clone, Debug, Default)]
pub struct ArborNodes {
pub x: Vec<f64>,
pub y: Vec<f64>,
pub z: Vec<f64>,
pub parent: Vec<i32>,
pub cell: Vec<usize>,
pub comp: Vec<u8>,
pub path: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct Tissue {
pub n: usize,
pub k_expr: usize,
pub names: Vec<String>,
pub x: Vec<f64>,
pub y: Vec<f64>,
pub z: Vec<f64>,
pub typ: Vec<i32>,
pub region: Vec<i32>,
pub role: Vec<u8>,
pub io: Vec<i32>,
pub sign: Vec<i8>,
pub thr: Vec<i16>,
pub sv: Vec<u8>,
pub ss: Vec<u8>,
pub refr: Vec<u8>,
pub mode: Vec<u8>,
pub hz: Vec<f64>,
pub bp: Vec<u16>,
pub bd: Vec<u16>,
pub gen: Vec<i32>,
pub cyc: Vec<u8>,
pub birth: Vec<f64>,
pub btime: Vec<f64>,
pub parent: Vec<i32>,
pub clone: Vec<usize>,
pub alive: Vec<u8>,
pub tx: Vec<u8>,
pub ecl: Vec<f64>,
pub budget: Vec<i32>,
pub rest: Vec<f64>,
pub bw: Vec<f64>,
pub nm: Vec<String>,
pub ib: Vec<i16>,
pub ad_i: Vec<i16>,
pub ad_s: Vec<u8>,
pub thr_t: Vec<f64>,
/// batch rq4 (2026-12-19): sign of the reward signal in this cell's input learning: +1 (D1-like, default), -1 (D2-like:
/// a negative signal strengthens active inputs, a positive one weakens them)
pub dsg: Vec<i8>,
/// batch rq4 (2026-12-19): release probability U of short-term depression at this cell's input synapses (0 = none)
pub stdu: Vec<f32>,
/// batch rq4 (2026-12-19): learning compartment of this cell's plastic input synapses (mushroom-body-like compartments):
/// eligibility window (s; 0 = the world's eligTau), learning-rate multiplier, ingestion gate (1: eligibility only while the
/// eat command is on, an efference copy of eating), relaxation towards the birth weight (s; 0 = the world's plastTau)
pub cmp_tau: Vec<f32>,
pub cmp_eta: Vec<f32>,
pub cmp_gate: Vec<u8>,
pub cmp_relax: Vec<f32>,
/// 1: the input synapses of this cell may also potentiate under ltdOnly (bidirectional compartment)
pub cmp_bidir: Vec<u8>,
/// habituation rate of this cell's plastic inputs (dopamine-independent depression by presynaptic activity; 0 = none) and
/// novelty readout flag (the mean rate of flagged cells is the novelty signal for cmp_gate 2)
pub cmp_hab: Vec<f32>,
pub cmp_nov: Vec<u8>,
/// surprise-readout flag: the mean rate of flagged cells drives active forgetting (octopamine / noradrenaline-like reset)
pub cmp_surp: Vec<u8>,
/// batch rq4 (2026-12-19): two-compartment cell (L5-pyramidal-like BAC firing in integer LIF): apical plateau threshold
/// (0 = no apical compartment), apical leak shift, forward coupling shift (soma gets apical >> shift), back-propagation
/// window (ticks after a somatic spike during which the plateau threshold applies), plateau (burst) length (ticks) and
/// burst drive (added to the soma's synaptic current each burst tick)
pub ap_thr: Vec<i32>,
pub ap_leak: Vec<u8>,
pub ap_cpl: Vec<u8>,
pub ap_win: Vec<u8>,
pub ap_len: Vec<u8>,
pub ap_drive: Vec<i32>,
/// batch rq4 (2026-12-19): slow NMDA-like integration: gain (0 = off; current = gain x pool >> 8), pool decay shift
/// (per tick), and the membrane level above which the Mg2+ unblock boosts the current by 1.5x
pub nmda_g: Vec<i32>,
pub nmda_k: Vec<u8>,
pub nmda_vmg: Vec<i32>,
/// batch rq5 (2026-12-20): 1 = this cell's plastic input synapses from other internal cells learn by the unsupervised
/// Hebbian (trace x current) rule instead of the dopamine rule; when no cell is flagged, all internal synapses follow eta_hebb as before
pub cmp_hebb: Vec<u8>,
pub expr: Vec<Vec<f64>>,
pub rec: Vec<[f64; RECEPTORS.len()]>,
pub syn: Synapses,
pub nodes: ArborNodes,
pub fields: HashMap<String, FieldDef>,
pub stage: f64,
pub expand_n: Option<usize>,
pub comp_init: bool,
pub last_a: Option<Vec<Vec<f64>>>,
pub last_b: Option<Vec<Vec<f64>>>,
/// the genome's da_space gene, if any (batch da1): compile_net uses it instead of the world's daSpace
pub da_space: Option<f64>,
/// the genome's da2 genes, if any: receptor gains and the dopamine-cell cut-off read by conditions as `da_cut`
pub da_rec_out: Option<f64>,
pub da_rec_hid: Option<f64>,
pub da_cut: Option<f64>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct BrainStats {
pub integ: usize,
pub indir: f64,
pub recur: usize,
}
#[derive(Default)]
pub struct CellInit {
pub x: f64,
pub y: f64,
pub z: f64,
pub typ: i32,
pub region: i32,
pub role: u8,
pub io: i32,
pub sign: i8,
pub thr: i16,
pub sv: u8,
pub ss: u8,
pub refr: u8,
pub mode: u8,
pub hz: f64,
pub bp: u16,
pub bd: u16,
pub gen: i32,
pub cyc: u8,
pub parent: i32,
pub clone: Option<usize>,
pub tx: u8,
pub budget: i32,
pub bw: f64,
pub nm: String,
pub expr: Option<Vec<f64>>,
pub rec: Option<[f64; RECEPTORS.len()]>,
}
impl CellInit {
pub fn default_cell() -> Self {
Self {
x: 0.5, y: 0.5, z: 0.5,
typ: 0, region: 0, role: 0, io: -1, sign: 1,
thr: 1024, sv: 5, ss: 4, refr: 2, mode: 0, hz: 0.0,
bp: 200, bd: 24, gen: 0, cyc: 1, parent: -1, clone: None,
tx: 0, budget: 0, bw: 1.0, nm: String::new(), expr: None, rec: None,
}
}
}
#[inline]
pub fn clip_w(w: f64) -> i16 {
w.round().clamp(-2047.0, 2047.0) as i16
}
#[inline]
pub fn clip01(v: f64) -> f64 {
v.clamp(0.0, 1.0)
}
#[inline]
pub fn sigm(x: f64) -> f64 {
1.0 / (1.0 + (-x).jexp())
}
#[inline]
pub fn norm3(v: [f64; 3]) -> [f64; 3] {
let l = crate::jsmath::hypot(&[v[0], v[1], v[2]]);
if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 0.0] }
}
#[inline]
pub fn to_delay(d: f64, v: f64, max_d: u8) -> u8 {
((d / v.max(1e-6)).round() as i32).clamp(1, max_d.min(31) as i32) as u8
}
impl Tissue {
pub fn new() -> Self {
Self {
n: 0, k_expr: 0, names: Vec::new(),
x: Vec::new(), y: Vec::new(), z: Vec::new(),
typ: Vec::new(), region: Vec::new(), role: Vec::new(), io: Vec::new(),
sign: Vec::new(), thr: Vec::new(), sv: Vec::new(), ss: Vec::new(),
refr: Vec::new(), mode: Vec::new(), hz: Vec::new(), bp: Vec::new(),
bd: Vec::new(), gen: Vec::new(), cyc: Vec::new(), birth: Vec::new(),
btime: Vec::new(), parent: Vec::new(), clone: Vec::new(), alive: Vec::new(),
tx: Vec::new(), ecl: Vec::new(), budget: Vec::new(), rest: Vec::new(),
bw: Vec::new(), nm: Vec::new(), ib: Vec::new(), ad_i: Vec::new(),
ad_s: Vec::new(), thr_t: Vec::new(), dsg: Vec::new(), stdu: Vec::new(), cmp_tau: Vec::new(), cmp_eta: Vec::new(), cmp_gate: Vec::new(), cmp_relax: Vec::new(), cmp_bidir: Vec::new(), cmp_hab: Vec::new(), cmp_nov: Vec::new(), cmp_surp: Vec::new(), ap_thr: Vec::new(), ap_leak: Vec::new(), ap_cpl: Vec::new(), ap_win: Vec::new(), ap_len: Vec::new(), ap_drive: Vec::new(), nmda_g: Vec::new(), nmda_k: Vec::new(), nmda_vmg: Vec::new(), cmp_hebb: Vec::new(),
expr: Vec::new(), rec: Vec::new(),
syn: Synapses::default(), nodes: ArborNodes::default(),
fields: HashMap::new(), stage: 0.0, expand_n: None, comp_init: false,
last_a: None, last_b: None, da_space: None, da_rec_out: None, da_rec_hid: None, da_cut: None,
}
}
pub fn set_k(&mut self, k: usize) {
let k = k.min(16);
self.k_expr = k;
for e in &mut self.expr {
e.resize(k, 0.0);
}
}
pub fn add_cell(&mut self, c: CellInit) -> usize {
let i = self.n;
self.n += 1;
self.x.push(c.x); self.y.push(c.y); self.z.push(c.z);
self.typ.push(c.typ); self.region.push(c.region); self.role.push(c.role);
self.io.push(c.io); self.sign.push(c.sign); self.thr.push(c.thr);
self.sv.push(c.sv); self.ss.push(c.ss); self.refr.push(c.refr);
self.mode.push(c.mode); self.hz.push(c.hz); self.bp.push(c.bp); self.bd.push(c.bd);
self.gen.push(c.gen); self.cyc.push(c.cyc); self.birth.push(self.stage);
self.btime.push(0.0); self.parent.push(c.parent); self.clone.push(c.clone.unwrap_or(i));
self.alive.push(1); self.tx.push(c.tx); self.ecl.push(-75.0);
self.budget.push(c.budget); self.rest.push(0.0); self.bw.push(c.bw);
self.nm.push(c.nm); self.ib.push(0); self.ad_i.push(0); self.ad_s.push(6);
self.thr_t.push(0.0);
self.dsg.push(1);
self.stdu.push(0.0);
self.cmp_tau.push(0.0); self.cmp_eta.push(1.0); self.cmp_gate.push(0); self.cmp_relax.push(0.0); self.cmp_bidir.push(0); self.cmp_hab.push(0.0); self.cmp_nov.push(0); self.cmp_surp.push(0); self.ap_thr.push(0); self.ap_leak.push(4); self.ap_cpl.push(6); self.ap_win.push(6); self.ap_len.push(9); self.ap_drive.push(0); self.nmda_g.push(0); self.nmda_k.push(6); self.nmda_vmg.push(0); self.cmp_hebb.push(0);
let mut e = c.expr.unwrap_or_else(|| vec![0.0; self.k_expr]);
e.resize(self.k_expr, 0.0);
self.expr.push(e);
self.rec.push(c.rec.unwrap_or([0.0; RECEPTORS.len()]));
i
}
#[inline]
pub fn add_syn(&mut self, pre: usize, post: usize, w: i16, d: u8, plastic: u8, rc: i8, node: i32) {
self.syn.pre.push(pre);
self.syn.post.push(post);
self.syn.w.push(w);
self.syn.d.push(d);
self.syn.plastic.push(plastic);
self.syn.rc.push(rc);
self.syn.node.push(node);
self.syn.ap.push(0);
}
pub fn keep_syn<F: FnMut(usize) -> bool>(&mut self, mut keep: F) {
let len = self.syn.pre.len();
let mut o = Synapses::default();
for k in 0..len {
if keep(k) {
o.pre.push(self.syn.pre[k]);
o.post.push(self.syn.post[k]);
o.w.push(self.syn.w[k]);
o.d.push(self.syn.d[k]);
o.plastic.push(self.syn.plastic[k]);
o.rc.push(self.syn.rc[k]);
o.node.push(self.syn.node[k]);
o.ap.push(self.syn.ap.get(k).copied().unwrap_or(0));
}
}
self.syn = o;
}
pub fn compact(&mut self) {
if self.alive.iter().all(|&a| a != 0) {
return;
}
let mut map = vec![-1i32; self.n];
let mut m = 0usize;
for i in 0..self.n {
if self.alive[i] != 0 {
map[i] = m as i32;
m += 1;
}
}
macro_rules! filt {
($v:expr) => {{
let mut nv = Vec::with_capacity(m);
for (i, item) in $v.drain(..).enumerate() {
if map[i] >= 0 { nv.push(item); }
}
$v = nv;
}};
}
filt!(self.x); filt!(self.y); filt!(self.z); filt!(self.typ); filt!(self.region);
filt!(self.role); filt!(self.io); filt!(self.sign); filt!(self.thr); filt!(self.sv);
filt!(self.ss); filt!(self.refr); filt!(self.mode); filt!(self.hz); filt!(self.bp);
filt!(self.bd); filt!(self.gen); filt!(self.cyc); filt!(self.birth); filt!(self.btime);
filt!(self.parent); filt!(self.clone); filt!(self.alive); filt!(self.tx); filt!(self.ecl);
filt!(self.budget); filt!(self.rest); filt!(self.bw); filt!(self.nm); filt!(self.ib);
filt!(self.ad_i); filt!(self.ad_s); filt!(self.thr_t); filt!(self.dsg); filt!(self.stdu); filt!(self.cmp_tau); filt!(self.cmp_eta); filt!(self.cmp_gate); filt!(self.cmp_relax); filt!(self.cmp_bidir); filt!(self.cmp_hab); filt!(self.cmp_nov); filt!(self.cmp_surp); filt!(self.ap_thr); filt!(self.ap_leak); filt!(self.ap_cpl); filt!(self.ap_win); filt!(self.ap_len); filt!(self.ap_drive); filt!(self.nmda_g); filt!(self.nmda_k); filt!(self.nmda_vmg); filt!(self.cmp_hebb); filt!(self.expr); filt!(self.rec);
for p in &mut self.parent {
*p = if *p >= 0 { map[*p as usize] } else { -1 };
}
self.n = m;
// Compact synapses
let old_syn = std::mem::take(&mut self.syn);
for k in 0..old_syn.pre.len() {
let a = map[old_syn.pre[k]];
let b = map[old_syn.post[k]];
if a >= 0 && b >= 0 {
self.syn.pre.push(a as usize);
self.syn.post.push(b as usize);
self.syn.w.push(old_syn.w[k]);
self.syn.d.push(old_syn.d[k]);
self.syn.plastic.push(old_syn.plastic[k]);
self.syn.rc.push(old_syn.rc[k]);
self.syn.node.push(old_syn.node[k]);
}
}
// Compact arbor nodes
if !self.nodes.x.is_empty() {
let old_nd = std::mem::take(&mut self.nodes);
let mut nmap = vec![-1i32; old_nd.x.len()];
let mut q = 0i32;
for i in 0..old_nd.x.len() {
let c = map[old_nd.cell[i]];
if c >= 0 {
nmap[i] = q;
q += 1;
self.nodes.x.push(old_nd.x[i]);
self.nodes.y.push(old_nd.y[i]);
self.nodes.z.push(old_nd.z[i]);
self.nodes.parent.push(old_nd.parent[i]);
self.nodes.cell.push(c as usize);
self.nodes.comp.push(old_nd.comp[i]);
self.nodes.path.push(old_nd.path[i]);
}
}
for p in &mut self.nodes.parent {
*p = if *p >= 0 { nmap[*p as usize] } else { -1 };
}
for nn in &mut self.syn.node {
*nn = if *nn >= 0 { nmap[*nn as usize] } else { -1 };
}
}
}
#[inline]
pub fn dist3(&self, i: usize, j: usize) -> f64 {
crate::jsmath::hypot(&[self.x[i] - self.x[j], self.y[i] - self.y[j], self.z[i] - self.z[j]])
}
pub fn field_def(&mut self, name: &str) -> Option<FieldDef> {
let s = name.trim();
if s.is_empty() {
return None;
}
if let Some(f) = self.fields.get(s) {
return Some(f.clone());
}
if let Ok(Some(expr)) = compile_expr(s) {
let fd = FieldDef::Analytic(expr);
self.fields.insert(s.to_string(), fd.clone());
return Some(fd);
}
None
}
pub fn select(&self, cond: &str) -> Vec<usize> {
let f = match compile_expr(cond) {
Ok(x) => x,
Err(_) => return Vec::new(),
};
let (in_deg, out_deg) = if f.as_ref().map(|e| e.needs_deg).unwrap_or(false) {
let mut ind = vec![0i32; self.n];
let mut outd = vec![0i32; self.n];
for k in 0..self.syn.pre.len() {
outd[self.syn.pre[k]] += 1;
ind[self.syn.post[k]] += 1;
}
(Some(ind), Some(outd))
} else {
(None, None)
};
let mut out = Vec::new();
for i in 0..self.n {
if self.alive[i] == 0 {
continue;
}
match &f {
None => {
if self.role[i] == 0 {
out.push(i);
}
}
Some(expr) => {
if expr.eval_cell(self, i, in_deg.as_deref(), out_deg.as_deref()) != 0.0 {
out.push(i);
}
}
}
}
out
}
pub fn neighbour_lists(&self, r: f64, idx: &[usize]) -> HashMap<usize, Vec<usize>> {
let cs = r.max(1e-3);
let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
for &i in idx {
let k = (
(self.x[i] / cs).floor() as i32,
(self.y[i] / cs).floor() as i32,
(self.z[i] / cs).floor() as i32,
);
grid.entry(k).or_default().push(i);
}
let r2 = r * r;
let mut out = HashMap::with_capacity(idx.len());
for &i in idx {
let a = (self.x[i] / cs).floor() as i32;
let b = (self.y[i] / cs).floor() as i32;
let c = (self.z[i] / cs).floor() as i32;
let mut list = Vec::new();
for da in -1..=1 {
for db in -1..=1 {
for dc in -1..=1 {
if let Some(cell) = grid.get(&(a + da, b + db, c + dc)) {
for &j in cell {
if j == i { continue; }
let dx = self.x[j] - self.x[i];
let dy = self.y[j] - self.y[i];
let dz = self.z[j] - self.z[i];
if dx * dx + dy * dy + dz * dz < r2 {
list.push(j);
}
}
}
}
}
}
out.insert(i, list);
}
out
}
pub fn repel(&mut self, idx: &[usize], r: f64, rate: f64) {
let nb = self.neighbour_lists(r, idx);
for &i in idx {
if let Some(list) = nb.get(&i) {
for &j in list {
if j < i { continue; }
let dd = self.dist3(i, j).max(1e-6);
let o = (r - dd) * 0.5 * rate;
let ux = (self.x[j] - self.x[i]) / dd;
let uy = (self.y[j] - self.y[i]) / dd;
let uz = (self.z[j] - self.z[i]) / dd;
self.x[i] = clip01(self.x[i] - ux * o);
self.y[i] = clip01(self.y[i] - uy * o);
self.z[i] = clip01(self.z[i] - uz * o);
self.x[j] = clip01(self.x[j] + ux * o);
self.y[j] = clip01(self.y[j] + uy * o);
self.z[j] = clip01(self.z[j] + uz * o);
}
}
}
}
pub fn brain_stats(&self) -> BrainStats {
let n = self.n;
let mut out_adj = vec![Vec::<usize>::new(); n];
let mut in_adj = vec![Vec::<usize>::new(); n];
for k in 0..self.syn.pre.len() {
if self.syn.w[k] != 0 {
out_adj[self.syn.pre[k]].push(self.syn.post[k]);
in_adj[self.syn.post[k]].push(self.syn.pre[k]);
}
}
let reach = |starts: &[usize], adj: &[Vec<usize>]| -> Vec<u8> {
let mut seen = vec![0u8; n];
let mut st: Vec<usize> = starts.to_vec();
for &i in &st { seen[i] = 1; }
while let Some(i) = st.pop() {
for &j in &adj[i] {
if seen[j] == 0 {
seen[j] = 1;
st.push(j);
}
}
}
seen
};
let mut s_cells = Vec::new();
let mut m_cells = Vec::new();
for i in 0..n {
if self.role[i] == 1 { s_cells.push(i); }
else if self.role[i] == 2 { m_cells.push(i); }
}
let f = reach(&s_cells, &out_adj);
let b = reach(&m_cells, &in_adj);
let mut integ = 0usize;
let mut on_path = vec![0u8; n];
for i in 0..n {
if self.role[i] == 0 && f[i] != 0 && b[i] != 0 {
integ += 1;
on_path[i] = 1;
}
}
let mut tot = 0.0f64;
let mut ind = 0.0f64;
for k in 0..self.syn.pre.len() {
let post = self.syn.post[k];
if self.role[post] == 2 {
let w = (self.syn.w[k] as f64).abs();
tot += w;
let pre = self.syn.pre[k];
if self.role[pre] != 1 && on_path[pre] != 0 {
ind += w;
}
}
}
let mut recur = 0usize;
let mut seen = vec![0u8; n];
let mut st = Vec::new();
for i in 0..n {
if on_path[i] == 0 { continue; }
seen.fill(0);
st.clear();
st.extend_from_slice(&out_adj[i]);
let mut hit = false;
while let Some(j) = st.pop() {
if j == i { hit = true; break; }
if seen[j] != 0 || on_path[j] == 0 { continue; }
seen[j] = 1;
st.extend_from_slice(&out_adj[j]);
}
if hit { recur += 1; }
}
BrainStats { integ, indir: if tot > 0.0 { ind / tot } else { 0.0 }, recur }
}
}
