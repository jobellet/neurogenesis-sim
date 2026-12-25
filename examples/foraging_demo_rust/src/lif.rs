use crate::genome::BodyGene;
use crate::jsmath::JsMath;
use crate::params::{Params, NIN, NOUT};
use crate::rng::Stream;
use crate::tissue::{clip_w, Tissue};

#[derive(Clone, Copy, Debug, Default)]
pub struct PlasticityCfg {
    pub eta: f64,
    pub eta_slow: f64,
    pub eta_hebb: f64,
    pub wm_tau: f64,
    pub wm_gain: f64,
}
impl PlasticityCfg {
    #[inline]
    pub fn eta_only(eta: f64) -> Self {
        Self { eta, ..Self::default() }
    }
    #[inline]
    pub fn from_body(b: &BodyGene) -> Self {
        Self { eta: b.eta, eta_slow: b.eta_slow, eta_hebb: b.eta_hebb, wm_tau: b.wm_tau, wm_gain: b.wm_gain }
    }
}
#[inline]
pub fn poisson_threshold(hz: f64) -> u32 {
let v = (hz.max(0.0) / 1000.0) * 4294967296.0;
if v >= 4294967295.0 { u32::MAX } else { v.floor() as u32 }
}
#[derive(Clone, Debug)]
pub struct Net {
pub n: usize,
pub e: usize,
pub thr: Vec<i16>,
pub sv: Vec<u8>,
pub ss: Vec<u8>,
pub refr: Vec<u8>,
pub mode: Vec<u8>,
pub pth: Vec<u32>,
pub bp: Vec<u16>,
pub bd: Vec<u16>,
pub in_idx: [i32; NIN],
pub out_idx: [i32; NOUT],
pub n_dev: usize,
pub ib: Vec<i16>,
pub ad_i: Vec<i16>,
pub ad_s: Vec<u8>,
pub tgt: Vec<f32>,
pub use_ib: bool,
pub use_ad: bool,
pub row_ptr: Vec<usize>,
pub col: Vec<usize>,
pub w: Vec<i16>,
pub d: Vec<u8>,
pub pre: Vec<usize>,
pub tis: Vec<usize>,
pub plastic: Vec<usize>,
pub wf: Vec<f32>,
pub w0: Vec<f32>,
pub da: Vec<usize>,
pub da_near: Vec<f32>,
/// batch rq4: per neuron, the sign of the reward signal in the learning of its input synapses (tissue dsg; -1 = D2-like)
pub dsg: Vec<f32>,
/// batch rq4: per synapse, the release probability of short-term depression (postsynaptic cell's stdu; 0 = none),
/// the recovery time constant (ticks) and the drive gain
pub std_u: Vec<f32>,
pub use_std: bool,
/// batch rq4: per cell learning compartment (tissue cmp_*); use_cmp when any cell differs from the default
pub cmp_tau: Vec<f32>,
pub cmp_eta: Vec<f32>,
pub cmp_gate: Vec<u8>,
pub cmp_relax: Vec<f32>,
pub use_cmp: bool,
pub cmp_bidir: Vec<u8>,
pub cmp_hab: Vec<f32>,
pub nov_cells: Vec<usize>,
pub surp_cells: Vec<usize>,
/// batch rq4: two-compartment cells (BAC firing): per synapse apical flag, the apical cells and their parameters
pub syn_ap: Vec<u8>,
pub use_ap: bool,
pub ap_cells: Vec<usize>,
pub ap_thr: Vec<i32>,
pub ap_leak: Vec<u8>,
pub ap_cpl: Vec<u8>,
pub ap_win: Vec<u8>,
pub ap_len: Vec<u8>,
pub ap_drive: Vec<i32>,
/// batch rq4: slow NMDA-like integration cells
pub use_nmda: bool,
pub nmda_cells: Vec<usize>,
pub nmda_g: Vec<i32>,
pub nmda_k: Vec<u8>,
pub nmda_vmg: Vec<i32>,
pub std_tau: f32,
pub std_gain: f32,
/// receptor gain per cell (batch da2); empty when the genome has no gain gene (then near = da_near, as before)
pub da_gain: Vec<f32>,
pub hid: Vec<usize>,
pub ach: Vec<usize>,
pub ht: Vec<usize>,
pub inh_syn: Vec<usize>,
pub thr_f: Vec<f32>,
pub elig: Vec<f32>,
pub elig_a: Vec<f32>,
pub elig_b: Vec<f32>,
pub elig_c: Vec<f32>,
pub elig_d: Vec<f32>,
pub hebb_syn: Vec<usize>,
pub is_hebb_q: Vec<u8>,
pub hid_syn: Vec<usize>,
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct NetState {
pub v: Vec<i16>,
pub isyn: Vec<i32>,
pub bits: Vec<u32>,
pub refc: Vec<u8>,
pub ph: Vec<u16>,
pub spk: Vec<u8>,
pub cnt: Vec<u16>,
pub prev: Vec<u16>,
pub ad: Vec<i32>,
pub avg: Vec<f32>,
pub rng: u32,
#[serde(default)]
pub tr_hebb: Vec<f32>,
#[serde(default)]
pub avg_slow: Vec<f32>,
#[serde(default)]
pub islow: Vec<f32>,
#[serde(default)]
pub slow_in: Vec<i32>,
#[serde(default)]
pub wm_drive: Vec<f32>,
#[serde(default)]
pub use_slow: bool,
/// batch rq4: short-term depression state per synapse (available resources x, tick of the last update) and the tick count
#[serde(default)]
pub std_x: Vec<f32>,
#[serde(default)]
pub std_t: Vec<u32>,
#[serde(default)]
pub tick: u32,
/// batch rq4: slow surprise trace (active forgetting)
#[serde(default)]
pub surp_tr: f32,
/// batch rq4: apical compartment potential, tick of the last somatic spike, plateau ticks left, plateau count
#[serde(default)]
pub ap_v: Vec<i32>,
#[serde(default)]
pub last_spk: Vec<u32>,
#[serde(default)]
pub ap_left: Vec<u8>,
#[serde(default)]
pub ap_count: Vec<u32>,
/// batch rq4: NMDA-like slow pool and this tick's excitatory input to it
#[serde(default)]
pub nmda_s: Vec<i32>,
#[serde(default)]
pub nmda_in: Vec<i32>,
}
pub fn compile_net(t: &Tissue, p: &Params) -> Net {
let n = t.n;
let mut thr = vec![0i16; n];
let mut sv = vec![0u8; n];
let mut ss = vec![0u8; n];
let mut refr = vec![0u8; n];
let mut mode = vec![0u8; n];
let mut pth = vec![0u32; n];
let mut bp = vec![1u16; n];
let mut bd = vec![0u16; n];
let mut in_idx = [-1i32; NIN];
let mut out_idx = [-1i32; NOUT];
let mut n_dev = 0usize;
let mut ib = vec![0i16; n];
let mut ad_i = vec![0i16; n];
let mut ad_s = vec![6u8; n];
let mut tgt = vec![0.0f32; n];
let mut use_ib = false;
let mut use_ad = false;
for i in 0..n {
thr[i] = t.thr[i].clamp(1, 2047);
sv[i] = t.sv[i].min(15);
ss[i] = t.ss[i].min(15);
refr[i] = t.refr[i];
mode[i] = t.mode[i].min(2);
pth[i] = poisson_threshold(t.hz[i]);
bp[i] = t.bp[i].max(1);
bd[i] = t.bd[i];
ib[i] = t.ib[i].clamp(-200, 400);
ad_i[i] = t.ad_i[i].clamp(0, 500);
ad_s[i] = t.ad_s[i].clamp(1, 12);
tgt[i] = (t.thr_t[i] / 1000.0) as f32;
if ib[i] != 0 { use_ib = true; }
if ad_i[i] != 0 { use_ad = true; }
if t.role[i] == 1 && t.io[i] >= 0 && (t.io[i] as usize) < NIN {
in_idx[t.io[i] as usize] = i as i32;
mode[i] = 1;
} else if t.role[i] == 2 && t.io[i] >= 0 && (t.io[i] as usize) < NOUT {
out_idx[t.io[i] as usize] = i as i32;
} else {
n_dev += 1;
}
}
let s = &t.syn;
let mut order = Vec::with_capacity(s.pre.len());
for k in 0..s.pre.len() {
if s.w[k] != 0 && s.pre[k] < n && s.post[k] < n {
order.push(k);
}
}
let e = order.len();
let mut row_ptr = vec![0usize; n + 1];
for &k in &order {
row_ptr[s.pre[k] + 1] += 1;
}
for i in 0..n {
row_ptr[i + 1] += row_ptr[i];
}
let mut fill = row_ptr[..n].to_vec();
let mut col = vec![0usize; e];
let mut w = vec![0i16; e];
let mut d = vec![1u8; e];
let mut pre = vec![0usize; e];
let mut tis = vec![0usize; e];
let mut plastic = Vec::new();
for &k in &order {
let j = fill[s.pre[k]];
fill[s.pre[k]] += 1;
col[j] = s.post[k];
w[j] = clip_w(s.w[k] as f64);
d[j] = s.d[k].clamp(1, 31);
pre[j] = s.pre[k];
tis[j] = k;
if s.plastic[k] != 0 {
plastic.push(j);
}
}
let wf: Vec<f32> = w.iter().map(|&x| x as f32).collect();
let w0 = wf.clone();
let mut da = Vec::new();
let mut hid = Vec::new();
let mut ach = Vec::new();
let mut ht = Vec::new();
for i in 0..n {
if t.role[i] == 0 {
hid.push(i);
if ((t.tx[i] >> 2) & 1) != 0 { da.push(i); }
if ((t.tx[i] >> 3) & 1) != 0 { ach.push(i); }
if ((t.tx[i] >> 4) & 1) != 0 { ht.push(i); }
}
}
let mut da_near = vec![1.0f32; n];
if !da.is_empty() {
let sp = t.da_space.unwrap_or(p.da_space).max(0.01);
da_near = da_near_from(t, &da, sp);
// analysis only (batch da2): the release sites move to as many random region-5 cells; optionally rescale the spread so
// that reach (postsynaptic cells of plastic synapses with da_near >= 0.5) equals the reach of the true sites
if p.shuffle_da_seed > 0 {
let pool: Vec<usize> = (0..n).filter(|&i| t.role[i] == 0 && t.region[i] == 5).collect();
if pool.len() >= da.len() {
let mut rng = crate::rng::Mulberry32::new(p.shuffle_da_seed.wrapping_mul(2654435761) ^ (n as u32).wrapping_mul(0x9e37_79b1) ^ (da.len() as u32));
let mut pick = pool.clone();
for k in 0..da.len() { let j = k + rng.rint(pick.len() - k); pick.swap(k, j); }
let sites: Vec<usize> = pick[..da.len()].to_vec();
let mut post: Vec<usize> = (0..s.pre.len()).filter(|&k| s.plastic[k] != 0).map(|k| s.post[k]).collect();
post.sort_unstable(); post.dedup();
let reach = |near: &Vec<f32>| if post.is_empty() { 0.0 } else { post.iter().filter(|&&j| near[j] >= 0.5).count() as f64 / post.len() as f64 };
let target = reach(&da_near);
let mut sp2 = sp;
if p.shuffle_da_match && !post.is_empty() {
// smallest spread (log bisection over [0.005, 50]) whose reach is at least the target
let (mut lo, mut hi) = (0.005f64.jln(), 50f64.jln());
if reach(&da_near_from(t, &sites, hi.jexp())) >= target {
for _ in 0..40 { let mid = 0.5 * (lo + hi); if reach(&da_near_from(t, &sites, mid.jexp())) >= target { hi = mid; } else { lo = mid; } }
sp2 = hi.jexp();
} else { sp2 = 50.0; }
}
da_near = da_near_from(t, &sites, sp2);
}
}
}
let da_gain: Vec<f32> = if t.da_rec_out.is_some() || t.da_rec_hid.is_some() {
let (go, gh) = (t.da_rec_out.unwrap_or(1.0) as f32, t.da_rec_hid.unwrap_or(1.0) as f32);
(0..n).map(|j| if t.role[j] == 2 { go } else { gh }).collect()
} else { Vec::new() };
let mut inh_syn = Vec::new();
let mut hebb_syn = Vec::new();
// batch rq5: with flagged cells, only their internal plastic inputs are Hebbian
let any_hebb_flag = t.cmp_hebb.iter().any(|&x| x != 0);
let mut hid_syn = Vec::new();
for k in 0..e {
if t.sign[pre[k]] < 0 && t.role[pre[k]] == 0 && t.role[col[k]] != 1 {
inh_syn.push(k);
}
if t.role[pre[k]] == 0 && t.role[col[k]] == 0 {
hid_syn.push(k);
if t.syn.plastic[tis[k]] != 0 && (!any_hebb_flag || t.cmp_hebb.get(col[k]).copied().unwrap_or(0) != 0) {
hebb_syn.push(k);
}
}
}
let is_hebb_q: Vec<u8> = plastic.iter().map(|&k| if t.role[pre[k]] == 0 && t.role[col[k]] == 0 && (!any_hebb_flag || t.cmp_hebb.get(col[k]).copied().unwrap_or(0) != 0) { 1 } else { 0 }).collect();
let thr_f: Vec<f32> = thr.iter().map(|&x| x as f32).collect();
let std_u: Vec<f32> = (0..e).map(|k| t.stdu.get(col[k]).copied().unwrap_or(0.0)).collect();
let elig = vec![0.0f32; plastic.len()];
let elig_a = vec![0.0f32; plastic.len()];
let elig_b = vec![0.0f32; plastic.len()];
let elig_c = vec![0.0f32; plastic.len()];
let elig_d = vec![0.0f32; plastic.len()];
Net {
n, e, thr, sv, ss, refr, mode, pth, bp, bd, in_idx, out_idx, n_dev,
ib, ad_i, ad_s, tgt, use_ib, use_ad, dsg: (0..n).map(|i| t.dsg.get(i).copied().unwrap_or(1) as f32).collect(),
use_std: std_u.iter().any(|&u| u > 0.0), std_u,
use_cmp: (0..n).any(|i| t.cmp_tau.get(i).copied().unwrap_or(0.0) > 0.0 || t.cmp_eta.get(i).copied().unwrap_or(1.0) != 1.0 || t.cmp_gate.get(i).copied().unwrap_or(0) != 0 || t.cmp_relax.get(i).copied().unwrap_or(0.0) > 0.0 || t.cmp_bidir.get(i).copied().unwrap_or(0) != 0 || t.cmp_hab.get(i).copied().unwrap_or(0.0) > 0.0 || t.cmp_nov.get(i).copied().unwrap_or(0) != 0 || t.cmp_surp.get(i).copied().unwrap_or(0) != 0),
cmp_tau: (0..n).map(|i| t.cmp_tau.get(i).copied().unwrap_or(0.0)).collect(), cmp_eta: (0..n).map(|i| t.cmp_eta.get(i).copied().unwrap_or(1.0)).collect(),
cmp_gate: (0..n).map(|i| t.cmp_gate.get(i).copied().unwrap_or(0)).collect(), cmp_bidir: (0..n).map(|i| t.cmp_bidir.get(i).copied().unwrap_or(0)).collect(), cmp_hab: (0..n).map(|i| t.cmp_hab.get(i).copied().unwrap_or(0.0)).collect(), nov_cells: (0..n).filter(|&i| t.cmp_nov.get(i).copied().unwrap_or(0) != 0).collect(), surp_cells: (0..n).filter(|&i| t.cmp_surp.get(i).copied().unwrap_or(0) != 0).collect(),
use_ap: (0..n).any(|i| t.ap_thr.get(i).copied().unwrap_or(0) > 0), ap_cells: (0..n).filter(|&i| t.ap_thr.get(i).copied().unwrap_or(0) > 0).collect(),
syn_ap: (0..e).map(|k| t.syn.ap.get(tis[k]).copied().unwrap_or(0)).collect(),
ap_thr: (0..n).map(|i| t.ap_thr.get(i).copied().unwrap_or(0)).collect(), ap_leak: (0..n).map(|i| t.ap_leak.get(i).copied().unwrap_or(4)).collect(),
ap_cpl: (0..n).map(|i| t.ap_cpl.get(i).copied().unwrap_or(6)).collect(), ap_win: (0..n).map(|i| t.ap_win.get(i).copied().unwrap_or(6)).collect(),
ap_len: (0..n).map(|i| t.ap_len.get(i).copied().unwrap_or(9)).collect(),
use_nmda: (0..n).any(|i| t.nmda_g.get(i).copied().unwrap_or(0) > 0), nmda_cells: (0..n).filter(|&i| t.nmda_g.get(i).copied().unwrap_or(0) > 0).collect(),
nmda_g: (0..n).map(|i| t.nmda_g.get(i).copied().unwrap_or(0)).collect(), nmda_k: (0..n).map(|i| t.nmda_k.get(i).copied().unwrap_or(6)).collect(), nmda_vmg: (0..n).map(|i| t.nmda_vmg.get(i).copied().unwrap_or(0)).collect(), ap_drive: (0..n).map(|i| t.ap_drive.get(i).copied().unwrap_or(0)).collect(), cmp_relax: (0..n).map(|i| t.cmp_relax.get(i).copied().unwrap_or(0.0)).collect(), std_tau: (p.std_tau_rec * (p.ticks as f64) / crate::params::DT).max(1.0) as f32, std_gain: p.std_gain as f32,
row_ptr, col, w, d, pre, tis, plastic, wf, w0,
da, da_near, da_gain, hid, ach, ht, inh_syn, thr_f, elig,
elig_a, elig_b, elig_c, elig_d, hebb_syn, is_hebb_q, hid_syn,
}
}
/// da_near of every cell for dopamine release sites `sites` and spread `sp` (the formula of compile_net)
pub fn da_near_from(t: &Tissue, sites: &[usize], sp: f64) -> Vec<f32> {
let n = t.n;
let sp = sp.max(0.01);
let inv_n = 2.0 / (sites.len() as f64);
(0..n).map(|j| {
let mut s2 = 0.0;
for &q in sites { s2 += (-t.dist3(j, q) / sp).jexp(); }
(s2 * inv_n).min(1.0) as f32
}).collect()
}
/// Placement (batch da2): for the postsynaptic cells of plastic synapses, the median distance to the nearest dopamine cell
/// and the median distance to the dopamine cells' centroid
pub fn da_placement(t: &Tissue, net: &Net) -> Option<(f64, f64)> {
if net.da.is_empty() || net.plastic.is_empty() { return None; }
let mut post: Vec<usize> = net.plastic.iter().map(|&k| net.col[k]).collect();
post.sort_unstable(); post.dedup();
let k = net.da.len() as f64;
let c = [net.da.iter().map(|&q| t.x[q]).sum::<f64>() / k, net.da.iter().map(|&q| t.y[q]).sum::<f64>() / k, net.da.iter().map(|&q| t.z[q]).sum::<f64>() / k];
let med = |mut v: Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); let m = v.len(); if m % 2 == 1 { v[m / 2] } else { 0.5 * (v[m / 2 - 1] + v[m / 2]) } };
let near: Vec<f64> = post.iter().map(|&j| net.da.iter().map(|&q| t.dist3(j, q)).fold(f64::INFINITY, f64::min)).collect();
let cen: Vec<f64> = post.iter().map(|&j| crate::jsmath::hypot(&[t.x[j] - c[0], t.y[j] - c[1], t.z[j] - c[2]])).collect();
Some((med(near), med(cen)))
}
/// Reach of the dopamine signal (batch da1): the share of the postsynaptic cells of plastic synapses with da_near >= 0.5,
/// and the number of those cells. None when the brain has no dopamine cell or no plastic synapse.
pub fn da_reach(net: &Net) -> Option<(f64, usize)> {
if net.da.is_empty() || net.plastic.is_empty() { return None; }
let mut post: Vec<usize> = net.plastic.iter().map(|&k| net.col[k]).collect();
post.sort_unstable(); post.dedup();
let r = post.iter().filter(|&&j| net.da_near[j] >= 0.5).count();
Some((r as f64 / post.len() as f64, post.len()))
}
/// Distances from each postsynaptic cell of a plastic synapse to every dopamine cell (batch da1, step A.5)
pub fn da_post_distances(t: &Tissue, net: &Net) -> Vec<Vec<f64>> {
let mut post: Vec<usize> = net.plastic.iter().map(|&k| net.col[k]).collect();
post.sort_unstable(); post.dedup();
post.iter().map(|&j| net.da.iter().map(|&q| t.dist3(j, q)).collect()).collect()
}
pub fn new_net_state(net: &Net, seed: u32) -> NetState {
let n = net.n;
NetState {
v: vec![0; n],
isyn: vec![0; n],
bits: vec![0; n],
refc: vec![0; n],
ph: vec![0; n],
spk: vec![0; n],
cnt: vec![0; n],
prev: vec![0; n],
ad: vec![0; n],
avg: vec![0.0; n],
rng: if seed != 0 { seed } else { 12345 },
tr_hebb: vec![0.0; n],
avg_slow: vec![0.0; n],
islow: vec![0.0; n],
slow_in: vec![0; n],
wm_drive: vec![0.0; n],
use_slow: false,
std_x: Vec::new(),
std_t: Vec::new(),
tick: 0,
surp_tr: 0.0,
ap_v: Vec::new(),
last_spk: Vec::new(),
ap_left: Vec::new(),
ap_count: Vec::new(),
nmda_s: Vec::new(),
nmda_in: Vec::new(),
}
}
/// Core integer LIF tick — hot inner loop.
#[inline(always)]
pub fn tick_net(net: &Net, st: &mut NetState) -> u32 {
tick_net_push(net, st, None)
}
/// Core integer LIF tick with optional external current injection (`i32` per neuron per tick).
#[inline(always)]
pub fn tick_net_push(net: &Net, st: &mut NetState, push: Option<&[i32]>) -> u32 {
let n = net.n;
let mut rng = st.rng;
let mut count = 0u32;
let use_ib = net.use_ib;
let use_ad = net.use_ad;
let use_slow = st.use_slow && st.slow_in.len() >= n;
// batch rq4: apical compartments (BAC firing). Leak; weak forward coupling into the soma; a plateau when the apical
// potential crosses its threshold within ap_win ticks after a somatic spike (back-propagating action potential) or
// crosses twice the threshold on its own; during the plateau (ap_len ticks) the soma receives ap_drive each tick -> burst
let use_apc = net.use_ap;
if use_apc {
if st.ap_v.len() != n { st.ap_v = vec![0; n]; st.last_spk = vec![u32::MAX / 2; n]; st.ap_left = vec![0; n]; st.ap_count = vec![0; n]; }
for &i in &net.ap_cells {
let mut a = st.ap_v[i];
a -= a >> net.ap_leak[i];
st.isyn[i] += a >> net.ap_cpl[i];
let recent = st.tick.wrapping_sub(st.last_spk[i]) <= net.ap_win[i] as u32;
if st.ap_left[i] == 0 && ((recent && a >= net.ap_thr[i]) || a >= 2 * net.ap_thr[i]) {
st.ap_left[i] = net.ap_len[i]; st.ap_count[i] += 1; a = 0;
}
if st.ap_left[i] > 0 { st.isyn[i] += net.ap_drive[i]; st.ap_left[i] -= 1; }
st.ap_v[i] = a;
}
}
// batch rq4: slow NMDA-like integration: the pool integrates the cell's excitatory synaptic input (leak shift nmda_k)
// and returns gain x pool >> 8 as current, x1.5 when the membrane is above nmda_vmg (Mg2+ unblock, piecewise linear)
if net.use_nmda {
if st.nmda_s.len() != n { st.nmda_s = vec![0; n]; st.nmda_in = vec![0; n]; }
for &i in &net.nmda_cells {
let mut s = st.nmda_s[i];
s += st.nmda_in[i] - (s >> net.nmda_k[i]);
st.nmda_in[i] = 0;
let cur = (net.nmda_g[i] as i64 * s as i64 >> 8) as i32;
st.isyn[i] += if st.v[i] as i32 >= net.nmda_vmg[i] { cur + (cur >> 1) } else { cur };
st.nmda_s[i] = s;
}
}
// slices of length n: the compiler can then drop the bounds checks in the loops below
let (v, isyn, refc, ph, spk, cnt, bits, ad) = (&mut st.v[..n], &mut st.isyn[..n], &mut st.refc[..n], &mut st.ph[..n], &mut st.spk[..n], &mut st.cnt[..n], &mut st.bits[..n], &mut st.ad[..n]);
let (sv, ss, ib, ad_s, ad_i, thr, mode, pth, bp, bd, refr) = (&net.sv[..n], &net.ss[..n], &net.ib[..n], &net.ad_s[..n], &net.ad_i[..n], &net.thr[..n], &net.mode[..n], &net.pth[..n], &net.bp[..n], &net.bd[..n], &net.refr[..n]);
for i in 0..n {
let mut x = v[i] as i32;
let kv = sv[i];
if x > 0 {
x -= (x >> kv).max(1);
} else if x < 0 {
x -= (x >> kv).min(-1);
}
let mut is = isyn[i];
let ks = ss[i];
if is > 0 {
is -= (is >> ks).max(1);
} else if is < 0 {
is -= (is >> ks).min(-1);
}
isyn[i] = is;
x += is >> 2;
if use_ib {
x += ib[i] as i32;
}
if use_slow {
x += st.slow_in[i];
}
if let Some(pw) = push {
x += pw[i];
}
if use_ad {
let mut q = ad[i];
if q != 0 {
x -= q >> 2;
q -= (q >> ad_s[i]).max(1);
ad[i] = q;
}
}
x = x.clamp(-2048, 2048);
let thr_i = thr[i] as i32;
match mode[i] {
1 => {
rng ^= rng << 13;
rng ^= rng >> 17;
rng ^= rng << 5;
if rng < pth[i] {
x = thr_i;
}
}
2 => {
let per = bp[i];
let p2 = (ph[i].wrapping_add(1)) % per;
ph[i] = p2;
if p2 < bd[i] && (p2 & 3) == 0 {
x = thr_i;
}
}
_ => {}
}
let mut s = if x >= thr_i { 1u8 } else { 0u8 };
if refc[i] > 0 {
refc[i] -= 1;
s = 0;
x = -256;
}
if s != 0 {
if use_apc { st.last_spk[i] = st.tick; }
refc[i] = refr[i];
v[i] = -256;
count += 1;
cnt[i] += 1;
if use_ad {
ad[i] += ad_i[i] as i32;
}
} else {
v[i] = x as i16;
}
spk[i] = s;
bits[i] = (bits[i] << 1) | (s as u32);
}
let rp = &net.row_ptr[..n + 1];
let e = net.col.len();
let (col, w, d) = (&net.col[..e], &net.w[..e], &net.d[..e]);
for i in 0..n {
let b = bits[i];
if b == 0 { continue; }
let (start, end) = (rp[i], rp[i + 1]);
if net.use_std || net.use_ap || net.use_nmda {
for k in start..end {
if ((b >> d[k]) & 1) != 0 {
if net.use_ap && net.syn_ap[k] != 0 { st.ap_v[col[k]] += w[k] as i32; continue; }
if net.use_nmda && w[k] > 0 && net.nmda_g[col[k]] > 0 { st.nmda_in[col[k]] += w[k] as i32; }
let u = if net.use_std { net.std_u[k] } else { 0.0 };
if u > 0.0 {
// vesicle depletion: resources recover towards 1 with std_tau; each delivered spike releases U x of them
if st.std_x.len() != e { st.std_x = vec![1.0; e]; st.std_t = vec![0; e]; }
let dtk = st.tick.wrapping_sub(st.std_t[k]) as f32;
let x = 1.0 - (1.0 - st.std_x[k]) * (-dtk / net.std_tau).exp();
let rel = u * x;
st.std_x[k] = x - rel;
st.std_t[k] = st.tick;
isyn[col[k]] += (w[k] as f32 * rel * net.std_gain).round() as i32;
} else {
isyn[col[k]] += w[k] as i32;
}
}
}
} else {
for k in start..end {
if ((b >> d[k]) & 1) != 0 {
isyn[col[k]] += w[k] as i32;
}
}
}
}
st.tick = st.tick.wrapping_add(1);
st.rng = rng;
count
}
#[derive(Clone, Debug)]
pub struct SimResult {
pub raster: Vec<u8>,
pub n: usize,
pub t_ticks: usize,
}
pub fn sim_tissue(
t: &mut Tissue,
ticks: usize,
r: &mut Stream,
drive_hz: f64,
waves: bool,
wave_speed: f64,
p: &Params,
) -> SimResult {
t.compact();
let mut net = compile_net(t, p);
let mut st = new_net_state(&net, r.next_u32());
let n = net.n;
let mut rates = vec![0.0f64; n];
for i in 0..n {
if t.role[i] == 1 {
rates[i] = drive_hz * r.random();
}
}
let mut raster = vec![0u8; ticks * n];
for k in 0..ticks {
if waves {
for i in 0..n {
if t.role[i] == 1 {
let ph = (k as f64 * wave_speed - t.y[i]) * std::f64::consts::TAU;
net.pth[i] = poisson_threshold(drive_hz * ph.jsin().max(0.0));
}
}
} else if k == 0 {
for i in 0..n {
if t.role[i] == 1 {
net.pth[i] = poisson_threshold(rates[i]);
}
}
}
tick_net(&net, &mut st);
raster[k * n..(k + 1) * n].copy_from_slice(&st.spk);
}
SimResult { raster, n, t_ticks: ticks }
}
pub fn coactivity(t: &Tissue, sim: &SimResult, window: usize) -> Vec<i32> {
let n = sim.n;
let tt = sim.t_ticks;
let e = t.syn.pre.len();
let win = window.max(1);
let mut c = vec![0i32; (tt + 1) * n];
for k in 0..tt {
for i in 0..n {
c[(k + 1) * n + i] = c[k * n + i] + sim.raster[k * n + i] as i32;
}
}
let mut out = vec![0i32; e];
for ei in 0..e {
let pre = t.syn.pre[ei];
let post = t.syn.post[ei];
let dd = (t.syn.d[ei] as usize).clamp(1, 31);
let mut cnt = 0i32;
for k in dd..tt {
if sim.raster[(k - dd) * n + pre] == 0 { continue; }
let hi = (k + win).min(tt);
if c[hi * n + post] - c[k * n + post] > 0 {
cnt += 1;
}
}
out[ei] = cnt;
}
out
}
pub fn spike_counts(sim: &SimResult) -> Vec<f64> {
let mut c = vec![0.0f64; sim.n];
for k in 0..sim.t_ticks {
for i in 0..sim.n {
c[i] += sim.raster[k * sim.n + i] as f64;
}
}
c
}
#[derive(Clone, Debug, Default)]
pub struct BrainRuntime {
pub mot: [f64; NOUT],
pub da_base: Option<f64>,
pub ach_base: Option<f64>,
pub ht_base: Option<f64>,
pub da: f64,
pub ach: f64,
pub ht: f64,
pub spikes: u32,
/// the dopamine cells' mean rate in the last step (spikes per cell per tick; -1 without dopamine cells); recorded only, never used
pub da_rate: f64,
}
impl BrainRuntime {
#[inline]
pub fn motor_out(&self, k: usize) -> f64 {
match k {
0 => (self.mot[0] - self.mot[1]).clamp(-1.0, 1.0),
1 => (self.mot[3] - self.mot[2]).clamp(-1.0, 1.0),
_ => self.mot[k + 2] - 0.25,
}
}
}
/// Runs one simulation step (`p.ticks` LIF ticks) + neuromodulators, homeostasis, iSTDP, and three-factor learning.
pub fn run_brain(
net: &mut Net,
st: &mut NetState,
tis: &mut Tissue,
rt: &mut BrainRuntime,
inp: &[f64; NIN],
cfg: PlasticityCfg,
dopa: f64,
dt: f64,
p: &Params,
) -> u32 {
run_brain_push(net, st, tis, rt, inp, cfg, dopa, dt, p, None)
}
/// Same as `run_brain`, with optional external perturbation current (`push[i]` per LIF tick).
pub fn run_brain_push(
net: &mut Net,
st: &mut NetState,
tis: &mut Tissue,
rt: &mut BrainRuntime,
inp: &[f64; NIN],
cfg: PlasticityCfg,
dopa: f64,
dt: f64,
p: &Params,
push: Option<&[i32]>,
) -> u32 {
if st.tr_hebb.len() != net.n {
st.tr_hebb.resize(net.n, 0.0);
st.avg_slow.resize(net.n, 0.0);
st.islow.resize(net.n, 0.0);
st.slow_in.resize(net.n, 0);
st.wm_drive.resize(net.n, 0.0);
}
let eta = cfg.eta;
let k_ticks = p.ticks;
for k in 0..NIN {
let i = net.in_idx[k];
if i < 0 { continue; }
let mut v = inp[k];
if k == 4 || k == 5 {
v = (v + 1.0) * 0.5;
}
net.pth[i as usize] = poisson_threshold(v.clamp(0.0, 1.0) * p.sensor_hz);
}
st.cnt.fill(0);
let mut sp = 0u32;
let push_ok = push.filter(|pw| pw.len() >= net.n);
for _ in 0..k_ticks {
sp += tick_net_push(net, st, push_ok);
}
rt.spikes = sp;
let kf = k_ticks as f64;
let f = 1.0 - (-dt / p.motor_tau.max(0.005)).jexp();
for k in 0..NOUT {
let i = net.out_idx[k];
let r = if i >= 0 { (st.cnt[i as usize] as f64) / kf / p.motor_rate } else { 0.0 };
rt.mot[k] += (r - rt.mot[k]) * f;
}
let rate_of = |list: &[usize], cnt: &[u16]| -> f64 {
if list.is_empty() { return -1.0; }
let mut sum = 0u32;
for &q in list { sum += cnt[q] as u32; }
(sum as f64) / ((list.len() * k_ticks) as f64)
};
let alpha_da = (dt / p.da_tau).min(1.0);
let phasic = |r: f64, base: &mut Option<f64>| -> f64 {
let b = match *base {
None => r,
Some(old) => old + (r - old) * alpha_da,
};
*base = Some(b);
(r - b) / b.max(0.01)
};
// rewardSource "meals": the body's meal signal is the third factor, on every plastic synapse; "cells" (default): the
// dopamine cells' phasic rate, spread by distance (da_near); without dopamine cells only rewardFallback uses the body's signal
let meals = p.reward_source == "meals";
let mut da_sig = if p.reward_fallback || meals { dopa } else { 0.0 };
let r_da = rate_of(&net.da, &st.cnt);
rt.da_rate = r_da;
if r_da >= 0.0 && !meals {
let ph = phasic(r_da, &mut rt.da_base);
da_sig = if ph > 0.0 { ph.min(p.da_burst_max) } else { ph * p.da_dip_gain };
}
rt.da = da_sig;
let mut lr_mult = 1.0;
let r_ach = rate_of(&net.ach, &st.cnt);
if r_ach >= 0.0 {
let sa = phasic(r_ach, &mut rt.ach_base).max(0.0);
rt.ach = sa;
lr_mult = 1.0 + p.ach_gain * sa.min(3.0);
}
let mut ht = 0.0;
let r_ht = rate_of(&net.ht, &st.cnt);
if r_ht >= 0.0 {
ht = phasic(r_ht, &mut rt.ht_base).clamp(-1.0, 2.0);
rt.ht = ht;
}
// Intrinsic homeostasis + serotonin gain
if !net.hid.is_empty() && (p.homeo_rate > 0.0 || !net.ht.is_empty()) {
let ht_mul = (1.0 + p.ht_gain * ht) as f32;
let hr_dt = (p.homeo_rate * dt * 2048.0) as f32;
let inv_k = 1.0 / (k_ticks as f32);
for &i in &net.hid {
if p.homeo_rate > 0.0 && net.tgt[i] > 0.0 {
net.thr_f[i] = (net.thr_f[i] + hr_dt * ((st.cnt[i] as f32) * inv_k - net.tgt[i])).clamp(50.0, 2047.0);
}
net.thr[i] = (net.thr_f[i] * ht_mul).round().clamp(50.0, 2047.0) as i16;
}
}
// Inhibitory plasticity (iSTDP)
if p.istdp > 0.0 && !net.inh_syn.is_empty() {
let inv_k = 1.0 / (k_ticks as f32);
let rate_dt = (p.istdp * dt * 20000.0) as f32;
for &k in &net.inh_syn {
let po = net.col[k];
let pre_r = (st.cnt[net.pre[k]] as f32) * inv_k;
if pre_r == 0.0 || net.tgt[po] <= 0.0 { continue; }
let m = (net.wf[k].abs() + rate_dt * pre_r * ((st.cnt[po] as f32) * inv_k - net.tgt[po])).clamp(0.0, 2047.0);
net.wf[k] = -m;
net.w[k] = -(m.round() as i16);
tis.syn.w[net.tis[k]] = net.w[k];
}
}
// Running rate average
let fa = (dt / p.avg_tau).min(1.0) as f32;
let inv_k = 1.0 / (k_ticks as f32);
for i in 0..net.n {
st.avg[i] += ((st.cnt[i] as f32) * inv_k - st.avg[i]) * fa;
}
// Slow recurrent working memory (NMDA-like time constant `wm_tau`)
if p.wm_max_tau > 0.0 && cfg.wm_gain > 0.0 && cfg.wm_tau > 0.05 && !net.hid_syn.is_empty() {
st.wm_drive.fill(0.0);
let wg = (cfg.wm_gain * p.wm_scale) as f32;
for &k in &net.hid_syn {
let pi = net.pre[k];
let po = net.col[k];
st.wm_drive[po] += (st.cnt[pi] as f32) * inv_k * (net.w[k] as f32) * wg;
}
let a_wm = (1.0 - (-dt / cfg.wm_tau.max(0.05)).jexp()) as f32;
for &i in &net.hid {
st.islow[i] = (st.islow[i] + (st.wm_drive[i] - st.islow[i]) * a_wm).clamp(-1600.0, 1600.0);
st.slow_in[i] = (st.islow[i] * 0.25).round() as i32;
}
st.use_slow = true;
} else if st.use_slow {
st.use_slow = false;
st.slow_in.fill(0);
}
let hebb_active = p.hebb_scale > 0.0 && cfg.eta_hebb > 0.0 && p.learn_scale > 0.0 && !net.hebb_syn.is_empty();
let slow_active = p.elig_slow_tau > 0.0 && cfg.eta_slow != 0.0 && p.learn_scale > 0.0;
// Unsupervised associative Hebbian plasticity on internal hidden->hidden synapses
if hebb_active && p.hebb_btsp_tau > 0.0 {
// batch rq5c: BTSP-like rule (see Params::hebb_btsp_tau); tr_hebb holds the presynaptic eligibility
let dec = (-dt / p.hebb_btsp_tau.max(0.01)).jexp() as f32;
let onset_thr = p.hebb_btsp_onset as f32;
let mut onset = vec![false; net.n];
for &i in &net.hid {
let e = st.tr_hebb[i] * dec;
onset[i] = st.cnt[i] > 0 && (onset_thr >= 1.0 || e < onset_thr);
st.tr_hebb[i] = if st.cnt[i] > 0 { 1.0 } else { e };
}
let eta = (p.hebb_btsp_eta as f32).clamp(0.0, 1.0); let wmax = p.hebb_btsp_wmax as f32;
for &k in &net.hebb_syn {
let po = net.col[k];
if !onset[po] { continue; }
let pi = net.pre[k];
let sg = if net.w0[k] < 0.0 { -1.0f32 } else { 1.0f32 };
let w_abs = net.wf[k].abs();
let w_new = (w_abs + eta * (st.tr_hebb[pi] * wmax - w_abs)).clamp(0.0, 2047.0);
net.wf[k] = sg * w_new;
let wi = net.wf[k].round() as i16;
if wi != net.w[k] { net.w[k] = wi; tis.syn.w[net.tis[k]] = wi; }
}
} else if hebb_active {
let a_tr = (1.0 - (-dt / p.hebb_tau.max(0.05)).jexp()) as f32;
let a_ms = (1.0 - (-dt / p.hebb_avg_tau.max(0.5)).jexp()) as f32;
for &i in &net.hid {
let r = (st.cnt[i] as f32) * inv_k;
st.tr_hebb[i] += (r - st.tr_hebb[i]) * a_tr;
st.avg_slow[i] += (r - st.avg_slow[i]) * a_ms;
}
let lr_h = (cfg.eta_hebb * p.hebb_scale * dt) as f32;
let hd = p.hebb_decay as f32;
for &k in &net.hebb_syn {
let pi = net.pre[k];
let po = net.col[k];
let dr_pre = st.tr_hebb[pi] - st.avg_slow[pi];
let r_post = (st.cnt[po] as f32) * inv_k;
let dr_post = r_post - st.avg_slow[po];
let sg = if net.w0[k] < 0.0 { -1.0f32 } else { 1.0f32 };
let w_abs = net.wf[k].abs();
let dw = lr_h * (dr_pre * dr_post - hd * (w_abs / 1000.0) * r_post * r_post);
let wf = sg * (w_abs + dw).clamp(0.0, 2047.0);
net.wf[k] = wf;
if !p.hebb_norm {
let wi = wf.round() as i16;
if wi != net.w[k] {
net.w[k] = wi;
tis.syn.w[net.tis[k]] = wi;
}
}
}
if p.hebb_norm {
// synaptic scaling: rescale each postsynaptic cell's Hebbian inputs to their birth total
let mut sum = vec![0.0f32; net.n]; let mut sum0 = vec![0.0f32; net.n];
for &k in &net.hebb_syn { let po = net.col[k]; sum[po] += net.wf[k].abs(); sum0[po] += net.w0[k].abs(); }
for &k in &net.hebb_syn {
let po = net.col[k];
if sum[po] > 0.0 { net.wf[k] *= sum0[po] / sum[po]; }
let wi = net.wf[k].round().clamp(-2047.0, 2047.0) as i16;
if wi != net.w[k] { net.w[k] = wi; tis.syn.w[net.tis[k]] = wi; }
}
}
}
// Reward-modulated three-factor plasticity with fast eligibility + slow synaptic tag
if (eta != 0.0 || slow_active) && p.learn_scale > 0.0 && !net.plastic.is_empty() {
let dec = (-dt / p.elig_tau.max(0.01)).jexp() as f32;
let lr = if eta != 0.0 && da_sig.abs() > 0.01 && !(p.fast_pos_only && da_sig < 0.0) {
(eta * da_sig * lr_mult * dt * p.learn_scale) as f32
} else {
0.0
};
let norm_mode = slow_active && p.slow_tag_norm;
let unexplained_malaise = !(inp[2] > 0.5 && inp[26] < 0.05);
let slow_fire = if norm_mode { da_sig < -0.01 && unexplained_malaise } else { da_sig.abs() > 0.01 };
let lr_slow = if slow_active && slow_fire {
(cfg.eta_slow * da_sig * lr_mult * dt * p.learn_scale * p.elig_slow_scale) as f32
} else {
0.0
};
let dec_a = if slow_active {
(-dt / if norm_mode { p.elig_slow_rise.max(0.5) } else { p.elig_slow_rise.max(0.1) }).jexp() as f32
} else {
0.0
};
let dec_b = if slow_active {
(-dt / if norm_mode { p.elig_slow_rise.max(0.5) } else { p.elig_slow_tau.max(0.1) }).jexp() as f32
} else {
0.0
};
let xfer = if slow_active {
(dt / if norm_mode { p.elig_slow_rise.max(0.5) } else { p.elig_slow_rise.max(0.1) }).min(1.0) as f32
} else {
0.0
};
let gate = if slow_active && p.slow_tag_gate_meal { inp[26].min(1.0) as f32 } else { 1.0 };
let rel = if p.plast_tau > 0.0 { (dt / p.plast_tau) as f32 } else { 0.0 };
// batch rq4: ingestion gate (efference copy of the eat command, smoothed motor output above its offset)
let eat_gate = ((rt.mot.get(4).copied().unwrap_or(0.0) - 0.25) * 4.0).clamp(0.0, 1.0) as f32;
// batch rq4: novelty signal = mean rate of the novelty-readout cells (habituating, alpha'3-like), 1 at 40 Hz
// batch rq4: surprise-gated active forgetting: the mean rate of the surprise cells (1 at 40 Hz) feeds a slow trace
// (resetTau); above resetThr it speeds up the relaxation of every plastic synapse towards its birth weight
let reset_extra = if net.use_cmp && !net.surp_cells.is_empty() && p.reset_gain > 0.0 {
let sig = (net.surp_cells.iter().map(|&i| st.cnt[i] as f32).sum::<f32>() / net.surp_cells.len() as f32 / (dt as f32 * 40.0)).clamp(0.0, 1.0);
st.surp_tr += (sig - st.surp_tr) * (dt / p.reset_tau.max(0.1)) as f32;
((st.surp_tr - p.reset_thr as f32).max(0.0) * p.reset_gain as f32 * dt as f32).min(1.0)
} else { 0.0 };
let nov_sig = if net.use_cmp && !net.nov_cells.is_empty() {
(net.nov_cells.iter().map(|&i| st.cnt[i] as f32).sum::<f32>() / net.nov_cells.len() as f32 / (dt as f32 * 40.0)).clamp(0.0, 1.0)
} else { 0.0 };
let cov = p.cov_trace;

if norm_mode {
let mut sum_po = if lr_slow != 0.0 { vec![0.0f32; net.n] } else { Vec::new() };
let mut cnt_po = if lr_slow != 0.0 { vec![0u32; net.n] } else { Vec::new() };
for q in 0..net.plastic.len() {
if hebb_active && net.is_hebb_q[q] != 0 {
continue;
}
let k = net.plastic[q];
let pi = net.pre[k];
let po = net.col[k];
let post_term = if p.elig_pre_only {
1.0f32
} else if cov {
(st.cnt[po] as f32) * inv_k - st.avg[po]
} else {
(st.cnt[po] as f32) * inv_k
};
let coact = ((st.prev[pi] + st.cnt[pi]) as f32) * inv_k * post_term;
net.elig[q] = net.elig[q] * dec + coact;
let ea = net.elig_a[q] * dec_a + coact * gate;
let eb = net.elig_b[q] * dec_b + ea * xfer;
let ec = net.elig_c[q] * dec_b + eb * xfer;
let ed = net.elig_d[q] * dec_b + ec * xfer;
net.elig_a[q] = ea;
net.elig_b[q] = eb;
net.elig_c[q] = ec;
net.elig_d[q] = ed;
if lr_slow != 0.0 {
sum_po[po] += ed;
cnt_po[po] += 1;
}
}
for q in 0..net.plastic.len() {
if hebb_active && net.is_hebb_q[q] != 0 {
continue;
}
let k = net.plastic[q];
let po = net.col[k];
let e = net.elig[q];
let mut wf = net.wf[k];
let sg = if net.w0[k] < 0.0 { -1.0f32 } else { 1.0f32 };
let mut delta = 0.0f32;
if lr != 0.0 && e.abs() > 1e-7 {
delta += lr * e;
}
if lr_slow != 0.0 && cnt_po[po] > 0 {
let e_slow = net.elig_d[q] - sum_po[po] / (cnt_po[po] as f32);
if e_slow.abs() > 1e-7 {
delta += lr_slow * e_slow;
}
}
if delta != 0.0 {
let near = if meals { 1.0 } else if net.da_gain.is_empty() { net.da_near[po] } else { (net.da_gain[po] * net.da_near[po]).min(1.0) };
let ch = delta * near * net.dsg.get(po).copied().unwrap_or(1.0);
let ch = if p.ltd_only && ch > 0.0 { 0.0 } else { ch };
wf = sg * (wf.abs() + ch).clamp(0.0, 2047.0);
}
if eta != 0.0 {
wf += (net.w0[k] - wf) * rel;
}
net.wf[k] = wf;
let wi = wf.round() as i16;
if wi != net.w[k] {
net.w[k] = wi;
tis.syn.w[net.tis[k]] = wi;
}
}
} else {
for q in 0..net.plastic.len() {
if hebb_active && net.is_hebb_q[q] != 0 {
continue;
}
let k = net.plastic[q];
let pi = net.pre[k];
let po = net.col[k];
let post_term = if p.elig_pre_only {
1.0f32
} else if cov {
(st.cnt[po] as f32) * inv_k - st.avg[po]
} else {
(st.cnt[po] as f32) * inv_k
};
let coact = ((st.prev[pi] + st.cnt[pi]) as f32) * inv_k * post_term;
let (dec_q, coact_q) = if net.use_cmp {
let ct = net.cmp_tau[po];
(if ct > 0.0 { (-dt / ct as f64).jexp() as f32 } else { dec }, match net.cmp_gate[po] { 0 => coact, 1 => coact * eat_gate, _ => coact * eat_gate * nov_sig })
} else { (dec, coact) };
let e = net.elig[q] * dec_q + coact_q;
net.elig[q] = e;
let mut e_slow = 0.0f32;
if slow_active {
let ea = net.elig_a[q] * dec_a + coact * gate;
let eb = net.elig_b[q] * dec_b + ea * xfer;
net.elig_a[q] = ea;
net.elig_b[q] = eb;
e_slow = eb;
}
let mut wf = net.wf[k];
let sg = if net.w0[k] < 0.0 { -1.0f32 } else { 1.0f32 };
let mut delta = 0.0f32;
if lr != 0.0 && e.abs() > 1e-7 {
delta += lr * e * if net.use_cmp { net.cmp_eta[po] } else { 1.0 };
}
if lr_slow != 0.0 && e_slow.abs() > 1e-7 {
delta += lr_slow * e_slow;
}
if delta != 0.0 {
let near = if meals { 1.0 } else if net.da_gain.is_empty() { net.da_near[po] } else { (net.da_gain[po] * net.da_near[po]).min(1.0) };
let ch = delta * near * net.dsg.get(po).copied().unwrap_or(1.0);
let ch = if p.ltd_only && ch > 0.0 && !(net.use_cmp && net.cmp_bidir[po] != 0) { 0.0 } else { ch };
wf = sg * (wf.abs() + ch).clamp(0.0, 2047.0);
}
if net.use_cmp && net.cmp_hab[po] > 0.0 {
// habituation: repeated presynaptic activity depresses the synapse whatever the dopamine (repetition suppression)
wf = sg * (wf.abs() - net.cmp_hab[po] * coact * dt as f32 * 100.0).max(0.0);
}
if eta != 0.0 {
let rq = (if net.use_cmp && net.cmp_relax[po] > 0.0 { (dt / net.cmp_relax[po] as f64) as f32 } else { rel } + reset_extra).min(1.0);
wf += (net.w0[k] - wf) * rq;
}
net.wf[k] = wf;
let wi = wf.round() as i16;
if wi != net.w[k] {
net.w[k] = wi;
tis.syn.w[net.tis[k]] = wi;
}
}
}
} else if net.use_cmp && !net.plastic.is_empty() {
    // Keep non-dopamine habituation (`cmp_hab`) active under both `--learning-off` (`learn_scale == 0`)
    // and early-freeze (`learn_freeze_at`, where `eta == eta_slow == 0`), so controls isolate DA/Hebbian learning.
    let cov = p.cov_trace;
    for q in 0..net.plastic.len() {
        let k = net.plastic[q];
        let po = net.col[k];
        if net.cmp_hab[po] <= 0.0 { continue; }
        let pi = net.pre[k];
        let post_term = if p.elig_pre_only {
            1.0f32
        } else if cov {
            (st.cnt[po] as f32) * inv_k - st.avg[po]
        } else {
            (st.cnt[po] as f32) * inv_k
        };
        let coact = ((st.prev[pi] + st.cnt[pi]) as f32) * inv_k * post_term;
        let sg = if net.w0[k] < 0.0 { -1.0f32 } else { 1.0f32 };
        let wf = sg * (net.wf[k].abs() - net.cmp_hab[po] * coact * dt as f32 * 100.0).max(0.0);
        net.wf[k] = wf;
        let wi = wf.round() as i16;
        if wi != net.w[k] {
            net.w[k] = wi;
            tis.syn.w[net.tis[k]] = wi;
        }
    }
}
st.prev.copy_from_slice(&st.cnt);
sp
}

#[cfg(test)]
mod wm_tests {
    use super::*;
    use crate::params::{DT, TAG_K};
    use crate::tissue::CellInit;

    fn mk_cell(t: &mut Tissue, role: u8, io: i32, thr: i16, reg: i32) -> usize {
        let mut c = CellInit::default_cell();
        c.role = role;
        c.io = io;
        c.thr = thr;
        c.mode = if role == 1 { 1 } else { 0 };
        c.region = reg;
        c.tx = 1;
        c.cyc = 0;
        t.add_cell(c)
    }

    #[test]
    fn slow_tag_bridges_40s_delay() {
        let mut t = Tissue::new();
        t.set_k(TAG_K);
        // Create sensor 33 (taste0) and motor 4 (eat) plus a meal input so coactivity occurs cleanly
        let s0 = mk_cell(&mut t, 1, 33, 1024, 0);
        let m_eat = mk_cell(&mut t, 2, 4, 800, 0);
        t.add_syn(s0, m_eat, 600, 1, 1, -1, -1);
        let mut p = Params::default();
        p.reward_source = "meals".into();
        p.elig_slow_tau = 45.0;
        p.elig_slow_rise = 15.0;
        p.elig_slow_scale = 0.12;
        p.slow_tag_gate_meal = true;
        p.learn_scale = 4000.0;
        let mut net = compile_net(&t, &p);
        let mut st = new_net_state(&net, 1);
        let mut rt = BrainRuntime::default();
        let cfg = PlasticityCfg { eta: 0.0, eta_slow: 0.3, eta_hebb: 0.0, wm_tau: 0.0, wm_gain: 0.0 };
        let mut inp = [0.0f64; NIN];
        // Eat taste0 at t = 0..1.5 s (safe-tasting sweet meal: good=1, dopa=0 RPE)
        for _ in 0..45 {
            inp[33] = 1.0;
            inp[26] = 1.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        let mut peak_eb = 0.0f32;
        let mut eb_at_40 = 0.0f32;
        for step in 45..1200 {
            inp[33] = 0.0;
            inp[26] = 0.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
            let eb = net.elig_b[0];
            if eb > peak_eb { peak_eb = eb; }
            if step == 1199 { eb_at_40 = eb; }
        }
        assert!(peak_eb > 0.02, "slow tag peak_eb too small: {}", peak_eb);
        assert!(eb_at_40 > peak_eb * 0.25, "eb at 40s ({}) fell too fast vs peak ({})", eb_at_40, peak_eb);
        let w_before = net.w[0];
        // Delayed poison arrives at t = 40s for ~1s (dopa = -2.0 decaying with tau=1s)
        let mut dopa = -2.0;
        for _ in 0..45 {
            inp[27] = 1.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, dopa, DT, &p);
            dopa *= (-DT).exp();
        }
        let dw = w_before - net.w[0];
        assert!(dw >= 30 && dw <= 550, "expected clean 30..550 drop at 40s delay, got dw={} (w {} -> {})", dw, w_before, net.w[0]);
    }

    #[test]
    fn slow_tag_norm_selective_at_40s_and_60s() {
        let mut t = Tissue::new();
        t.set_k(TAG_K);
        // Two competing taste inputs (syn 0 = taste0 eaten at t=0, syn 1 = taste1 eaten at t=35s) onto eat motor
        let s0 = mk_cell(&mut t, 1, 33, 1024, 0);
        let s1 = mk_cell(&mut t, 1, 34, 1024, 0);
        let m_eat = mk_cell(&mut t, 2, 4, 800, 0);
        t.add_syn(s0, m_eat, 600, 1, 1, -1, -1);
        t.add_syn(s1, m_eat, 600, 1, 1, -1, -1);
        let mut p = Params::default();
        p.reward_source = "meals".into();
        p.elig_slow_tau = 14.0;
        p.elig_slow_rise = 14.0;
        p.elig_slow_scale = 8.0;
        p.slow_tag_gate_meal = true;
        p.slow_tag_norm = true;
        p.learn_scale = 4000.0;
        let mut net = compile_net(&t, &p);
        let mut st = new_net_state(&net, 7);
        let mut rt = BrainRuntime::default();
        let cfg = PlasticityCfg { eta: 0.0, eta_slow: 0.25, eta_hebb: 0.0, wm_tau: 0.0, wm_gain: 0.0 };
        let mut inp = [0.0f64; NIN];

        // Meal 0 (taste0) at t=0..1.5s
        for _ in 0..45 {
            inp[33] = 1.0; inp[34] = 0.0; inp[26] = 1.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        //Wait until t=35s (step 1050), tracking peak ed[0] and t=5s value
        let mut ed0_at_5s = 0.0f32;
        let mut ed0_peak = 0.0f32;
        for step in 45..1050 {
            inp[33] = 0.0; inp[34] = 0.0; inp[26] = 0.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
            if step == 150 { ed0_at_5s = net.elig_d[0]; }
            if net.elig_d[0] > ed0_peak { ed0_peak = net.elig_d[0]; }
        }
        // Meal 1 (taste1) at t=35..36.5s (safe meal just 5s before delayed poison!)
        for _ in 1050..1095 {
            inp[33] = 0.0; inp[34] = 1.0; inp[26] = 1.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        // Advance to t=40s
        for _ in 1095..1200 {
            inp[33] = 0.0; inp[34] = 0.0; inp[26] = 0.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        let ed0_at_40s = net.elig_d[0];
        let ed1_at_40s = net.elig_d[1];
        assert!(ed0_at_40s > ed1_at_40s * 4.0, "40s-old bite ed={} must vastly exceed 5s-old bite ed={} (5s={}, peak={})", ed0_at_40s, ed1_at_40s, ed0_at_5s, ed0_peak);

        let w0_pre = net.w[0];
        let w1_pre = net.w[1];
        // Positive sweet DA first -> slow_tag_norm must NOT apply slow updates on da_sig > 0
        run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 1.5, DT, &p);
        assert_eq!(net.w[0], w0_pre);
        assert_eq!(net.w[1], w1_pre);

        // Now malaise hits at t=40s (da_sig < 0)
        let mut dopa = -2.0;
        for _ in 0..45 {
            inp[27] = 1.0;
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, dopa, DT, &p);
            dopa *= (-DT).exp();
        }
        let dw0 = w0_pre - net.w[0];
        assert!(dw0 > 20, "expected 40s-old synapse 0 to be depressed (dw0={}), w1 {} -> {}", dw0, w1_pre, net.w[1]);
        assert!(net.w[1] >= w1_pre, "5s-old synapse 1 must be spared/boosted via centering ({} -> {})", w1_pre, net.w[1]);
    }

    #[test]
    fn hebb_learns_paired_association_without_reward() {
        let mut t = Tissue::new();
        t.set_k(TAG_K);
        // Three sensors S0(23), S1(24), S2(25) driving three hidden Kenyon cells H_A, H_B, H_C
        let sa = mk_cell(&mut t, 1, 23, 1024, 0);
        let sb = mk_cell(&mut t, 1, 24, 1024, 0);
        let sc = mk_cell(&mut t, 1, 25, 1024, 0);
        let ha = mk_cell(&mut t, 0, -1, 700, 4);
        let hb = mk_cell(&mut t, 0, -1, 700, 4);
        let hc = mk_cell(&mut t, 0, -1, 700, 4);
        t.add_syn(sa, ha, 600, 1, 0, -1, -1);
        t.add_syn(sb, hb, 600, 1, 0, -1, -1);
        t.add_syn(sc, hc, 600, 1, 0, -1, -1);
        // Plastic internal synapses A->B and A->C starting at equal w=100
        t.add_syn(ha, hb, 100, 1, 1, -1, -1);
        t.add_syn(ha, hc, 100, 1, 1, -1, -1);
        let mut p = Params::default();
        p.hebb_scale = 800.0;
        p.hebb_tau = 2.5;
        p.hebb_avg_tau = 30.0;
        p.hebb_decay = 0.5;
        let mut net = compile_net(&t, &p);
        let mut st = new_net_state(&net, 7);
        let mut rt = BrainRuntime::default();
        let cfg = PlasticityCfg { eta: 0.3, eta_slow: 0.0, eta_hebb: 0.5, wm_tau: 0.0, wm_gain: 0.0 };
        let k_ab = (0..net.e).find(|&k| net.pre[k] == ha && net.col[k] == hb).unwrap();
        let k_ac = (0..net.e).find(|&k| net.pre[k] == ha && net.col[k] == hc).unwrap();
        // 240s Phase 1 (dopa=0): lap every 16s; A at 0..1.2s, B at 1.5..2.7s, C at 8.5..9.7s
        for step in 0..(240 * 30) {
            let cyc = (step % (16 * 30)) as f64 * DT;
            let mut inp = [0.0f64; NIN];
            if cyc < 1.2 { inp[23] = 1.0; }
            else if (1.5..2.7).contains(&cyc) { inp[24] = 1.0; }
            else if (8.5..9.7).contains(&cyc) { inp[25] = 1.0; }
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        let w_ab = net.w[k_ab];
        let w_ac = net.w[k_ac];
        assert!(w_ab > 150 && w_ab < 2000, "paired A->B weight should grow cleanly: w_ab={}, w_ac={}", w_ab, w_ac);
        assert!(w_ab > w_ac + 60, "paired A->B ({}) must strongly exceed unpaired A->C ({})", w_ab, w_ac);
    }

    #[test]
    fn working_memory_sustains_slow_current() {
        let mut t = Tissue::new();
        t.set_k(TAG_K);
        let s0 = mk_cell(&mut t, 1, 23, 1024, 0);
        let h0 = mk_cell(&mut t, 0, -1, 700, 4);
        t.add_syn(s0, h0, 700, 1, 0, -1, -1);
        t.add_syn(h0, h0, 500, 1, 0, -1, -1);
        let mut p = Params::default();
        p.wm_max_tau = 20.0;
        p.wm_scale = 2.0;
        let mut net = compile_net(&t, &p);
        let mut st = new_net_state(&net, 3);
        let mut rt = BrainRuntime::default();
        let cfg = PlasticityCfg { eta: 0.0, eta_slow: 0.0, eta_hebb: 0.0, wm_tau: 10.0, wm_gain: 0.6 };
        let mut inp = [0.0f64; NIN];
        inp[23] = 1.0;
        for _ in 0..30 {
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        let islow_peak = st.islow[h0];
        assert!(islow_peak > 12.0, "islow should charge during input: {}", islow_peak);
        inp[23] = 0.0;
        for _ in 0..150 {
            run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p);
        }
        assert!(st.islow[h0] > islow_peak * 0.4, "islow decayed too fast after 5s with tau=10s: {} vs peak {}", st.islow[h0], islow_peak);
    }

    #[test]
    fn cmp_hab_stays_active_when_learning_off_or_frozen() {
        let run = |learn_scale: f64, eta: f64, eta_slow: f64| -> (f32, f32, f32, f32) {
            let mut t = Tissue::new();
            t.set_k(TAG_K);
            let s0 = mk_cell(&mut t, 1, 23, 1024, 0);
            let h_hab = mk_cell(&mut t, 0, -1, 300, 1);
            let h_ctrl = mk_cell(&mut t, 0, -1, 300, 2);
            t.cmp_hab[h_hab] = 0.5;
            t.cmp_hab[h_ctrl] = 0.0;
            let k_hab = t.syn.pre.len();
            t.add_syn(s0, h_hab, 600, 1, 1, -1, -1);
            let k_ctrl = t.syn.pre.len();
            t.add_syn(s0, h_ctrl, 600, 1, 1, -1, -1);
            let mut p = Params::default();
            p.learn_scale = learn_scale;
            p.elig_pre_only = true;
            let mut net = compile_net(&t, &p);
            let mut st = new_net_state(&net, 7);
            let mut rt = BrainRuntime::default();
            let cfg = PlasticityCfg { eta, eta_slow, eta_hebb: 0.0, wm_tau: 0.0, wm_gain: 0.0 };
            let mut inp = [0.0f64; NIN];
            inp[23] = 0.8;
            for _ in 0..30 {
                run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, -5.0, DT, &p);
            }
            let qi_hab = net.tis.iter().position(|&tk| tk == k_hab).unwrap();
            let qi_ctrl = net.tis.iter().position(|&tk| tk == k_ctrl).unwrap();
            (net.w0[qi_hab], net.wf[qi_hab], net.w0[qi_ctrl], net.wf[qi_ctrl])
        };
        // Case 1: learning_off (learn_scale = 0.0, nonzero eta/eta_slow & DA)
        let (w0_h, wf_h, w0_c, wf_c) = run(0.0, 0.05, 0.05);
        assert!(wf_h < w0_h - 1.0, "OFF: cmp_hab synapse must depress ({} -> {})", w0_h, wf_h);
        assert!((wf_c - w0_c).abs() < 1e-6, "OFF: non-habituating synapse must stay unchanged ({} -> {})", w0_c, wf_c);
        // Case 2: frozen-early (learn_scale > 0, eta = eta_slow = 0, nonzero DA)
        let (w0_h2, wf_h2, w0_c2, wf_c2) = run(4000.0, 0.0, 0.0);
        assert!(wf_h2 < w0_h2 - 1.0, "FRZ: cmp_hab synapse must depress ({} -> {})", w0_h2, wf_h2);
        assert!((wf_c2 - w0_c2).abs() < 1e-6, "FRZ: non-habituating synapse must stay unchanged ({} -> {})", w0_c2, wf_c2);
    }
}

#[cfg(test)]
mod bac_tests {
    use super::*;
    use crate::params::{DT, TAG_K};
    use crate::tissue::CellInit;
    fn mk(t: &mut Tissue, role: u8, io: i32, thr: i16) -> usize {
        let mut c = CellInit::default_cell(); c.role = role; c.io = io; c.thr = thr; c.mode = if role == 1 { 1 } else { 0 }; c.tx = 1; c.cyc = 0; t.add_cell(c)
    }
    /// batch rq4: BAC firing in the two-compartment integer LIF cell: soma input alone gives single spikes, tuft input
    /// alone (below twice the plateau threshold) nothing, both together plateaus and bursts (more spikes)
    #[test]
    fn bac_firing_coincidence_gives_bursts() {
        let run = |soma: f64, tuft: f64| -> (u32, u32) {
            let mut t = Tissue::new(); t.set_k(TAG_K);
            let s1 = mk(&mut t, 1, 23, 1024); let s2 = mk(&mut t, 1, 24, 1024); let pc = mk(&mut t, 0, -1, 900);
            t.ap_thr[pc] = 1500; t.ap_leak[pc] = 4; t.ap_cpl[pc] = 9; t.ap_win[pc] = 6; t.ap_len[pc] = 9; t.ap_drive[pc] = 400;
            t.add_syn(s1, pc, 700, 1, 0, -1, -1);
            t.add_syn(s2, pc, 900, 1, 0, -1, -1); *t.syn.ap.last_mut().unwrap() = 1;
            let p = Params::default();
            let mut net = compile_net(&t, &p); let mut st = new_net_state(&net, 3); let mut rt = BrainRuntime::default();
            let cfg = PlasticityCfg { eta: 0.0, eta_slow: 0.0, eta_hebb: 0.0, wm_tau: 0.0, wm_gain: 0.0 };
            let mut inp = [0.0f64; NIN]; inp[23] = soma; inp[24] = tuft;
            let mut spikes = 0u32;
            for _ in 0..300 { run_brain(&mut net, &mut st, &mut t, &mut rt, &inp, cfg, 0.0, DT, &p); spikes += st.cnt[pc] as u32; }
            (spikes, st.ap_count.get(pc).copied().unwrap_or(0))
        };
        let (s_soma, p_soma) = run(0.15, 0.0);
        let (s_tuft, p_tuft) = run(0.0, 0.3);
        let (s_both, p_both) = run(0.15, 0.3);
        eprintln!("BAC: soma only {} spikes ({} plateaus), tuft only {} spikes ({} plateaus), both {} spikes ({} plateaus)", s_soma, p_soma, s_tuft, p_tuft, s_both, p_both);
        assert!(s_tuft * 5 < s_soma.max(1), "tuft alone should barely drive the soma");
        assert!(p_both > p_soma, "coincidence should trigger plateaus");
        assert!(s_both as f64 > 1.3 * s_soma as f64, "plateaus should turn single spikes into bursts");
    }
}
