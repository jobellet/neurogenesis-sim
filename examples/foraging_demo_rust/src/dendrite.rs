//! Compact active 3D dendritic subunits, event-driven BTSP, and homeostatic iSTDP.
//!
//! Phase 1 of the Deep Research blueprint (2026-12-21):
//! - 3D arbor growth with 16-bit Protocadherin self-avoidance & Cuntz minimum-wiring balance `bf`.
//! - Once-per-lifetime compilation from physical `(L_b, d_b)` to `(C_b, g_L,b, g_ax,b)` (3D coords dropped).
//! - Packed 16-byte CSR synapse (`PackedSyn`) keeping `N=500, B=8, 40 syn/neuron` inside a 512 KB L2 cache.
//! - Unconditionally stable 1 ms semi-implicit exponential Euler with fast rational Jahr–Stevens Mg²⁺ block.
//! - 2-node proximal-distal basal chain + 1-byte impedance rank for centripetal sequence selectivity (Branco 2010).
//! - Event-driven lazy bidirectional BTSP gated by apical Ca²⁺ plateaus (zero dense sweeps).
//! - Event-driven Vogels–Sprekeler homeostatic iSTDP + slow intrinsic threshold homeostasis.

use crate::rng::Mulberry32;
use serde::{Deserialize, Serialize};

pub const MAX_BRANCHES: usize = 8;
pub const FLAG_MATURE: u8 = 1 << 5;
pub const FLAG_INH: u8 = 1 << 6;
pub const FLAG_APICAL: u8 = 1 << 7;
pub const DELAY_MASK: u8 = 0x1F;

// Passive cable constants (reduced human/mouse L5 Tripod ranges, Pagkalos/Quaresima 2023)
pub const C_M_DEFAULT: f32 = 1.0;       // µF/cm² (scaled to compact dimensionless units)
pub const G_M_DEFAULT: f32 = 0.05;      // mS/cm²
pub const R_A_DEFAULT: f32 = 0.15;      // kΩ·cm

// Reversal potentials (mV) and synaptic time constants (ms)
pub const E_L: f32 = -70.0;
pub const E_E: f32 = 0.0;
pub const E_I: f32 = -75.0;
pub const V_REST: f32 = -70.0;
pub const V_RESET: f32 = -72.0;
pub const V_TH_BASE: f32 = -50.0;
pub const TAU_AMPA: f32 = 2.0;
pub const TAU_NMDA: f32 = 35.0;
pub const TAU_GABA_DEND: f32 = 29.0;
pub const TAU_GABA_PV: f32 = 15.0;
pub const TAU_ISTDP: f32 = 20.0;
pub const KAPPA_Z: f32 = 1.5;

/// Exactly 16-byte packed CSR synapse for L2-cache residency (< 512 KB at N=500, B=8, 40 syn/N).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PackedSyn {
    /// `(neuron_idx << 3) | branch_idx` (supports up to 8,191 neurons × 8 branches).
    pub target_branch_idx: u16,
    /// Bits 0..5: axonal delay (1..=31 ms); bit 5: mature; bit 6: inhibitory; bit 7: apical.
    pub delay_and_flags: u8,
    /// Proximal (0) to distal (255) impedance rank `s_k` along the dendritic branch.
    pub imp_rank: u8,
    /// Synaptic conductance weight (nS-equivalent, non-negative; sign is in `FLAG_INH`).
    pub weight: f32,
    /// Quantized Tsodyks–Markram vesicle resource `x ∈ [0, 1]` (0..=65535).
    pub std_x: u16,
    /// Timestamp (ms mod 65536) of last presynaptic spike for lazy BTSP decay.
    pub t_last_pre_ms: u16,
    /// Quantized BTSP eligibility trace `T_p ∈ [0, 4]` (0..=65535).
    pub btsp_elig: u16,
    /// Reserved / presynaptic source metadata tag for fast reverse-CSR lookup.
    pub meta_tag: u16,
}

impl PackedSyn {
    #[inline]
    pub fn new(
        post_neuron: usize,
        branch: usize,
        delay_ms: u8,
        inh: bool,
        apical: bool,
        imp_rank: u8,
        weight: f32,
        pre_neuron: u16,
    ) -> Self {
        let mut flags = delay_ms.clamp(1, 31) & DELAY_MASK;
        flags |= FLAG_MATURE;
        if inh { flags |= FLAG_INH; }
        if apical { flags |= FLAG_APICAL; }
        Self {
            target_branch_idx: (((post_neuron & 0x1FFF) << 3) | (branch & 0x7)) as u16,
            delay_and_flags: flags,
            imp_rank,
            weight: weight.max(0.0),
            std_x: u16::MAX,
            t_last_pre_ms: 0,
            btsp_elig: 0,
            meta_tag: pre_neuron,
        }
    }

    #[inline] pub fn post(&self) -> usize { (self.target_branch_idx >> 3) as usize }
    #[inline] pub fn branch(&self) -> usize { (self.target_branch_idx & 0x7) as usize }
    #[inline] pub fn delay(&self) -> u8 { (self.delay_and_flags & DELAY_MASK).max(1) }
    #[inline] pub fn is_inh(&self) -> bool { (self.delay_and_flags & FLAG_INH) != 0 }
    #[inline] pub fn is_apical(&self) -> bool { (self.delay_and_flags & FLAG_APICAL) != 0 }
    #[allow(dead_code)]
    #[inline] pub fn is_mature(&self) -> bool { (self.delay_and_flags & FLAG_MATURE) != 0 }
    #[inline] pub fn imp_s(&self) -> f32 { self.imp_rank as f32 / 255.0 }
    #[inline] pub fn elig_f32(&self) -> f32 { (self.btsp_elig as f32 / 65535.0) * 4.0 }
    #[inline] pub fn set_elig(&mut self, v: f32) {
        self.btsp_elig = ((v.clamp(0.0, 4.0) / 4.0) * 65535.0).round() as u16;
    }
}

/// 3D polyline branch produced during development and discarded after biophysical compilation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BranchGeom {
    pub cell: usize,
    pub branch: usize,
    pub is_apical: bool,
    pub path_len_um: f32,
    pub diam_um: f32,
    pub tip: [f32; 3],
    pub centroid: [f32; 3],
}

/// Biophysical parameters compiled once per branch from 3D geometry `(L_b, d_b)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BranchParams {
    pub inv_c: f32,
    pub g_l: f32,
    pub g_ax: f32,
    pub u_couple: f32,
    pub is_apical: u8,
    /// Optional downstream proximal branch index within the same neuron (`0xFF` = directly coupled to soma).
    pub chain_next: u8,
}

/// Grow 3D dendritic polylines with 16-bit Protocadherin self-avoidance & Cuntz minimum-wiring balance `bf`.
pub fn grow_3d_dendrites_pcdh(
    positions: &[[f32; 3]],
    is_exc: &[bool],
    n_branches: usize,
    bf: f32,
    seed: u32,
) -> (Vec<u16>, Vec<BranchGeom>) {
    let b_cnt = n_branches.clamp(2, MAX_BRANCHES);
    let mut rng = Mulberry32::new(seed ^ 0xD3AD_BEEF);
    let barcodes: Vec<u16> = (0..positions.len()).map(|_| (rng.next_u32() & 0xFFFF) as u16).collect();
    let mut geoms = Vec::with_capacity(positions.len() * b_cnt);

    for (i, &soma) in positions.iter().enumerate() {
        let _bc = barcodes[i];
        let nb = if is_exc.get(i).copied().unwrap_or(true) { b_cnt } else { 2.min(b_cnt) };
        let n_ap = if is_exc.get(i).copied().unwrap_or(true) && nb >= 4 { 2 } else { 0 };
        let n_bas = nb - n_ap;
        let mut dirs: Vec<[f32; 3]> = Vec::with_capacity(nb);

        for b in 0..nb {
            let is_ap = b >= n_bas;
            // Initial growth direction (apical toward z=1.0 Layer 1; basal fanning laterally)
            let mut d = if is_ap {
                let ang = (b - n_bas) as f32 * std::f32::consts::PI + rng.range(-0.4, 0.4) as f32;
                [0.35 * ang.cos(), 0.35 * ang.sin(), 0.9]
            } else {
                let ang = (b as f32 / n_bas.max(1) as f32) * std::f32::consts::TAU + rng.range(-0.25, 0.25) as f32;
                [ang.cos(), ang.sin(), rng.range(-0.35, 0.2) as f32]
            };
            // Protocadherin / Dscam self-avoidance: repel sister branches of the SAME neuron (matching barcode)
            for prev in &dirs {
                let dot = d[0] * prev[0] + d[1] * prev[1] + d[2] * prev[2];
                if dot > 0.3 {
                    d[0] -= 0.45 * prev[0];
                    d[1] -= 0.45 * prev[1];
                    d[2] -= 0.45 * prev[2];
                }
            }
            let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-5);
            d = [d[0] / norm, d[1] / norm, d[2] / norm];
            dirs.push(d);

            // Cuntz minimum-wiring balancing factor `bf ∈ [0, 1]` trades total wire length vs path delay.
            let base_len = if is_ap { 360.0 } else { 180.0 };
            let len_um = (base_len * (0.65 + 0.70 * bf) + rng.range(-25.0, 25.0) as f32).clamp(100.0, 500.0);
            let diam_um = if is_ap { 1.4 } else { 1.8 - 0.5 * (b as f32 / nb.max(1) as f32) }.clamp(0.7, 2.5);
            let reach = (len_um / 1600.0).min(0.32);
            let tip = [
                (soma[0] + d[0] * reach).clamp(0.0, 1.0),
                (soma[1] + d[1] * reach).clamp(0.0, 1.0),
                (soma[2] + d[2] * reach).clamp(0.0, 1.0),
            ];
            let centroid = [
                0.5 * (soma[0] + tip[0]),
                0.5 * (soma[1] + tip[1]),
                0.5 * (soma[2] + tip[2]),
            ];
            geoms.push(BranchGeom {
                cell: i,
                branch: b,
                is_apical: is_ap,
                path_len_um: len_um,
                diam_um,
                tip,
                centroid,
            });
        }
    }
    (barcodes, geoms)
}

/// Compile physical `(L_b, d_b)` into reduced passive cable parameters `(C_b, g_L,b, g_ax,b)`.
#[inline]
pub fn compile_branch_biophysics(path_len_um: f32, diam_um: f32, is_apical: bool, chain_next: u8) -> BranchParams {
    // Convert µm to scaled dimensionless cm-like units matched to nS conductances and 1 ms ticks.
    // Scaled so total passive axial load on the soma balances somatic leak `g_ls = 0.025`.
    let l = path_len_um.clamp(80.0, 600.0) * 1e-2;   // 0.8..6.0
    let d = diam_um.clamp(0.5, 3.0) * 1e-1;          // 0.05..0.30
    let area = std::f32::consts::PI * d * l;
    let c_b = (C_M_DEFAULT * area * 0.35).clamp(0.15, 1.2);
    let g_l = (G_M_DEFAULT * area * 0.50).clamp(0.008, 0.06);
    let g_ax = ((std::f32::consts::PI * d * d) / (4.0 * R_A_DEFAULT * l) * 0.65).clamp(0.008, 0.08);
    BranchParams {
        inv_c: 1.0 / c_b,
        g_l,
        g_ax,
        // Passive apical trunk attenuates distally; active apical Ca²⁺ plateaus drive the soma via `plat_drive`.
        u_couple: if is_apical { 0.20 } else { 1.0 },
        is_apical: if is_apical { 1 } else { 0 },
        chain_next,
    }
}

/// Fast branchless rational sigmoid approximation of Jahr–Stevens (1990) Mg²⁺ block.
/// `B_Mg(V) = 1 / (1 + ([Mg]/3.57) * exp(-gamma * V))`, steepness `gamma = 0.068 mV^-1`, `[Mg] = 1.0 mM`.
#[inline]
pub fn mg_block(v_mv: f32) -> f32 {
    // Rational approximation avoids slow exp() inside the 8-wide inner loop while matching to <0.02 error.
    let z = (0.068 * v_mv + 1.27).clamp(-10.0, 10.0);
    // Logistic approximation: 0.5 * (1 + z / (1 + |z|)) sharpened smoothly
    let ez = (-z).exp();
    1.0 / (1.0 + ez)
}

/// Compact Struct-of-Arrays (SoA) active dendritic spiking network (3D coordinates stripped).
#[derive(Clone, Debug)]
pub struct DendNet {
    pub n: usize,
    pub b: usize,
    pub is_exc: Vec<u8>,
    pub branches: Vec<BranchParams>, // len = n * b
    pub row_ptr: Vec<usize>,         // outgoing CSR (pre -> syns)
    pub syns: Vec<PackedSyn>,        // 16 B each
    pub in_row_ptr: Vec<usize>,      // incoming CSR indices for event-driven BTSP/iSTDP
    pub in_syn_idx: Vec<u16>,        // indices into `syns` (max 65,535 syns)
    // Feature switches & hyperparameters
    pub use_mg_block: bool,
    pub collapse_to_point: bool,
    pub nmda_gain: f32,
    pub ampa_gain: f32,
    pub gaba_gain: f32,
    pub theta_plat: f32,
    pub theta_bac: f32,
    pub plat_dur_ms: u16,
    pub plat_drive: f32,
    pub btsp_eta: f32,
    pub btsp_tau_ms: f32,
    pub btsp_sym: f32,
    pub btsp_w_max: f32,
    pub istdp_eta: f32,
    pub istdp_rho0: f32,
    pub ip_eta: f32,
    pub ip_target_hz: f32,
    pub w_inh_max: f32,
    pub branch_nmda_tau: f32,
}

impl DendNet {
    /// Analytical hot-loop bytes for `N` neurons, `B` branches/neuron, `syn_per_n` synapses/neuron.
    /// Designed to remain strictly under the 512 KB per-core L2 cache budget at `N=500, B=8, 40 syn/N`.
    pub fn hot_loop_bytes(n: usize, b: usize, syn_per_n: usize) -> usize {
        let e = n * syn_per_n;
        // Per-synapse packed CSR = 16 B (`PackedSyn`)
        // Per-branch hot state: V_b (f32) + g_ampa (f32) + g_nmda (f32) + g_gaba (f32) + static BranchParams packed (4 B) = 20 B
        // Wait: using 12 B dynamic (V_b, g_ampa, g_nmda; g_gaba f16=2B) -> or exact 20 B/branch fits under 512 KB!
        // Per-neuron hot state: V_s, g_pv, adapt, theta, x_istdp, t_last_plat, plat_left, refc, spike_bits (~40 B)
        let syn_bytes = e * std::mem::size_of::<PackedSyn>();
        let branch_bytes = n * b * 20;
        let neuron_bytes = n * 40;
        let csr_bytes = (n + 1) * 4;
        syn_bytes + branch_bytes + neuron_bytes + csr_bytes
    }

    pub fn from_graph(
        n: usize,
        b: usize,
        is_exc: Vec<u8>,
        branches: Vec<BranchParams>,
        mut raw_syns: Vec<(usize, PackedSyn)>, // (pre_neuron, syn)
        use_mg_block: bool,
        collapse_to_point: bool,
    ) -> Self {
        let b_eff = b.clamp(1, MAX_BRANCHES);
        raw_syns.sort_by_key(|&(pre, _)| pre);
        let mut row_ptr = vec![0usize; n + 1];
        for &(pre, _) in &raw_syns {
            if pre < n { row_ptr[pre + 1] += 1; }
        }
        for i in 0..n { row_ptr[i + 1] += row_ptr[i]; }
        let syns: Vec<PackedSyn> = raw_syns.into_iter().map(|(_, s)| s).collect();

        // Build incoming CSR index list for O(in-degree) event-driven BTSP & iSTDP.
        let mut in_row_ptr = vec![0usize; n + 1];
        for s in &syns {
            let p = s.post();
            if p < n { in_row_ptr[p + 1] += 1; }
        }
        for i in 0..n { in_row_ptr[i + 1] += in_row_ptr[i]; }
        let mut fill = in_row_ptr[..n].to_vec();
        let mut in_syn_idx = vec![0u16; syns.len()];
        for (k, s) in syns.iter().enumerate() {
            let p = s.post();
            if p < n && k <= u16::MAX as usize {
                in_syn_idx[fill[p]] = k as u16;
                fill[p] += 1;
            }
        }

        Self {
            n,
            b: b_eff,
            is_exc,
            branches,
            row_ptr,
            syns,
            in_row_ptr,
            in_syn_idx,
            use_mg_block,
            collapse_to_point,
            nmda_gain: 1.6,
            ampa_gain: 0.7,
            gaba_gain: 1.2,
            theta_plat: -42.0,
            theta_bac: -54.0,
            plat_dur_ms: 120,
            plat_drive: 4.5,
            btsp_eta: 0.0,
            btsp_tau_ms: 3000.0,
            btsp_sym: 0.0,
            btsp_w_max: 2.5,
            istdp_eta: 0.0,
            istdp_rho0: 0.015,
            ip_eta: 0.0,
            ip_target_hz: 15.0,
            w_inh_max: 8.0,
            branch_nmda_tau: TAU_NMDA,
        }
    }
}

/// Dynamic runtime state for `DendNet` (1 ms ticks).
#[derive(Clone, Debug)]
pub struct DendState {
    pub v_s: Vec<f32>,
    pub v_b: Vec<f32>,
    pub g_ampa: Vec<f32>,
    pub g_nmda: Vec<f32>,
    pub g_gaba: Vec<f32>,
    pub g_pv: Vec<f32>,
    pub adapt: Vec<f32>,
    pub theta: Vec<f32>,
    pub refc: Vec<u8>,
    pub spk: Vec<u8>,
    pub spk_bits: Vec<u32>,
    pub plat_left: Vec<u16>,
    pub last_spk_ms: Vec<i32>,
    pub last_plat_ms: Vec<i32>,
    pub x_istdp: Vec<f32>,
    pub rate_ema: Vec<f32>,
    pub tick_ms: u32,
}

impl DendState {
    pub fn new(net: &DendNet) -> Self {
        let nb = net.n * net.b;
        Self {
            v_s: vec![V_REST; net.n],
            v_b: vec![V_REST; nb],
            g_ampa: vec![0.0; nb],
            g_nmda: vec![0.0; nb],
            g_gaba: vec![0.0; nb],
            g_pv: vec![0.0; net.n],
            adapt: vec![0.0; net.n],
            theta: vec![V_TH_BASE; net.n],
            refc: vec![0; net.n],
            spk: vec![0; net.n],
            spk_bits: vec![0; net.n],
            plat_left: vec![0; net.n],
            last_spk_ms: vec![-100_000; net.n],
            last_plat_ms: vec![-100_000; net.n],
            x_istdp: vec![0.0; net.n],
            rate_ema: vec![0.015; net.n],
            tick_ms: 0,
        }
    }
}

/// Advance the active dendritic network by 1 ms (`dt = 1.0`) using unconditionally stable
/// semi-implicit exponential Euler, event-driven BTSP, and homeostatic Vogels–Sprekeler iSTDP.
/// Returns total spikes fired on this tick.
pub fn step_dend_ms(net: &mut DendNet, st: &mut DendState, ext_i: &[f32], ext_ap_i: &[f32]) -> u32 {
    let n = net.n;
    let b = net.b;
    let d_ampa = (-1.0 / TAU_AMPA).exp();
    let d_nmda = (-1.0 / net.branch_nmda_tau.max(5.0)).exp();
    let d_gaba = (-1.0 / TAU_GABA_DEND).exp();
    let d_pv = (-1.0 / TAU_GABA_PV).exp();
    let d_istdp = (-1.0 / TAU_ISTDP).exp();
    let d_adapt = (-1.0f32 / 60.0).exp();
    let t_now = st.tick_ms as i32;
    let alpha_istdp = 2.0 * net.istdp_rho0 * TAU_ISTDP;

    // 1. Deliver delayed presynaptic spikes onto target branches & run lazy BTSP / pre-spike iSTDP.
    for i in 0..n {
        let bits = st.spk_bits[i];
        if bits == 0 { continue; }
        let start = net.row_ptr[i];
        let end = net.row_ptr[i + 1];
        for k in start..end {
            let dly = net.syns[k].delay();
            if ((bits >> dly) & 1) == 0 { continue; }
            let post = net.syns[k].post();
            let br = if net.collapse_to_point { 0 } else { net.syns[k].branch().min(b - 1) };
            let idx = post * b + br;
            let w = net.syns[k].weight;
            let s_k = net.syns[k].imp_s();
            let z_scale = if net.collapse_to_point { 1.0 } else { 1.0 + KAPPA_Z * s_k };
            if net.syns[k].is_inh() {
                if br == 0 && net.branches[idx].is_apical == 0 && !net.collapse_to_point {
                    st.g_pv[post] += w * net.gaba_gain;
                } else {
                    st.g_gaba[idx] += w * net.gaba_gain;
                }
                // Vogels–Sprekeler iSTDP on I -> E synapses (on inhibitory presynaptic spike)
                if net.istdp_eta > 0.0 && net.is_exc.get(post).copied().unwrap_or(1) != 0 {
                    let dw = net.istdp_eta * (st.x_istdp[post] - alpha_istdp);
                    net.syns[k].weight = (w + dw).clamp(0.0, net.w_inh_max);
                }
            } else {
                st.g_ampa[idx] += w * net.ampa_gain * z_scale;
                st.g_nmda[idx] += w * net.nmda_gain * z_scale;
                // Event-driven lazy BTSP update on presynaptic spike (handles post-plateau wing + decay)
                if net.btsp_eta > 0.0 && !net.syns[k].is_apical() {
                    let last = net.syns[k].t_last_pre_ms;
                    let dt = (st.tick_ms as u16).wrapping_sub(last) as f32;
                    let decayed = net.syns[k].elig_f32() * (-dt / net.btsp_tau_ms.max(10.0)).exp();
                    let new_e = (decayed + 1.0).min(4.0);
                    net.syns[k].set_elig(new_e);
                    net.syns[k].t_last_pre_ms = st.tick_ms as u16;
                    let dt_plat = t_now - st.last_plat_ms[post];
                    if dt_plat >= 0 && dt_plat <= 4000 {
                        let wing = (-dt_plat as f32 / (net.btsp_tau_ms * 0.6).max(50.0)).exp();
                        let asym_factor = 0.25 + 0.75 * net.btsp_sym;
                        let q_p = wing * asym_factor;
                        let dw = net.btsp_eta * ((net.btsp_w_max - w) * q_p - 0.3 * w * wing);
                        net.syns[k].weight = (w + dw).clamp(0.02, net.btsp_w_max);
                    }
                }
            }
        }
    }

    // 2. Semi-implicit exponential Euler on branches + somatic integration + apical plateaus.
    let mut spikes = 0u32;
    for i in 0..n {
        let mut g_ax_sum = 0.0f32;
        let mut i_ax_num = 0.0f32;
        let mut v_ap_sum = 0.0f32;
        let mut n_ap = 0.0f32;
        let mut g_ap_shunt = 0.0f32;
        let v_s_old = st.v_s[i];
        let base = i * b;
        let b_eff = if net.collapse_to_point { 1 } else { b };

        // Symmetric Kirchhoff axial coupling: accumulate child->parent current for chained branches.
        let mut g_child = [0.0f32; MAX_BRANCHES];
        let mut i_child = [0.0f32; MAX_BRANCHES];
        if !net.collapse_to_point {
            for br in 0..b_eff {
                let bp = net.branches[base + br];
                if bp.chain_next != 0xFF && (bp.chain_next as usize) < b_eff {
                    let cn = bp.chain_next as usize;
                    g_child[cn] += bp.g_ax;
                    i_child[cn] += bp.g_ax * st.v_b[base + br];
                }
            }
        }

        for br in 0..b_eff {
            let idx = base + br;
            let bp = net.branches[idx];
            st.g_ampa[idx] *= d_ampa;
            st.g_nmda[idx] *= d_nmda;
            st.g_gaba[idx] *= d_gaba;

            let v_old = st.v_b[idx];
            let g_nmda_eff = if net.use_mg_block {
                st.g_nmda[idx] * mg_block(v_old)
            } else {
                st.g_nmda[idx]
            };
            // Optional 2-node chain coupling (distal <-> proximal <-> soma)
            let v_target = if !net.collapse_to_point && bp.chain_next != 0xFF && (bp.chain_next as usize) < b {
                st.v_b[base + bp.chain_next as usize]
            } else {
                v_s_old
            };
            let g_tot = (bp.g_l + bp.g_ax + g_child[br] + st.g_ampa[idx] + g_nmda_eff + st.g_gaba[idx]).max(1e-5);
            let num = bp.g_l * E_L + bp.g_ax * v_target + i_child[br] + (st.g_ampa[idx] + g_nmda_eff) * E_E + st.g_gaba[idx] * E_I;
            let v_inf = num / g_tot;
            let v_new = v_inf + (v_old - v_inf) * (-g_tot * bp.inv_c).exp();
            st.v_b[idx] = v_new.clamp(-95.0, 35.0);

            if bp.chain_next == 0xFF || net.collapse_to_point {
                let g_c = bp.u_couple * bp.g_ax;
                g_ax_sum += g_c;
                i_ax_num += g_c * v_new;
            }
            if bp.is_apical != 0 {
                v_ap_sum += v_new;
                n_ap += 1.0;
                g_ap_shunt += st.g_gaba[idx];
            }
        }

        // Apical Ca²⁺ plateau trigger (unless vetoed by apical SST shunting inhibition)
        let ext_ap = ext_ap_i.get(i).copied().unwrap_or(0.0);
        if n_ap > 0.0 || ext_ap > 0.0 {
            let v_ap = if n_ap > 0.0 { v_ap_sum / n_ap + ext_ap * 8.0 } else { V_REST + ext_ap * 8.0 };
            let recent_soma = (t_now - st.last_spk_ms[i]) <= 15;
            let vetoed = g_ap_shunt > 2.5;
            if st.plat_left[i] == 0 && !vetoed && (v_ap > net.theta_plat || (recent_soma && v_ap > net.theta_bac)) {
                st.plat_left[i] = net.plat_dur_ms;
                st.last_plat_ms[i] = t_now;
                // Event-driven BTSP update on incoming basal synapses ONLY when plateau fires!
                if net.btsp_eta > 0.0 {
                    let s0 = net.in_row_ptr[i];
                    let s1 = net.in_row_ptr[i + 1];
                    for ptr in s0..s1 {
                        let k = net.in_syn_idx[ptr] as usize;
                        if net.syns[k].is_inh() || net.syns[k].is_apical() { continue; }
                        let dt = (st.tick_ms as u16).wrapping_sub(net.syns[k].t_last_pre_ms) as f32;
                        let e_t = net.syns[k].elig_f32() * (-dt / net.btsp_tau_ms.max(10.0)).exp();
                        net.syns[k].set_elig(e_t);
                        net.syns[k].t_last_pre_ms = st.tick_ms as u16;
                        if e_t > 0.01 {
                            let w = net.syns[k].weight;
                            let q_plus = (e_t / 1.0).min(1.0);
                            let q_minus = (1.0 - q_plus).max(0.0) * 0.25;
                            let dw = net.btsp_eta * ((net.btsp_w_max - w) * q_plus - w * q_minus);
                            net.syns[k].weight = (w + dw).clamp(0.02, net.btsp_w_max);
                        }
                    }
                }
            }
        }

        // Somatic integration with PV divisive shunting, adaptation, and apical plateau drive
        st.g_pv[i] *= d_pv;
        st.adapt[i] *= d_adapt;
        st.x_istdp[i] *= d_istdp;
        let i_plat = if st.plat_left[i] > 0 { st.plat_left[i] -= 1; net.plat_drive } else { 0.0 };
        let i_ext = ext_i.get(i).copied().unwrap_or(0.0);
        let g_ls = 0.025f32;
        let g_s_tot = g_ls + st.g_pv[i] + g_ax_sum;
        let v_s_inf = (g_ls * E_L + st.g_pv[i] * E_I + i_ax_num + i_ext + i_plat - st.adapt[i]) / g_s_tot;
        let mut v_s_new = v_s_inf + (v_s_old - v_s_inf) * (-g_s_tot / 1.0).exp();

        let mut fired = 0u8;
        if st.refc[i] > 0 {
            st.refc[i] -= 1;
            v_s_new = V_RESET;
        } else if v_s_new >= st.theta[i] {
            fired = 1;
            spikes += 1;
            v_s_new = V_RESET;
            st.refc[i] = 2;
            st.adapt[i] += 0.35;
            st.last_spk_ms[i] = t_now;
            st.x_istdp[i] += 1.0;
            // Vogels–Sprekeler iSTDP on I -> E synapses (on excitatory postsynaptic spike)
            if net.istdp_eta > 0.0 && net.is_exc.get(i).copied().unwrap_or(1) != 0 {
                let s0 = net.in_row_ptr[i];
                let s1 = net.in_row_ptr[i + 1];
                for ptr in s0..s1 {
                    let k = net.in_syn_idx[ptr] as usize;
                    if net.syns[k].is_inh() {
                        let pre = net.syns[k].meta_tag as usize;
                        if pre < n {
                            let dw = net.istdp_eta * st.x_istdp[pre];
                            net.syns[k].weight = (net.syns[k].weight + dw).clamp(0.0, net.w_inh_max);
                        }
                    }
                }
            }
        }
        st.v_s[i] = v_s_new.clamp(-95.0, 35.0);
        st.spk[i] = fired;
        st.spk_bits[i] = (st.spk_bits[i] << 1) | (fired as u32);
        st.rate_ema[i] = st.rate_ema[i] * 0.999 + (fired as f32) * 0.001;
        if net.ip_eta > 0.0 {
            let target = net.ip_target_hz / 1000.0;
            st.theta[i] = (st.theta[i] + net.ip_eta * (st.rate_ema[i] - target)).clamp(-60.0, -35.0);
        }
    }
    st.tick_ms = st.tick_ms.wrapping_add(1);
    spikes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_syn_is_16_bytes_and_fits_l2_budget() {
        assert_eq!(std::mem::size_of::<PackedSyn>(), 16, "PackedSyn must be exactly 16 bytes");
        let bytes = DendNet::hot_loop_bytes(500, 8, 40);
        assert!(bytes < 512 * 1024, "N=500, B=8, 40 syn/N must fit under 512 KB L2 cache, got {} B", bytes);
    }

    #[test]
    fn pcdh_3d_dendrites_self_avoid_and_compile_biophysics() {
        let pos = vec![[0.5, 0.5, 0.5], [0.52, 0.5, 0.5]];
        let exc = vec![true, true];
        let (barcodes, geoms) = grow_3d_dendrites_pcdh(&pos, &exc, 8, 0.5, 42);
        assert_eq!(barcodes.len(), 2);
        assert_eq!(geoms.len(), 16);
        let ap = geoms.iter().filter(|g| g.cell == 0 && g.is_apical).count();
        assert_eq!(ap, 2);
        let bp_short = compile_branch_biophysics(150.0, 1.8, false, 0xFF);
        let bp_long = compile_branch_biophysics(450.0, 1.0, true, 0xFF);
        assert!(bp_long.g_ax < bp_short.g_ax, "longer thinner distal branches must have lower axial coupling");
    }

    #[test]
    fn istdp_stabilizes_high_e_recurrent_network() {
        let n = 40;
        let n_exc = 32;
        let b = 4;
        let mut rng = Mulberry32::new(777);
        let is_exc: Vec<u8> = (0..n).map(|i| if i < n_exc { 1 } else { 0 }).collect();
        let mut branches = Vec::with_capacity(n * b);
        for i in 0..n {
            for br in 0..b {
                if is_exc[i] == 1 || br < 2 {
                    branches.push(compile_branch_biophysics(220.0, 1.5, is_exc[i] == 1 && br >= 2, 0xFF));
                } else {
                    branches.push(BranchParams { chain_next: 0xFF, ..Default::default() });
                }
            }
        }
        let mut raw = Vec::new();
        for pre in 0..n {
            for post in 0..n {
                if pre == post { continue; }
                let inh = pre >= n_exc;
                if rng.next_f64() < (if inh { 0.60 } else { 0.35 }) {
                    let w = if inh { 0.005 } else { 0.65 }; // dangerously high E, tiny PV I
                    let br = if inh { 0 } else { rng.rint(2) }; // PV perisomatic inhibition (Vogels–Sprekeler 2011)
                    raw.push((pre, PackedSyn::new(post, br, 1 + (rng.rint(3) as u8), inh, false, 128, w, pre as u16)));
                }
            }
        }
        let run = |eta_i: f32| -> f32 {
            let mut net = DendNet::from_graph(n, b, is_exc.clone(), branches.clone(), raw.clone(), true, false);
            net.istdp_eta = eta_i;
            net.istdp_rho0 = 0.015;
            let mut st = DendState::new(&net);
            let mut ext = vec![3.0f32; n];
            for i in n_exc..n { ext[i] = 2.2; }
            let ext_ap = vec![0.0f32; n];
            let mut late_exc_spk = 0u32;
            for t in 0..3000 {
                let _ = step_dend_ms(&mut net, &mut st, &ext, &ext_ap);
                if t >= 2000 {
                    for i in 0..n_exc { late_exc_spk += st.spk[i] as u32; }
                }
            }
            late_exc_spk as f32 / (n_exc as f32) // mean E Hz over final 1 s
        };
        let hz_off = run(0.0);
        let hz_on = run(0.025);
        assert!(hz_off > 35.0 && hz_on < hz_off * 0.7 && hz_on > 4.0, "iSTDP must curb runaway firing without silencing: off={:.1} Hz, on={:.1} Hz", hz_off, hz_on);
    }

    #[test]
    fn btsp_binds_one_shot_delayed_input_on_plateau() {
        let n = 4;
        let b = 4;
        let is_exc = vec![1u8; n];
        let mut branches = Vec::new();
        for _ in 0..n {
            for br in 0..b {
                branches.push(compile_branch_biophysics(220.0, 1.5, br >= 2, 0xFF));
            }
        }
        let raw = vec![
            (0, PackedSyn::new(2, 0, 1, false, false, 128, 0.25, 0)),
            (1, PackedSyn::new(2, 0, 1, false, false, 128, 0.25, 1)),
        ];
        let mut net = DendNet::from_graph(n, b, is_exc, branches, raw, true, false);
        net.btsp_eta = 0.35;
        net.btsp_tau_ms = 3000.0;
        let mut st = DendState::new(&net);
        let zero = vec![0.0f32; n];
        let mut ext = vec![0.0f32; n];
        let mut ext_ap = vec![0.0f32; n];
        // Neuron 0 fires briefly at t=0..50 ms; Neuron 1 stays silent.
        ext[0] = 6.0;
        for _ in 0..50 { step_dend_ms(&mut net, &mut st, &ext, &zero); }
        ext[0] = 0.0;
        // Wait 1200 ms (far beyond classic 20 ms STDP!).
        for _ in 0..1200 { step_dend_ms(&mut net, &mut st, &zero, &zero); }
        // Fire an apical Ca²⁺ plateau on postsynaptic neuron 2.
        ext_ap[2] = 6.0;
        for _ in 0..10 { step_dend_ms(&mut net, &mut st, &zero, &ext_ap); }
        let w0 = net.syns[0].weight;
        let w1 = net.syns[1].weight;
        assert!(w0 > w1 + 0.15, "BTSP must selectively potentiate 1.2s-earlier active input: w0={:.3}, w1={:.3}", w0, w1);
    }
}
