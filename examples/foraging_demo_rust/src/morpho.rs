//! Bounded Recursive Lineage-GRN Developmental Engine with Maternal Pre-Pattern,
//! Triple-Braked Self-Termination, Notch–Delta Mosaics, and DDC Module Duplication.
//!
//! Phase 1 of the Deep Research blueprint (2026-12-21):
//! - Option A (Kerstjens–Douglas–Zador familial address space + Bauer 2014/2021 mitotic clock
//!   + Hippo/YAP local crowding brake + Doe 2017 TTF asymmetric cascade + Collier 1996 Notch–Delta
//!   + Montero 2026 maternal pre-pattern + Kebschull/Force DDC `duplicate_module`).
//! - Guarantees zero infinite loops (`gamma_step < 1`, `gamma_div <= 0.88`, `MAX_DEV_STEPS = 32`)
//!   and zero 0-cell collapses (`MIN_SYM_STEPS = 2`).

use crate::dendrite::{compile_branch_biophysics, grow_3d_dendrites_pcdh, BranchParams, DendNet, PackedSyn};
use crate::rng::Mulberry32;
use serde::{Deserialize, Serialize};

pub const G_DIM: usize = 8;
pub const MAX_DEV_STEPS: usize = 32;
pub const MIN_SYM_STEPS: usize = 2;

/// Cell-type identity assigned autonomously by Notch–Delta lateral inhibition & TTF layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellSubtype {
    Pyr, // Excitatory pyramidal
    Pv,  // Perisomatic fast-spiking inhibitory (divisive gain)
    Sst, // Dendrite-targeting inhibitory (branch gate / plateau veto)
    Vip, // Disinhibitory (targets SST)
}

/// Core Regulatory Complex (CoRC) developmental module supporting atomic DDC duplication.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MorphoModule {
    pub id: u16,
    /// Cis-regulatory promoter matching maternal 4-axis field `(AP, DV, ML, laminar)`.
    pub promoter: [f32; 4],
    pub promoter_bias: f32,
    /// Compact GRN update weights from maternal axes -> latent TF vector.
    pub grn_maternal: [[f32; 4]; G_DIM],
    /// Monotonic mitotic clock parameters (hard-clamped in physics for guaranteed termination).
    pub gamma_step: f32,   // clamped to [0.85, 0.98]
    pub gamma_div: f32,    // clamped to [0.45, 0.88]
    pub theta_exit: f32,   // clamped to [0.05, 0.50]
    pub rho_max: f32,      // Hippo/YAP local crowding brake
    pub sym_phase_steps: usize,
    pub radial_migrate: f32,
    /// Notch–Delta threshold tuning E/I mosaic ratio.
    pub notch_k: f32,
    /// Dendritic morphology & plasticity genes.
    pub n_branches: usize,
    pub bf: f32,           // Cuntz minimum-wiring balance factor
    pub apical_gain: f32,
    pub btsp_eta: f32,
    pub btsp_sym: f32,
    pub istdp_eta: f32,
    /// SynaptoGen-like ancestral-signature affinity bias (self vs sister modules).
    pub self_affinity: f32,
    pub motor_out_gain: f32,
    /// Target module IDs retained reciprocally after DDC duplication.
    pub sister_links: Vec<u16>,
}

impl MorphoModule {
    pub fn default_root() -> Self {
        Self {
            id: 0,
            promoter: [0.2, 0.2, 0.2, 0.2],
            promoter_bias: 0.0,
            grn_maternal: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.5, -0.5, 0.0, 0.0],
                [0.0, 0.5, -0.5, 0.0],
                [0.5, 0.0, 0.0, -0.5],
                [-0.3, 0.3, 0.3, 0.0],
            ],
            gamma_step: 0.94,
            gamma_div: 0.78,
            theta_exit: 0.22,
            rho_max: 6.0,
            sym_phase_steps: 3,
            radial_migrate: 0.14,
            notch_k: 0.45,
            n_branches: 4,
            bf: 0.5,
            apical_gain: 1.0,
            btsp_eta: 0.05,
            btsp_sym: 0.3,
            istdp_eta: 0.015,
            self_affinity: 0.8,
            motor_out_gain: 1.0,
            sister_links: Vec::new(),
        }
    }

    /// Enforce physical safety clamps so no mutation can create an infinite developmental loop.
    pub fn clamp_safe(&mut self) {
        self.gamma_step = self.gamma_step.clamp(0.85, 0.98);
        self.gamma_div = self.gamma_div.clamp(0.45, 0.88);
        self.theta_exit = self.theta_exit.clamp(0.05, 0.50);
        self.rho_max = self.rho_max.clamp(1.5, 20.0);
        self.sym_phase_steps = self.sym_phase_steps.clamp(MIN_SYM_STEPS, 6);
        self.radial_migrate = self.radial_migrate.clamp(0.02, 0.35);
        self.notch_k = self.notch_k.clamp(0.15, 0.95);
        self.n_branches = if self.n_branches >= 6 { 8 } else { 4 };
        self.bf = self.bf.clamp(0.0, 1.0);
        self.istdp_eta = self.istdp_eta.clamp(0.0, 0.1);
        self.btsp_eta = self.btsp_eta.clamp(0.0, 0.5);
        self.btsp_sym = self.btsp_sym.clamp(0.0, 1.0);
    }

    /// Perturb a module with a random single-point mutation.
    pub fn mutate_one(&mut self, rng: &mut Mulberry32) {
        match rng.rint(9) {
            0 => self.gamma_div += rng.range(-0.08, 0.08) as f32,
            1 => self.theta_exit += rng.range(-0.08, 0.08) as f32,
            2 => self.rho_max += rng.range(-1.5, 1.5) as f32,
            3 => self.notch_k += rng.range(-0.12, 0.12) as f32,
            4 => self.bf += rng.range(-0.2, 0.2) as f32,
            5 => self.btsp_eta += rng.range(-0.06, 0.06) as f32,
            6 => self.istdp_eta += rng.range(-0.008, 0.008) as f32,
            7 => { let k = rng.rint(4); self.promoter[k] += rng.range(-0.3, 0.3) as f32; }
            _ => self.radial_migrate += rng.range(-0.05, 0.05) as f32,
        }
        self.clamp_safe();
    }
}

/// Atomic DDC subfunctionalization mutation: clone `M_k -> M_k'`, shift spatial promoter
/// orthogonally to populate an adjacent 3D domain, retain reciprocal sister wiring,
/// and initialize direct motor output weakly so the ancestral reflex is never disrupted.
pub fn duplicate_module(modules: &mut Vec<MorphoModule>, k: usize, rng: &mut Mulberry32) -> Option<u16> {
    if modules.is_empty() || k >= modules.len() || modules.len() >= 16 {
        return None;
    }
    let next_id = modules.iter().map(|m| m.id).max().unwrap_or(0) + 1;
    let mut copy = modules[k].clone();
    copy.id = next_id;
    let axis = rng.rint(3);
    copy.promoter[axis] += if rng.next_f64() < 0.5 { 0.45 } else { -0.45 };
    copy.promoter_bias -= 0.05;
    copy.motor_out_gain *= 0.15;
    let parent_id = modules[k].id;
    copy.sister_links = vec![parent_id];
    modules[k].sister_links.push(next_id);
    copy.clamp_safe();
    modules.push(copy);
    Some(next_id)
}

#[derive(Clone, Debug)]
pub struct MorphoCell {
    pub pos: [f32; 3],
    pub lin_addr: [f32; G_DIM],
    pub tf: [f32; G_DIM],
    pub prolif_pot: f32,
    pub ttf_stage: u8,
    pub delta: f32,
    pub notch: f32,
    pub post_mitotic: bool,
    pub module_id: u16,
    pub subtype: CellSubtype,
}

/// Developed brain returned by `develop_lineage_grn`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct MorphoTissue {
    pub cells: Vec<MorphoCell>,
    #[allow(dead_code)]
    pub barcodes: Vec<u16>,
    pub net: DendNet,
    pub dev_steps_run: usize,
    pub n_exc: usize,
    pub n_pv: usize,
    pub n_sst: usize,
    pub n_vip: usize,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}

#[inline]
fn maternal_prepattern(pos: [f32; 3]) -> [f32; 4] {
    [pos[0], pos[1], pos[2], 1.0 - pos[2]]
}

#[inline]
fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn select_module(modules: &[MorphoModule], m: &[f32; 4]) -> usize {
    let mut best = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for (i, md) in modules.iter().enumerate() {
        let mut s = md.promoter_bias;
        for c in 0..4 { s += md.promoter[c] * (m[c] - 0.5); }
        if s > best_s { best_s = s; best = i; }
    }
    best
}

/// 5-step architect-free recursive Lineage-GRN developmental engine (runs once pre-lifetime).
pub fn develop_lineage_grn(
    raw_modules: &[MorphoModule],
    seed: u32,
    max_neurons: usize,
) -> MorphoTissue {
    let mut modules = if raw_modules.is_empty() {
        vec![MorphoModule::default_root()]
    } else {
        raw_modules.to_vec()
    };
    for m in modules.iter_mut() { m.clamp_safe(); }

    let mut rng = Mulberry32::new(seed ^ 0x6E10_4269);
    let cap = max_neurons.clamp(8, 1024);

    // 1. Seed single founder progenitor inside maternal pre-pattern.
    let mut cells = vec![MorphoCell {
        pos: [0.5, 0.5, 0.15],
        lin_addr: [0.0; G_DIM],
        tf: [0.0; G_DIM],
        prolif_pot: 1.0,
        ttf_stage: 0,
        delta: rng.range(0.1, 0.9) as f32,
        notch: 0.5,
        post_mitotic: false,
        module_id: modules[0].id,
        subtype: CellSubtype::Pyr,
    }];

    // 2. Triple-braked bounded recursive proliferation & asymmetric neurogenesis.
    let mut steps_run = 0usize;
    for dev_step in 0..MAX_DEV_STEPS {
        steps_run = dev_step + 1;
        let mut daughters = Vec::new();
        let mut any_active = false;
        let n_cur = cells.len();
        let pos_snap: Vec<[f32; 3]> = cells.iter().map(|c| c.pos).collect();

        for i in 0..n_cur {
            if cells[i].post_mitotic { continue; }
            any_active = true;
            let m = maternal_prepattern(cells[i].pos);
            let mi = select_module(&modules, &m);
            let md = &modules[mi];
            cells[i].module_id = md.id;

            // Hippo/YAP local density crowding brake.
            let mut rho = 0.0f32;
            let sig2 = 2.0 * 0.18 * 0.18;
            for j in 0..n_cur {
                if i == j { continue; }
                rho += (-dist2(pos_snap[i], pos_snap[j]) / sig2).exp();
            }

            // Update cell-intrinsic TF state via bounded Hill-like tanh kinetics.
            for g in 0..G_DIM {
                let mut drive = 0.0f32;
                for c in 0..4 { drive += md.grn_maternal[g][c] * (m[c] - 0.5); }
                cells[i].tf[g] = 0.7 * cells[i].tf[g] + 0.3 * drive.tanh();
            }

            // Monotonic intracellular mitotic clock decay (strictly < 1).
            cells[i].prolif_pot *= md.gamma_step;

            // Anti-collapse floor guarantees at least MIN_SYM_STEPS founder divisions.
            if dev_step >= MIN_SYM_STEPS && cells[i].prolif_pot < md.theta_exit {
                cells[i].post_mitotic = true;
                continue;
            }

            let p_div = if dev_step < MIN_SYM_STEPS {
                1.0
            } else {
                sigmoid(12.0 * (cells[i].prolif_pot - md.theta_exit)) * sigmoid(1.2 * (md.rho_max - rho))
            };

            if cells.len() + daughters.len() < cap && (rng.next_f64() as f32) < p_div {
                let asym = dev_step >= md.sym_phase_steps;
                let mut dir = [rng.gauss() as f32, rng.gauss() as f32, rng.gauss() as f32 * 0.5];
                let nm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-5);
                dir = [dir[0] / nm, dir[1] / nm, dir[2] / nm];
                let step_r = 0.085f32;

                let mut d = cells[i].clone();
                // Zero-mean heritable lineage address splitting (Kerstjens–Douglas–Zador 2022/2026).
                let axis = (dev_step + cells[i].ttf_stage as usize) % G_DIM;
                let split = 0.5 / (1.0 + 0.25 * dev_step as f32);
                cells[i].lin_addr[axis] += split;
                d.lin_addr[axis] -= split;

                d.pos = [
                    (cells[i].pos[0] + dir[0] * step_r).clamp(0.05, 0.95),
                    (cells[i].pos[1] + dir[1] * step_r).clamp(0.05, 0.95),
                    (cells[i].pos[2] + dir[2] * step_r).clamp(0.05, 0.95),
                ];
                d.delta = rng.range(0.1, 0.9) as f32;
                cells[i].prolif_pot *= md.gamma_div;

                if asym {
                    d.post_mitotic = true;
                    d.ttf_stage = cells[i].ttf_stage;
                    d.pos[2] = (d.pos[2] + md.radial_migrate * (d.ttf_stage as f32) * 0.25).clamp(0.05, 0.95);
                    cells[i].ttf_stage = cells[i].ttf_stage.saturating_add(1);
                } else {
                    d.prolif_pot = cells[i].prolif_pot;
                }
                daughters.push(d);
            }
        }
        cells.extend(daughters);
        // Mild mechanical repulsion to keep cells distributed across 3D volume.
        let m_len = cells.len();
        for i in 0..m_len {
            let mut push = [0.0f32; 3];
            for j in 0..m_len {
                if i == j { continue; }
                let dd2 = dist2(cells[i].pos, cells[j].pos);
                if dd2 < 0.008 && dd2 > 1e-8 {
                    let dd = dd2.sqrt();
                    let f = (0.09 - dd) * 0.08 / dd;
                    for c in 0..3 { push[c] += (cells[i].pos[c] - cells[j].pos[c]) * f; }
                }
            }
            for c in 0..3 { cells[i].pos[c] = (cells[i].pos[c] + push[c]).clamp(0.05, 0.95); }
        }
        if !any_active { break; }
    }

    // 3. 16-step juxtacrine Notch–Delta lateral inhibition over k-nearest neighbors -> E/PV/SST/VIP mosaic.
    let n = cells.len();
    let k_nn = 6usize.min(n.saturating_sub(1));
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); n];
    if k_nn > 0 {
        for i in 0..n {
            let mut dists: Vec<(f32, usize)> = (0..n).filter(|&j| j != i).map(|j| (dist2(cells[i].pos, cells[j].pos), j)).collect();
            dists.sort_by(|a, b| a.0.total_cmp(&b.0));
            nbrs[i] = dists.iter().take(k_nn).map(|x| x.1).collect();
        }
    }
    for _ in 0..24 {
        let prev_d: Vec<f32> = cells.iter().map(|c| c.delta).collect();
        let prev_n: Vec<f32> = cells.iter().map(|c| c.notch).collect();
        for i in 0..n {
            let md = modules.iter().find(|m| m.id == cells[i].module_id).unwrap_or(&modules[0]);
            // Hill-4 lateral inhibition (Collier et al. 1996) drives sharp bimodal salt-and-pepper symmetry breaking.
            let kd = 0.42 * (0.65 + 0.70 * md.notch_k);
            let kn = 0.48f32;
            let d_avg = if nbrs[i].is_empty() { 0.0 } else { nbrs[i].iter().map(|&j| prev_d[j]).sum::<f32>() / nbrs[i].len() as f32 };
            let n4 = (prev_n[i] / kn).powi(4);
            let d4 = d_avg.powi(4);
            let kd4 = kd.powi(4);
            let dd = (1.0 / (1.0 + n4)) - prev_d[i];
            let dn = (d4 / (kd4 + d4)) - prev_n[i];
            cells[i].delta = (prev_d[i] + 0.40 * dd).clamp(0.0, 1.0);
            cells[i].notch = (prev_n[i] + 0.40 * dn).clamp(0.0, 1.0);
        }
    }

    // Assign ~80% Pyr, ~20% inhibitory split into PV / SST / VIP by laminar position & relative Delta.
    let mean_d = if n > 0 { cells.iter().map(|c| c.delta).sum::<f32>() / n as f32 } else { 0.5 };
    let var_d = if n > 1 {
        cells.iter().map(|c| (c.delta - mean_d).powi(2)).sum::<f32>() / n as f32
    } else {
        0.0
    };
    let std_d = var_d.sqrt();
    let (mut n_exc, mut n_pv, mut n_sst, mut n_vip) = (0, 0, 0, 0);
    for c in cells.iter_mut() {
        let md = modules.iter().find(|m| m.id == c.module_id).unwrap_or(&modules[0]);
        let thresh = mean_d - (0.35 + 0.75 * md.notch_k) * std_d;
        if std_d > 1e-4 && c.delta < thresh {
            if c.pos[2] > 0.65 {
                c.subtype = CellSubtype::Vip; n_vip += 1;
            } else if c.pos[2] > 0.38 {
                c.subtype = CellSubtype::Sst; n_sst += 1;
            } else {
                c.subtype = CellSubtype::Pv; n_pv += 1;
            }
        } else {
            c.subtype = CellSubtype::Pyr; n_exc += 1;
        }
    }
    // Guarantee at least 1 excitatory cell even in extreme adversarial genomes.
    if n_exc == 0 && !cells.is_empty() {
        cells[0].subtype = CellSubtype::Pyr;
        n_exc = 1;
    }

    // 4. Protocadherin self-avoidant 3D dendritic growth & ancestral-signature/SynaptoGen wiring.
    let positions: Vec<[f32; 3]> = cells.iter().map(|c| c.pos).collect();
    let is_exc_bool: Vec<bool> = cells.iter().map(|c| c.subtype == CellSubtype::Pyr).collect();
    let is_exc_u8: Vec<u8> = is_exc_bool.iter().map(|&b| if b { 1 } else { 0 }).collect();
    let b_cnt = modules[0].n_branches;
    let (barcodes, geoms) = grow_3d_dendrites_pcdh(&positions, &is_exc_bool, b_cnt, modules[0].bf, seed);

    let mut branches: Vec<BranchParams> = Vec::with_capacity(n * b_cnt);
    for i in 0..n {
        let cell_geoms: Vec<_> = geoms.iter().filter(|g| g.cell == i).collect();
        for br in 0..b_cnt {
            if let Some(g) = cell_geoms.get(br) {
                let chain_next = if !g.is_apical && br == 1 && b_cnt >= 4 { 0u8 } else { 0xFF };
                branches.push(compile_branch_biophysics(g.path_len_um, g.diam_um, g.is_apical, chain_next));
            } else {
                // Unused padding branch slot (e.g., inhibitory interneurons only grow 2 dendrites).
                branches.push(BranchParams { chain_next: 0xFF, ..Default::default() });
            }
        }
    }

    let mut raw_syns = Vec::new();
    for u in 0..n {
        let cu = &cells[u];
        let mu = modules.iter().find(|m| m.id == cu.module_id).unwrap_or(&modules[0]);
        for v in 0..n {
            if u == v { continue; }
            let cv = &cells[v];
            let same_mod = cu.module_id == cv.module_id;
            let sister = mu.sister_links.contains(&cv.module_id);
            let lin_dot: f32 = (0..G_DIM).map(|g| cu.lin_addr[g] * cv.lin_addr[g]).sum();
            let aff = if same_mod { mu.self_affinity } else if sister { 0.45 * mu.self_affinity } else { 0.15 };
            let p_conn = (aff * (0.35 + 0.35 * lin_dot.tanh()) * (-dist2(cu.pos, cv.pos) / (2.0 * 0.35 * 0.35)).exp()).clamp(0.0, 0.75);
            if (rng.next_f64() as f32) >= p_conn { continue; }

            // Subtype-specific branch targeting (PV->soma, SST->branch, VIP->SST, Pyr->basal/apical).
            let (inh, apical, br, w) = match (cu.subtype, cv.subtype) {
                (CellSubtype::Pv, CellSubtype::Pyr) => (true, false, 0, 0.85),
                (CellSubtype::Sst, CellSubtype::Pyr) => (true, true, b_cnt - 1, 0.90),
                (CellSubtype::Vip, CellSubtype::Sst) => (true, false, 0, 0.75),
                (CellSubtype::Pyr, CellSubtype::Pyr) if !same_mod => (false, true, b_cnt - 2, 0.35),
                (CellSubtype::Pyr, _) => (false, false, rng.rint((b_cnt - 2).max(1)), 0.32),
                _ => continue,
            };
            let dly = 1 + (dist2(cu.pos, cv.pos).sqrt() * 12.0).round() as u8;
            let imp_rank = (rng.rint(256)) as u8;
            raw_syns.push((u, PackedSyn::new(v, br, dly.clamp(1, 31), inh, apical, imp_rank, w, u as u16)));
        }
    }

    let mut net = DendNet::from_graph(n, b_cnt, is_exc_u8, branches, raw_syns, true, false);
    net.istdp_eta = modules[0].istdp_eta;
    net.btsp_eta = modules[0].btsp_eta;
    net.btsp_sym = modules[0].btsp_sym;

    MorphoTissue { cells, barcodes, net, dev_steps_run: steps_run, n_exc, n_pv, n_sst, n_vip }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triple_braked_safety_500_adversarial_genomes() {
        let mut rng = Mulberry32::new(20261221);
        let mut saw_mixed_ei = 0usize;
        for s in 0..500u32 {
            let mut m = MorphoModule::default_root();
            // Inject extreme out-of-range mutations before clamping inside develop_lineage_grn.
            m.gamma_step = rng.range(0.5, 1.5) as f32;
            m.gamma_div = rng.range(0.1, 1.8) as f32;
            m.theta_exit = rng.range(-0.5, 1.2) as f32;
            m.rho_max = rng.range(0.1, 100.0) as f32;
            m.notch_k = rng.range(0.01, 2.0) as f32;
            let mt = develop_lineage_grn(&[m], s, 96);
            assert!(mt.cells.len() >= 4, "seed {}: collapsed to {} cells", s, mt.cells.len());
            assert!(mt.cells.len() <= 96, "seed {}: exploded to {} cells", s, mt.cells.len());
            assert!(mt.dev_steps_run <= MAX_DEV_STEPS);
            if mt.n_exc > 0 && (mt.n_pv + mt.n_sst + mt.n_vip) > 0 { saw_mixed_ei += 1; }
        }
        assert!(saw_mixed_ei > 250, "Notch–Delta should produce mixed E/I in most genomes, got {}/500", saw_mixed_ei);
    }

    #[test]
    fn ddc_duplicate_module_creates_adjacent_paralog_preserving_ancestor() {
        let mut rng = Mulberry32::new(42);
        let mut mods = vec![MorphoModule::default_root()];
        let orig_prom = mods[0].promoter;
        let orig_motor = mods[0].motor_out_gain;
        let new_id = duplicate_module(&mut mods, 0, &mut rng).expect("duplicated");
        assert_eq!(mods.len(), 2);
        assert_eq!(mods[0].promoter, orig_prom);
        assert_eq!(mods[0].motor_out_gain, orig_motor);
        assert!(mods[1].motor_out_gain < orig_motor * 0.25);
        assert_ne!(mods[1].promoter, orig_prom);
        assert!(mods[0].sister_links.contains(&new_id));
        assert!(mods[1].sister_links.contains(&0));
        let mt = develop_lineage_grn(&mods, 9, 64);
        let n_m0 = mt.cells.iter().filter(|c| c.module_id == 0).count();
        let n_m1 = mt.cells.iter().filter(|c| c.module_id == new_id).count();
        assert!(n_m0 > 0 || n_m1 > 0);
        assert!(mt.net.syns.len() > 0);
    }
}
