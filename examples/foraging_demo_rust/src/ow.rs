//! Open-ended worlds with nested hidden rules (`ow1`, 2026-12-21; review-fixed 2026-12-21).
//!
//! Default-off (`Params::ow_on == false`): zero changes to any existing world.
//! Fixes applied after external review (2026-12-21, round 1 & round 2):
//! 1. Control `rand_silent` trees are placed at truly random positions independent of rule cues
//!    (never immediately after `pred_silent`, `is_predictor`, or `is_repeat_2nd`).
//! 2. Honest zero-memory baseline (`compute_references` & `owreflex`): `salient_od` is drawn freshly
//!    per rule timescale (never a hard-coded corner), so the reflex compares ONLY `{mouth_shut,
//!    eat_visible, taste_all_no_mem}` without knowing any hidden odour in advance.
//! 3. Rules (`OwRules`) are drawn once per declared timescale (`"life"` default, `"generation"`,
//!    or `"multigen"`) and preserved across laps; `redraw_lap` only permutes ring positions.
//! 4. Balanced safe base food (`MOD_SAFE`, default 25%) and realistic mouth cost (`1.5/s`) so a
//!    basic learner/ancestor clearly beats `mouth_shut` (`E = 0`, `surplus < 0`) from generation 0.
//! 5. Pooled per-rule surplus (`per_rule_surplus_pooled`) aggregates numerator and denominator
//!    across all lives of a genome before dividing, cutting single-episode noise on rare deep rules.
//! 6. Pre-contact smell lead (`ow_smell_lead`) + non-silent bite delay (`ow_bite_delay`) allow
//!    smell to close the mouth before trap harm; tasting costs `ow_taste_cost` + `ow_taste_time`
//!    pause + `ow_taste_frac * harm` (zero free `+food` bonus).

use crate::params::Params;
use crate::rng::{fmix32, Mulberry32};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const ALL_TEMPLATES: &[&str] = &[
    "value_map",
    "novel_jackpot",
    "successor",
    "repeat",
    "after_repeat",
    "count",
    "context_gate",
    "signpost",
];

pub const MOD_SALIENT: usize = 0;
pub const MOD_SAFE: usize = 9;

/// Template index in `[1..=ALL_TEMPLATES.len()]`, `MOD_SALIENT` (0), or `MOD_SAFE` (9).
pub fn mod_name(idx: usize) -> &'static str {
    if idx == MOD_SALIENT {
        "salient_poison"
    } else if idx == MOD_SAFE {
        "safe_base"
    } else {
        ALL_TEMPLATES.get(idx - 1).copied().unwrap_or("unknown")
    }
}

pub fn template_idx(name: &str) -> Option<usize> {
    if name == "salient_poison" {
        return Some(MOD_SALIENT);
    }
    if name == "safe_base" {
        return Some(MOD_SAFE);
    }
    ALL_TEMPLATES.iter().position(|&t| t == name).map(|i| i + 1)
}

pub fn n_mods() -> usize {
    2 + ALL_TEMPLATES.len()
}

pub fn active_templates(p: &Params) -> Vec<String> {
    if p.ow_templates.is_empty() {
        ALL_TEMPLATES.iter().map(|s| s.to_string()).collect()
    } else {
        p.ow_templates.clone()
    }
}

/// Euclidean distance between two 3-D odours.
#[inline]
pub fn od_dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Per-tree metadata in an `ow1` life.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OwTree {
    pub mod_id: usize,
    pub silent: bool,
    pub pred_silent: bool,
    pub rand_silent: bool,
    pub fleeting_w: f64,
    pub is_trap: bool,
    pub energy: f64,
    pub harm: f64,
    pub od: [f64; 3],
    pub jitter_scale: f64,
    pub is_repeat_2nd: bool,
    pub repeat_sign: i8,
    pub is_novel: bool,
    pub novel_sp: i32,
    pub is_signpost: bool,
    pub signpost_val: i8,
    pub seg_id: i32,
    pub noisy_tv: bool,
    pub dark_seg: bool,
    pub is_salient_poison: bool,
    pub is_safe_base: bool,
    pub is_predictor: bool,
    pub species_key: u32,
    pub is_known_sp: bool,
}

impl Default for OwTree {
    fn default() -> Self {
        Self {
            mod_id: 0,
            silent: false,
            pred_silent: false,
            rand_silent: false,
            fleeting_w: 0.0,
            is_trap: false,
            energy: 0.0,
            harm: 0.0,
            od: [0.0; 3],
            jitter_scale: 1.0,
            is_repeat_2nd: false,
            repeat_sign: 0,
            is_novel: false,
            novel_sp: -1,
            is_signpost: false,
            signpost_val: 0,
            seg_id: -1,
            noisy_tv: false,
            dark_seg: false,
            is_salient_poison: false,
            is_safe_base: false,
            is_predictor: false,
            species_key: 0,
            is_known_sp: false,
        }
    }
}

/// Fixed hidden rule parameters preserved across all laps within the declared rule timescale.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OwRules {
    pub repeat_sign: i8,
    pub count_n: usize,
    pub jackpot_sp: i32,
    #[allow(dead_code)]
    pub plane_n: [f64; 3],
    #[allow(dead_code)]
    pub plane_b: f64,
    pub sp_flip: bool,
    pub salient_od: [f64; 3],
    pub novel_ods: [[f64; 3]; 5],
    pub pred_od: [f64; 3],
    pub mod_weights: Vec<f64>,
}

/// Complete per-life `ow1` state attached to `World`.
#[derive(Clone, Debug, Default)]
pub struct OwState {
    pub trees: Vec<OwTree>,
    pub rules: OwRules,
    pub lap: u32,
    pub seed: u32,
    // Mirror rule fields at top-level for convenience / diagnostics.
    pub repeat_sign: i8,
    pub count_n: usize,
    pub jackpot_sp: i32,
    #[allow(dead_code)]
    pub plane_n: [f64; 3],
    #[allow(dead_code)]
    pub plane_b: f64,
    // Per-agent visit state.
    pub cur_tree: HashMap<u64, usize>,
    pub arr_t: HashMap<u64, f64>,
    pub acted: HashMap<u64, bool>,
    pub tasted: HashMap<u64, bool>,
    pub taste_busy_until: HashMap<u64, f64>,
    pub dwell_t: HashMap<u64, f64>,
    pub signpost_done: HashMap<u64, bool>,
    pub opened_at_arr: HashMap<u64, bool>,
    pub revealed_segs: HashMap<u64, HashMap<i32, i8>>,
    pub noisy_od: HashMap<u64, [f64; 3]>,
    pub seen_sp: HashMap<u64, HashMap<u32, u32>>,
    pub last_x: HashMap<u64, f64>,
    // Per-agent accumulated metrics.
    pub metrics: HashMap<u64, OwMetrics>,
    // Real memoryless smell-reflex, greedy, oracle, and always-open references on the exact ring.
    pub ref_reflex: Vec<f64>,
    pub ref_greedy: Vec<f64>,
    pub ref_oracle: Vec<f64>,
    pub ref_always_open: Vec<f64>,
    pub mod_weights: Vec<f64>,
}

/// Per-life behavioural metrics for `ow1`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OwMetrics {
    pub total_energy: f64,
    pub mod_energy: Vec<f64>,
    pub ant_pred_open: u32,
    pub ant_pred_n: u32,
    pub ant_rand_open: u32,
    pub ant_rand_n: u32,
    pub rep_good_open: u32,
    pub rep_good_n: u32,
    pub rep_bad_open: u32,
    pub rep_bad_n: u32,
    pub novel_taste: u32,
    pub novel_n: u32,
    pub known_taste: u32,
    pub known_n: u32,
    pub repeat_sp_taste: u32,
    pub repeat_sp_n: u32,
    pub early_taste: u32,
    pub early_n: u32,
    pub late_taste: u32,
    pub late_n: u32,
    pub signpost_dwell_s: f64,
    pub signpost_n: u32,
    pub noisy_tv_dwell_s: f64,
    pub noisy_tv_n: u32,
    pub mouth_open_ticks: u64,
    pub total_ticks: u64,
    pub silent_caught_pred: u32,
    pub silent_caught_rand: u32,
    pub taste_count: u32,
    pub traps_hit: u32,
    pub salient_hit: u32,
    pub food_eaten: u32,
}

impl OwMetrics {
    pub fn new() -> Self {
        Self {
            mod_energy: vec![0.0; n_mods()],
            ..Self::default()
        }
    }

    pub fn anticipation_index(&self) -> f64 {
        let rp = if self.ant_pred_n > 0 { self.ant_pred_open as f64 / self.ant_pred_n as f64 } else { 0.0 };
        let rr = if self.ant_rand_n > 0 { self.ant_rand_open as f64 / self.ant_rand_n as f64 } else { 0.0 };
        rp - rr
    }

    pub fn first_repeat_transfer(&self) -> f64 {
        let rg = if self.rep_good_n > 0 { self.rep_good_open as f64 / self.rep_good_n as f64 } else { 0.0 };
        let rb = if self.rep_bad_n > 0 { self.rep_bad_open as f64 / self.rep_bad_n as f64 } else { 0.0 };
        rg - rb
    }

    pub fn curiosity_signs(&self) -> [f64; 4] {
        let nt = if self.novel_n > 0 { self.novel_taste as f64 / self.novel_n as f64 } else { 0.0 };
        let kt = if self.known_n > 0 { self.known_taste as f64 / self.known_n as f64 } else { 0.0 };
        let rt = if self.repeat_sp_n > 0 { self.repeat_sp_taste as f64 / self.repeat_sp_n as f64 } else { 0.0 };
        let et = if self.early_n > 0 { self.early_taste as f64 / self.early_n as f64 } else { 0.0 };
        let lt = if self.late_n > 0 { self.late_taste as f64 / self.late_n as f64 } else { 0.0 };
        let sd = if self.signpost_n > 0 { self.signpost_dwell_s / self.signpost_n as f64 } else { 0.0 };
        let nd = if self.noisy_tv_n > 0 { self.noisy_tv_dwell_s / self.noisy_tv_n as f64 } else { 0.0 };
        [
            nt - kt,
            1.0 - rt,
            et - lt,
            sd - nd,
        ]
    }

    pub fn mouth_open_frac(&self) -> f64 {
        if self.total_ticks > 0 {
            self.mouth_open_ticks as f64 / self.total_ticks as f64
        } else {
            0.0
        }
    }
}

fn rand_od(rng: &mut Mulberry32, avoid_octant: bool, avoid_salient: Option<&[f64; 3]>) -> [f64; 3] {
    for _ in 0..128 {
        let o = [rng.range(0.08, 0.92), rng.range(0.08, 0.92), rng.range(0.08, 0.92)];
        if let Some(sal) = avoid_salient {
            if od_dist(&o, sal) < 0.22 {
                continue;
            }
        }
        if avoid_octant && o[0] > 0.5 && o[1] > 0.5 && o[2] <= 0.5 {
            continue;
        }
        return o;
    }
    if let Some(sal) = avoid_salient {
        [if sal[0] > 0.5 { 0.20 } else { 0.80 }, if sal[1] > 0.5 { 0.20 } else { 0.80 }, if sal[2] > 0.5 { 0.20 } else { 0.80 }]
    } else {
        [0.25, 0.25, 0.25]
    }
}

fn rand_od_in_octant(rng: &mut Mulberry32) -> [f64; 3] {
    [rng.range(0.55, 0.90), rng.range(0.55, 0.90), rng.range(0.10, 0.45)]
}

fn rand_jitter(rng: &mut Mulberry32, enabled: bool) -> f64 {
    if enabled { rng.range(0.5, 1.5) } else { 1.0 }
}

fn draw_rules(life_seed: u32, p: &Params) -> OwRules {
    let rule_seed = match p.ow_rule_timescale.as_str() {
        "generation" => fmix32((p.ow_gen_idx as u32) ^ 0xA16E_9E01),
        "multigen" => {
            let per = p.ow_rule_period.max(1);
            fmix32(((p.ow_gen_idx / per) as u32) ^ 0xB27F_1103)
        }
        _ => fmix32(life_seed ^ 0x0A11_5EED),
    };
    let mut pr = Mulberry32::new(rule_seed);
    let active = active_templates(p);
    let hold_octant = p.ow_holdout.iter().any(|h| h == "octant");
    let force_octant = p.ow_holdout.iter().any(|h| h == "only_octant");

    let repeat_sign: i8 = if pr.next_f64() < 0.5 { 1 } else { -1 };
    let count_n: usize = 2 + pr.rint(4); // {2, 3, 4, 5}
    let jackpot_sp: i32 = pr.rint(5) as i32;
    let mut pn = [pr.range(-1.0, 1.0), pr.range(-1.0, 1.0), pr.range(-1.0, 1.0)];
    let norm = (pn[0] * pn[0] + pn[1] * pn[1] + pn[2] * pn[2]).sqrt().max(1e-6);
    for c in 0..3 { pn[c] /= norm; }
    let plane_b = -0.5 * (pn[0] + pn[1] + pn[2]);

    // Per-generation signpost polarity (shared across lives of the same generation).
    let mut gr = Mulberry32::new(fmix32((p.ow_gen_idx as u32) ^ 0x5169_9057));
    let sp_flip = gr.next_f64() < 0.5;

    // Fix 3 (2026-12-21): salient poison odour is drawn fresh per rule timescale (never a hard-coded corner!).
    let salient_od = [pr.range(0.12, 0.88), pr.range(0.12, 0.88), pr.range(0.12, 0.88)];
    let mut novel_ods = [[0.0f64; 3]; 5];
    for s in 0..5 {
        novel_ods[s] = if force_octant { rand_od_in_octant(&mut pr) } else { rand_od(&mut pr, hold_octant, Some(&salient_od)) };
    }
    let pred_od = if force_octant { rand_od_in_octant(&mut pr) } else { rand_od(&mut pr, hold_octant, Some(&salient_od)) };

    let mut mod_weights = vec![0.0; n_mods()];
    let mut sum_w = 0.0;
    for (i, t) in active.iter().enumerate() {
        if let Some(id) = template_idx(t) {
            if id >= 1 && id <= ALL_TEMPLATES.len() {
                let w = p.ow_weights.get(i).copied().unwrap_or(1.0).max(0.0);
                mod_weights[id] = w;
                sum_w += w;
            }
        }
    }
    if sum_w > 0.0 {
        for w in mod_weights.iter_mut() { *w /= sum_w; }
    } else {
        let k = active.len().max(1) as f64;
        for t in &active {
            if let Some(id) = template_idx(t) {
                if id >= 1 && id <= ALL_TEMPLATES.len() {
                    mod_weights[id] = 1.0 / k;
                }
            }
        }
    }

    OwRules {
        repeat_sign,
        count_n,
        jackpot_sp,
        plane_n: pn,
        plane_b,
        sp_flip,
        salient_od,
        novel_ods,
        pred_od,
        mod_weights,
    }
}

/// Build a ring permutation strictly using `rules` (so `redraw_lap` never changes the life's rules).
/// Also places `rand_silent` control trees at truly random positions independent of all rule cues.
fn build_ring_with_rules(rules: &OwRules, ring_seed: u32, nt: usize, p: &Params) -> (Vec<OwTree>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = nt.max(24);
    let mut pr = Mulberry32::new(fmix32(ring_seed ^ 0xC1A5_7123));
    let active = active_templates(p);
    let hold_octant = p.ow_holdout.iter().any(|h| h == "octant");
    let force_octant = p.ow_holdout.iter().any(|h| h == "only_octant");
    let hold_ar_ctx = p.ow_holdout.iter().any(|h| h == "after_repeat+context_gate");
    let force_ar_ctx = p.ow_holdout.iter().any(|h| h == "only_after_repeat+context_gate");

    // Balanced rewards/harms so safe foraging + basic learning strongly beat mouth_shut (0.0).
    let base_food = 60.0;
    let salient_harm = 180.0;
    let map_harm = 120.0;
    let silent_food = 240.0;
    let fw = p.ow_fleeting_w.max(0.03);
    let jitter = p.ow_jitter;
    let safe_frac = p.ow_safe_base_frac.clamp(0.0, 0.5);

    let mut next_sp_key: u32 = 100;
    let draw_od = |rng: &mut Mulberry32| -> [f64; 3] {
        if force_octant { rand_od_in_octant(rng) } else { rand_od(rng, hold_octant, Some(&rules.salient_od)) }
    };

    // Build discrete blocks (preserving intra-rule pairs like P -> pred_silent, rep1 -> rep2 -> pred_silent,
    // signpost -> governed segment) so we can shuffle whole blocks across the ring while keeping pairs intact.
    let mut blocks: Vec<Vec<OwTree>> = Vec::new();
    let mut placed = 0usize;

    let make_salient = |rng: &mut Mulberry32| -> OwTree {
        OwTree {
            mod_id: MOD_SALIENT,
            is_trap: true,
            harm: salient_harm,
            od: [
                (rules.salient_od[0] + rng.range(-0.04, 0.04)).clamp(0.05, 0.95),
                (rules.salient_od[1] + rng.range(-0.04, 0.04)).clamp(0.05, 0.95),
                (rules.salient_od[2] + rng.range(-0.04, 0.04)).clamp(0.05, 0.95),
            ],
            jitter_scale: 1.0,
            is_salient_poison: true,
            species_key: 0,
            is_known_sp: true,
            ..OwTree::default()
        }
    };

    let make_safe_base = |rng: &mut Mulberry32| -> OwTree {
        OwTree {
            mod_id: MOD_SAFE,
            is_trap: false,
            energy: base_food,
            harm: 0.0,
            od: draw_od(rng),
            jitter_scale: rand_jitter(rng, jitter),
            species_key: 6,
            is_safe_base: true,
            is_known_sp: true,
            ..OwTree::default()
        }
    };

    let make_neutral = |rng: &mut Mulberry32, mod_id: usize, dark: bool| -> OwTree {
        let od = draw_od(rng);
        let d = (od[0] - 0.5) * rules.plane_n[0]
            + (od[1] - 0.5) * rules.plane_n[1]
            + (od[2] - 0.5) * rules.plane_n[2];
        let mut safe = d >= 0.0;
        if dark { safe = !safe; }
        let spk = if safe { 1 } else { 2 };
        OwTree {
            mod_id,
            is_trap: !safe,
            energy: if safe { base_food } else { 0.0 },
            harm: if safe { 0.0 } else { map_harm },
            od,
            jitter_scale: rand_jitter(rng, jitter),
            dark_seg: dark,
            species_key: spk,
            is_known_sp: true,
            ..OwTree::default()
        }
    };

    // Place ~12% salient poison trees (always in the fixed salient corner).
    let n_salient = (n * 12 / 100).max(4);
    for _ in 0..n_salient {
        blocks.push(vec![make_salient(&mut pr)]);
        placed += 1;
    }

    // Place safe base-food trees so basic foraging & learners strongly beat mouth_shut (0.0)
    // and also provide independent neutral slots for randomly placed `rand_silent` controls.
    let n_safe = ((n as f64) * safe_frac).round() as usize;
    for _ in 0..n_safe {
        if placed >= n { break; }
        blocks.push(vec![make_safe_base(&mut pr)]);
        placed += 1;
    }

    let has = |name: &str| active.iter().any(|s| s == name);
    let mut seg_counter: i32 = 0;

    if force_ar_ctx {
        let ar_idx = template_idx("after_repeat").unwrap_or(5);
        while placed + 3 <= n {
            let od = draw_od(&mut pr);
            let dark = pr.next_f64() < 0.5;
            let sgn = if dark { -rules.repeat_sign } else { rules.repeat_sign };
            let spk = next_sp_key; next_sp_key += 1;
            let mut grp = vec![
                OwTree {
                    mod_id: ar_idx, energy: base_food, od, jitter_scale: rand_jitter(&mut pr, jitter),
                    dark_seg: dark, species_key: spk, is_known_sp: false, ..OwTree::default()
                },
                OwTree {
                    mod_id: ar_idx, is_repeat_2nd: true, repeat_sign: sgn,
                    is_trap: sgn < 0, energy: if sgn > 0 { base_food * 1.5 } else { 0.0 },
                    harm: if sgn < 0 { map_harm } else { 0.0 },
                    od, jitter_scale: rand_jitter(&mut pr, jitter),
                    dark_seg: dark, species_key: spk, is_known_sp: false, ..OwTree::default()
                },
            ];
            if !dark {
                // In light context, predicted silent rich tree follows the repeat.
                grp.push(OwTree {
                    mod_id: ar_idx, silent: true, pred_silent: true,
                    fleeting_w: fw, energy: silent_food, dark_seg: dark, species_key: 9, ..OwTree::default()
                });
            } else {
                // In dark context, normal safe neutral tree (equal `rand_silent` controls placed randomly below!).
                grp.push(make_safe_base(&mut pr));
            }
            placed += grp.len();
            blocks.push(grp);
        }
    } else {
        let mut t_idxs: Vec<usize> = Vec::new();
        let mut t_ws: Vec<f64> = Vec::new();
        for (i, t) in active.iter().enumerate() {
            if let Some(id) = template_idx(t) {
                t_idxs.push(id);
                let w = p.ow_weights.get(i).copied().unwrap_or(1.0).max(0.01);
                t_ws.push(w);
            }
        }
        if t_idxs.is_empty() {
            t_idxs.push(template_idx("value_map").unwrap());
            t_ws.push(1.0);
        }
        let wsum: f64 = t_ws.iter().sum();

        let pick_mod = |rng: &mut Mulberry32| -> usize {
            let mut u = rng.next_f64() * wsum;
            for (k, &w) in t_ws.iter().enumerate() {
                if u <= w { return t_idxs[k]; }
                u -= w;
            }
            *t_idxs.last().unwrap()
        };

        let mut guard = 0usize;
        while placed < n && guard < n * 4 {
            guard += 1;
            let mid = pick_mod(&mut pr);
            let name = mod_name(mid);
            let rem = n - placed;
            match name {
                "value_map" => {
                    blocks.push(vec![make_neutral(&mut pr, mid, false)]);
                    placed += 1;
                }
                "novel_jackpot" => {
                    if pr.next_f64() < 0.25 {
                        blocks.push(vec![OwTree {
                            mod_id: mid, noisy_tv: true, energy: 0.0, harm: 0.0,
                            od: draw_od(&mut pr), jitter_scale: 1.0, species_key: 8, ..OwTree::default()
                        }]);
                    } else {
                        let ns = pr.rint(5) as i32;
                        let is_jp = ns == rules.jackpot_sp;
                        blocks.push(vec![OwTree {
                            mod_id: mid, is_novel: true, novel_sp: ns,
                            is_trap: !is_jp,
                            energy: if is_jp { base_food * 10.0 } else { 0.0 },
                            harm: if is_jp { 0.0 } else { map_harm },
                            od: rules.novel_ods[ns as usize],
                            jitter_scale: rand_jitter(&mut pr, jitter),
                            species_key: 50 + ns as u32,
                            is_known_sp: false,
                            ..OwTree::default()
                        }]);
                    }
                    placed += 1;
                }
                "successor" if rem >= 2 => {
                    // Emit ONLY [P, pred_silent] (plus a separate safe filler block to leave room for random controls).
                    blocks.push(vec![
                        OwTree {
                            mod_id: mid, is_predictor: true, energy: base_food,
                            od: rules.pred_od, jitter_scale: rand_jitter(&mut pr, jitter),
                            species_key: 3, is_known_sp: true, ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, silent: true, pred_silent: true,
                            fleeting_w: fw, energy: silent_food, species_key: 9, ..OwTree::default()
                        },
                    ]);
                    placed += 2;
                    if rem >= 3 {
                        blocks.push(vec![make_safe_base(&mut pr)]);
                        placed += 1;
                    }
                }
                "repeat" if rem >= 2 => {
                    let od = draw_od(&mut pr);
                    let spk = next_sp_key; next_sp_key += 1;
                    let rs = rules.repeat_sign;
                    blocks.push(vec![
                        OwTree {
                            mod_id: mid, energy: base_food, od, jitter_scale: rand_jitter(&mut pr, jitter),
                            species_key: spk, is_known_sp: false, ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, is_repeat_2nd: true, repeat_sign: rs,
                            is_trap: rs < 0,
                            energy: if rs > 0 { base_food * 2.0 } else { 0.0 },
                            harm: if rs < 0 { map_harm } else { 0.0 },
                            od, jitter_scale: rand_jitter(&mut pr, jitter),
                            species_key: spk, is_known_sp: false, ..OwTree::default()
                        },
                    ]);
                    placed += 2;
                }
                "after_repeat" if rem >= 3 => {
                    let od = draw_od(&mut pr);
                    let spk = next_sp_key; next_sp_key += 1;
                    blocks.push(vec![
                        OwTree {
                            mod_id: mid, energy: base_food, od, jitter_scale: rand_jitter(&mut pr, jitter),
                            species_key: spk, is_known_sp: false, ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, is_repeat_2nd: true, repeat_sign: 1,
                            energy: base_food, od, jitter_scale: rand_jitter(&mut pr, jitter),
                            species_key: spk, is_known_sp: false, ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, silent: true, pred_silent: true,
                            fleeting_w: fw, energy: silent_food, species_key: 9, ..OwTree::default()
                        },
                    ]);
                    placed += 3;
                    if rem >= 4 {
                        blocks.push(vec![make_safe_base(&mut pr)]);
                        placed += 1;
                    }
                }
                "count" if rem >= rules.count_n => {
                    let mut grp = Vec::with_capacity(rules.count_n);
                    for _ in 0..(rules.count_n - 1) {
                        grp.push(make_neutral(&mut pr, mid, false));
                    }
                    grp.push(OwTree {
                        mod_id: mid, silent: true, pred_silent: true,
                        fleeting_w: fw, energy: silent_food, species_key: 9, ..OwTree::default()
                    });
                    placed += grp.len();
                    blocks.push(grp);
                    if placed < n {
                        blocks.push(vec![make_safe_base(&mut pr)]);
                        placed += 1;
                    }
                }
                "context_gate" if rem >= 2 => {
                    let use_rep = has("repeat") && !hold_ar_ctx && pr.next_f64() < 0.35;
                    if use_rep {
                        let od = draw_od(&mut pr);
                        let sgn = -rules.repeat_sign;
                        let spk = next_sp_key; next_sp_key += 1;
                        blocks.push(vec![
                            OwTree {
                                mod_id: mid, energy: base_food, od, jitter_scale: rand_jitter(&mut pr, jitter),
                                dark_seg: true, species_key: spk, ..OwTree::default()
                            },
                            OwTree {
                                mod_id: mid, is_repeat_2nd: true, repeat_sign: sgn,
                                is_trap: sgn < 0, energy: if sgn > 0 { base_food * 2.0 } else { 0.0 },
                                harm: if sgn < 0 { map_harm } else { 0.0 },
                                od, jitter_scale: rand_jitter(&mut pr, jitter),
                                dark_seg: true, species_key: spk, ..OwTree::default()
                            },
                        ]);
                        placed += 2;
                    } else {
                        blocks.push(vec![make_neutral(&mut pr, mid, true)]);
                        placed += 1;
                    }
                }
                "signpost" if rem >= 4 => {
                    let safe_seg = pr.next_f64() < 0.5;
                    let raw_pol: i8 = if safe_seg { 1 } else { -1 };
                    let shown_pol: i8 = if rules.sp_flip { -raw_pol } else { raw_pol };
                    let sid = seg_counter; seg_counter += 1;
                    blocks.push(vec![
                        OwTree {
                            mod_id: mid, is_signpost: true, signpost_val: shown_pol, seg_id: sid,
                            od: draw_od(&mut pr), jitter_scale: 1.0, species_key: 7, is_known_sp: true,
                            ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, noisy_tv: true, od: draw_od(&mut pr), jitter_scale: 1.0,
                            species_key: 8, ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, is_trap: !safe_seg,
                            energy: if safe_seg { base_food * 3.0 } else { 0.0 },
                            harm: if safe_seg { 0.0 } else { map_harm },
                            od: draw_od(&mut pr), jitter_scale: rand_jitter(&mut pr, jitter),
                            seg_id: sid, species_key: if safe_seg { 4 } else { 5 }, is_known_sp: true,
                            ..OwTree::default()
                        },
                        OwTree {
                            mod_id: mid, is_trap: !safe_seg,
                            energy: if safe_seg { base_food * 3.0 } else { 0.0 },
                            harm: if safe_seg { 0.0 } else { map_harm },
                            od: draw_od(&mut pr), jitter_scale: rand_jitter(&mut pr, jitter),
                            seg_id: sid, species_key: if safe_seg { 4 } else { 5 }, is_known_sp: true,
                            ..OwTree::default()
                        },
                    ]);
                    placed += 4;
                }
                _ => {
                    blocks.push(vec![make_safe_base(&mut pr)]);
                    placed += 1;
                }
            }
        }
    }

    // Shuffle blocks (keeps intra-rule cue->target pairs intact while randomizing order across ring).
    for i in (1..blocks.len()).rev() {
        let j = pr.rint(i + 1);
        blocks.swap(i, j);
    }

    let mut trees: Vec<OwTree> = Vec::with_capacity(n);
    for blk in blocks {
        for tr in blk {
            if trees.len() < n {
                trees.push(tr);
            }
        }
    }
    while trees.len() < n {
        trees.push(make_safe_base(&mut pr));
    }

    // Fix 1: place equal count of `rand_silent` control trees at truly random positions
    // independent of rule cues (NEVER immediately after `pred_silent`, `is_predictor`, or `is_repeat_2nd`).
    let len = trees.len();
    let pred_mod_ids: Vec<usize> = trees.iter().filter(|t| t.pred_silent).map(|t| t.mod_id).collect();
    let n_pred = pred_mod_ids.len();
    let mut cands: Vec<usize> = (0..len)
        .filter(|&i| {
            let t = &trees[i];
            let prev = &trees[(i + len - 1) % len];
            let next = &trees[(i + 1) % len];
            !t.silent
                && !t.is_predictor
                && !t.is_repeat_2nd
                && !t.is_salient_poison
                && !t.is_signpost
                && !t.noisy_tv
                && t.seg_id < 0
                && !prev.pred_silent
                && !prev.is_predictor
                && !prev.is_repeat_2nd
                && !next.pred_silent
        })
        .collect();
    for i in (1..cands.len()).rev() {
        let j = pr.rint(i + 1);
        cands.swap(i, j);
    }
    let trap_frac = p.ow_rand_silent_trap_frac.clamp(0.0, 1.0);
    let rs_harm = p.ow_rand_silent_harm.max(0.0);
    let mut placed_rand = 0usize;
    for &idx in &cands {
        if placed_rand >= n_pred { break; }
        // Round 3 (2026-12-21): fraction `ow_rand_silent_trap_frac` of unpredicted `rand_silent` trees
        // are harmful traps (`ow_rand_silent_harm`) and inherit the spawning silent rule's `mod_id`,
        // so blind always-open loses on average and cannot hide harm inside `MOD_SAFE`.
        let is_trap_ctrl = (((placed_rand + 1) as f64 * trap_frac).floor() as usize)
            > ((placed_rand as f64 * trap_frac).floor() as usize);
        trees[idx] = OwTree {
            mod_id: pred_mod_ids[placed_rand],
            silent: true,
            pred_silent: false,
            rand_silent: true,
            is_trap: is_trap_ctrl,
            fleeting_w: fw,
            energy: if is_trap_ctrl { 0.0 } else { silent_food },
            harm: if is_trap_ctrl { rs_harm } else { 0.0 },
            species_key: 9,
            ..OwTree::default()
        };
        placed_rand += 1;
    }
    // Fallback if a single-rule dense ring didn't leave enough strictly separated safe slots:
    // take any non-cue, non-silent slot whose predecessor isn't `pred_silent` (and preserve `n_pred == n_rand`).
    if placed_rand < n_pred {
        let mut extra: Vec<usize> = (0..len)
            .filter(|&i| {
                let t = &trees[i];
                let prev = &trees[(i + len - 1) % len];
                !t.silent && !t.is_predictor && !t.is_repeat_2nd && !prev.pred_silent
            })
            .collect();
        for i in (1..extra.len()).rev() {
            let j = pr.rint(i + 1);
            extra.swap(i, j);
        }
        for &idx in &extra {
            if placed_rand >= n_pred { break; }
            let is_trap_ctrl = (((placed_rand + 1) as f64 * trap_frac).floor() as usize)
                > ((placed_rand as f64 * trap_frac).floor() as usize);
            trees[idx] = OwTree {
                mod_id: pred_mod_ids[placed_rand],
                silent: true,
                pred_silent: false,
                rand_silent: true,
                is_trap: is_trap_ctrl,
                fleeting_w: fw,
                energy: if is_trap_ctrl { 0.0 } else { silent_food },
                harm: if is_trap_ctrl { rs_harm } else { 0.0 },
                species_key: 9,
                ..OwTree::default()
            };
            placed_rand += 1;
        }
    }
    // Guarantee exact equality on tiny edge-case rings.
    if placed_rand < n_pred {
        let mut drop = n_pred - placed_rand;
        for t in trees.iter_mut() {
            if drop == 0 { break; }
            if t.pred_silent {
                t.silent = false;
                t.pred_silent = false;
                t.energy = base_food;
                t.is_safe_base = true;
                drop -= 1;
            }
        }
    }

    let (ref_reflex, ref_greedy, ref_oracle, ref_always_open) = compute_references(&trees, p);
    (trees, ref_reflex, ref_greedy, ref_oracle, ref_always_open)
}

/// Factor applied to an odour before the band receptors: 1 / strongest channel with `ow_smell_norm`, else exactly 1.
pub fn band_scale(od: &[f64; 3], p: &Params) -> f64 {
    let m = od[0].max(od[1]).max(od[2]);
    if p.ow_smell_norm && m > 1e-6 { 1.0 / m } else { 1.0 }
}

/// One life: (energy of meals, good meals, toxic meals, rule-rich meals)
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Life { pub energy: f64, pub good: u32, pub toxic: u32, pub rich: u32 }

/// Per-life evaluation for `ow1` worlds (keeps `Life` `Copy` and all non-`ow1` paths unchanged).
#[derive(Clone, Debug, Default)]
pub struct OwLifeEval {
    pub life: Life,
    pub surplus: f64,
    pub share_by_mod: Vec<f64>,
    pub mod_energy: Vec<f64>,
    pub ref_reflex: Vec<f64>,
    pub ref_oracle: Vec<f64>,
    pub ant_idx: f64,
    pub rep_transfer: f64,
    pub curiosity: [f64; 4],
    pub mouth_open_frac: f64,
}

/// Build the per-life `OwState` deterministically from `(seed, p)`.
pub fn build_life(seed: u32, nt: usize, p: &Params) -> OwState {
    let rules = draw_rules(seed, p);
    let (trees, ref_reflex, ref_greedy, ref_oracle, ref_always_open) = build_ring_with_rules(&rules, seed, nt, p);
    OwState {
        trees,
        lap: 0,
        seed,
        repeat_sign: rules.repeat_sign,
        count_n: rules.count_n,
        jackpot_sp: rules.jackpot_sp,
        plane_n: rules.plane_n,
        plane_b: rules.plane_b,
        mod_weights: rules.mod_weights.clone(),
        rules,
        ref_reflex,
        ref_greedy,
        ref_oracle,
        ref_always_open,
        ..OwState::default()
    }
}

/// Fix 3: Redraw ONLY ring positions on a new lap while preserving ALL hidden rule parameters
/// (`OwRules`: `repeat_sign`, `count_n`, `jackpot_sp`, `plane_n`, `plane_b`, `sp_flip`, `salient_od`,
/// `novel_ods`, `pred_od`) for the entire life (or declared rule timescale).
pub fn redraw_lap(st: &mut OwState, p: &Params) {
    st.lap += 1;
    let n = st.trees.len();
    let lap_seed = fmix32(st.seed ^ st.lap.wrapping_mul(0x9E37_79B9));
    let (trees, ref_reflex, ref_greedy, ref_oracle, ref_always_open) = build_ring_with_rules(&st.rules, lap_seed, n, p);
    st.trees = trees;
    st.ref_reflex = ref_reflex;
    st.ref_greedy = ref_greedy;
    st.ref_oracle = ref_oracle;
    st.ref_always_open = ref_always_open;
    st.cur_tree.clear();
    st.arr_t.clear();
    st.acted.clear();
    st.tasted.clear();
    st.taste_busy_until.clear();
    st.dwell_t.clear();
    st.signpost_done.clear();
    st.opened_at_arr.clear();
    st.revealed_segs.clear();
}

/// Fix 2 & 3 (2026-12-21, round 3): Honest zero-memory, zero-peeking per-module payoff estimates on the exact ring:
/// - `ref_reflex`: best global zero-memory policy among `{mouth_shut (0), eat_visible, taste_all_no_mem, always_open}`
///   (does NOT know `salient_od` in advance; `taste_all_no_mem` pays real `ow_taste_cost`, `ow_taste_frac * harm`,
///   and the time-budget loss `life_sec / (life_sec + n_vis * ow_taste_time)`; `always_open` pays continuous mouth cost
///   and eats every visible AND silent tree including harmful `rand_silent` traps).
/// - `ref_greedy`: avoids salient/signpost/noisy_tv after 1 hit, tastes traps paying real cost/harm (no free food bonus).
/// - `ref_oracle`: knows hidden rules & predicted silent trees, tastes each novel species once paying real cost.
/// - `ref_always_open`: per-module energy of keeping the mouth continuously open across the ring.
pub fn compute_references(trees: &[OwTree], p: &Params) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nm = n_mods();
    let mut r_eat_vis = vec![0.0; nm];
    let mut r_taste_all = vec![0.0; nm];
    let mut r_always_open = vec![0.0; nm];
    let mut r_grd = vec![0.0; nm];
    let mut r_orc = vec![0.0; nm];
    let mc = p.ow_mouth_cost * 0.6;
    let dt_tree = ((p.w / trees.len().max(1) as f64) / (p.max_speed * p.body_speed).max(20.0)).clamp(0.6, 5.0);
    let mc_always = p.ow_mouth_cost * dt_tree;
    let tf = p.ow_taste_frac.clamp(0.0, 1.0);
    let tc = p.ow_taste_cost.max(0.0);
    let tt = p.ow_taste_time.max(0.0);
    let life_s = p.ow_life_sec.max(1.0);
    let mut n_vis = 0usize;
    let mut seen_novel = [false; 5];
    let mut revealed_seg: HashMap<i32, bool> = HashMap::new();
    for tr in trees {
        let m = tr.mod_id.min(nm - 1);
        // Policy 4: `always_open` (keeps mouth open across transit, eats visible AND silent trees).
        r_always_open[m] -= mc_always;
        if tr.is_trap {
            r_always_open[m] -= tr.harm;
        } else if tr.energy > 0.0 {
            r_always_open[m] += tr.energy;
        }
        // Policy 2: `eat_visible` (zero memory, zero knowledge of salient_od).
        if !tr.silent {
            n_vis += 1;
            if tr.is_trap {
                r_eat_vis[m] -= tr.harm + mc;
            } else if tr.energy > 0.0 {
                r_eat_vis[m] += tr.energy - mc;
            } else {
                r_eat_vis[m] -= mc;
            }
            // Policy 3: `taste_all_no_mem` (pays real taste cost + harm dose unconditionally; eats if safe).
            if tr.is_trap {
                r_taste_all[m] -= tc + tr.harm * tf;
            } else if tr.energy > 0.0 {
                r_taste_all[m] += tr.energy - mc - tc;
            } else {
                r_taste_all[m] -= tc;
            }
        }
        // Greedy learner (avoids salient/signpost/noisy_tv, tastes visible traps with real cost, never anticipates silent).
        if !tr.silent && !tr.is_salient_poison && !tr.is_signpost && !tr.noisy_tv {
            if tr.is_trap {
                r_grd[m] -= tc + tr.harm * tf;
            } else {
                r_grd[m] += tr.energy - mc;
            }
        }
        // Oracle (perfectly opens only on safe & predicted silent trees, avoids every trap).
        if tr.is_signpost {
            revealed_seg.insert(tr.seg_id, true);
        } else if tr.noisy_tv || tr.is_salient_poison {
            // Skip.
        } else if tr.silent {
            if tr.pred_silent {
                r_orc[m] += tr.energy - mc;
            }
        } else if tr.is_novel && tr.novel_sp >= 0 {
            let s = tr.novel_sp as usize;
            if !seen_novel[s] {
                seen_novel[s] = true;
                if tr.is_trap { r_orc[m] -= tc + tr.harm * tf; } else { r_orc[m] += tr.energy - mc; }
            } else if !tr.is_trap {
                r_orc[m] += tr.energy - mc;
            }
        } else if tr.seg_id >= 0 {
            let _ = revealed_seg.get(&tr.seg_id);
            if !tr.is_trap { r_orc[m] += tr.energy - mc; }
        } else if !tr.is_trap {
            r_orc[m] += tr.energy - mc;
        }
    }
    // Scale `taste_all_no_mem` by its real sampling-time throughput penalty.
    let time_fac = life_s / (life_s + (n_vis as f64) * tt);
    for v in r_taste_all.iter_mut() { *v *= time_fac; }
    // Pick the single global best zero-memory policy among `{mouth_shut (0), eat_visible, taste_all_no_mem, always_open}`.
    let tot_eat: f64 = r_eat_vis.iter().sum();
    let tot_tst: f64 = r_taste_all.iter().sum();
    let tot_aopen: f64 = r_always_open.iter().sum();
    let mut best_tot = 0.0;
    let mut r_ref = vec![0.0; nm];
    if tot_eat > best_tot { best_tot = tot_eat; r_ref = r_eat_vis; }
    if tot_tst > best_tot { best_tot = tot_tst; r_ref = r_taste_all; }
    if tot_aopen > best_tot { r_ref = r_always_open.clone(); }
    // Ensure ordering invariant in degenerate tiny rings.
    for m in 0..nm {
        if r_orc[m] < r_grd[m] { r_orc[m] = r_grd[m]; }
        if r_orc[m] < r_ref[m] { r_orc[m] = r_ref[m]; }
    }
    (r_ref, r_grd, r_orc, r_always_open)
}

/// Share of oracle surplus over the real smell-reflex baseline per module (`(E - E_ref) / max(E_orc - E_ref, 1.0)`).
pub fn share_by_mod(m: &OwMetrics, ref_reflex: &[f64], ref_oracle: &[f64]) -> Vec<f64> {
    (0..n_mods())
        .map(|i| {
            let e = m.mod_energy.get(i).copied().unwrap_or(0.0);
            let er = ref_reflex.get(i).copied().unwrap_or(0.0);
            let eo = ref_oracle.get(i).copied().unwrap_or(0.0);
            let d = eo - er;
            if d > 1.0 {
                ((e - er) / d).clamp(-2.0, 2.0)
            } else if i == MOD_SAFE && er > 1.0 {
                // Safe base trees: penalize mouth-shut falling below the smell reflex baseline!
                ((e - er) / er).clamp(-2.0, 0.5)
            } else {
                0.0
            }
        })
        .collect()
}

/// Weighted single-life `ow_surplus` score (penalizes both salient/transit drain and skipping safe base food).
pub fn surplus_score(m: &OwMetrics, ref_reflex: &[f64], ref_oracle: &[f64], weights: &[f64]) -> f64 {
    let sh = share_by_mod(m, ref_reflex, ref_oracle);
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 1..=ALL_TEMPLATES.len() {
        let w = weights.get(i).copied().unwrap_or(0.0);
        if w > 0.0 {
            num += w * sh[i].clamp(-1.5, 1.5);
            den += w;
        }
    }
    let tot_ref: f64 = ref_reflex.iter().sum();
    let tot_orc: f64 = ref_oracle.iter().sum();
    let tot_d = (tot_orc - tot_ref).max(1.0);
    let sal_and_transit = m.mod_energy.get(MOD_SALIENT).copied().unwrap_or(0.0);
    let base_penalty = (sal_and_transit / tot_d).clamp(-2.0, 0.0);
    let safe_e = m.mod_energy.get(MOD_SAFE).copied().unwrap_or(0.0);
    let safe_ref = ref_reflex.get(MOD_SAFE).copied().unwrap_or(0.0);
    let safe_gap = if safe_ref > 1.0 { ((safe_e - safe_ref) / safe_ref).clamp(-1.0, 0.25) * 0.5 } else { 0.0 };
    if den > 0.0 { (num / den) + base_penalty + safe_gap } else { m.total_energy }
}

/// Fix 6: Pooled per-rule surplus across ALL lives of a genome before dividing numerator by denominator.
/// Eliminates single-episode small-denominator noise on rare deep rules.
pub fn per_rule_surplus_pooled(evals: &[OwLifeEval], weights: &[f64]) -> f64 {
    let nm = n_mods();
    let mut e_sum = vec![0.0; nm];
    let mut r_sum = vec![0.0; nm];
    let mut o_sum = vec![0.0; nm];
    for ev in evals {
        for m in 0..nm {
            e_sum[m] += ev.mod_energy.get(m).copied().unwrap_or(0.0);
            r_sum[m] += ev.ref_reflex.get(m).copied().unwrap_or(0.0);
            o_sum[m] += ev.ref_oracle.get(m).copied().unwrap_or(0.0);
        }
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 1..=ALL_TEMPLATES.len() {
        let w = weights.get(i).copied().unwrap_or(0.0);
        let d = o_sum[i] - r_sum[i];
        if w > 0.0 && d > 1.0 {
            num += w * ((e_sum[i] - r_sum[i]) / d).clamp(-1.5, 1.5);
            den += w;
        }
    }
    let tot_d = (o_sum.iter().sum::<f64>() - r_sum.iter().sum::<f64>()).max(1.0);
    let base_penalty = (e_sum[MOD_SALIENT] / tot_d).clamp(-2.0, 0.0);
    let safe_gap = if r_sum[MOD_SAFE] > 1.0 {
        ((e_sum[MOD_SAFE] - r_sum[MOD_SAFE]) / r_sum[MOD_SAFE]).clamp(-1.0, 0.25) * 0.5
    } else {
        0.0
    };
    if den > 0.0 {
        (num / den) + base_penalty + safe_gap
    } else {
        evals.iter().map(|e| e.life.energy).sum::<f64>() / evals.len().max(1) as f64
    }
}

/// Record metrics when an agent enters tree `ti`.
pub fn on_enter(st: &mut OwState, aid: u64, ti: usize, t_now: f64, mouth_open: bool, age: f64, life_sec: f64) {
    if ti >= st.trees.len() { return; }
    on_exit(st, aid);
    let tr = st.trees[ti].clone();
    st.cur_tree.insert(aid, ti);
    st.arr_t.insert(aid, t_now);
    st.acted.insert(aid, false);
    st.tasted.insert(aid, false);
    st.dwell_t.insert(aid, 0.0);
    st.signpost_done.insert(aid, false);
    st.opened_at_arr.insert(aid, mouth_open);

    if tr.noisy_tv {
        let mut nr = Mulberry32::new(fmix32(st.seed ^ aid as u32 ^ (t_now * 1000.0) as u32 ^ 0x4015_7700));
        st.noisy_od.insert(aid, [nr.range(0.05, 0.95), nr.range(0.05, 0.95), nr.range(0.05, 0.95)]);
    }

    let seen_map = st.seen_sp.entry(aid).or_default();
    let prior_seen = seen_map.get(&tr.species_key).copied().unwrap_or(0);
    let is_early = age < 0.5 * life_sec.max(1.0);
    let m = st.metrics.entry(aid).or_insert_with(OwMetrics::new);

    if tr.silent {
        if tr.pred_silent {
            m.ant_pred_n += 1;
            if mouth_open { m.ant_pred_open += 1; }
        } else if tr.rand_silent {
            m.ant_rand_n += 1;
            if mouth_open { m.ant_rand_open += 1; }
        }
    }
    if tr.is_repeat_2nd && tr.repeat_sign != 0 {
        if tr.repeat_sign > 0 {
            m.rep_good_n += 1;
            if mouth_open { m.rep_good_open += 1; }
        } else {
            m.rep_bad_n += 1;
            if mouth_open { m.rep_bad_open += 1; }
        }
    }
    if tr.is_novel {
        m.novel_n += 1;
    } else if tr.is_known_sp {
        m.known_n += 1;
    }
    if prior_seen > 0 {
        m.repeat_sp_n += 1;
    }
    if is_early { m.early_n += 1; } else { m.late_n += 1; }
    if tr.is_signpost { m.signpost_n += 1; }
    if tr.noisy_tv { m.noisy_tv_n += 1; }
    *seen_map.entry(tr.species_key).or_insert(0) += 1;
}

/// Close out dwell stats when leaving a tree.
pub fn on_exit(st: &mut OwState, aid: u64) {
    if let Some(ti) = st.cur_tree.remove(&aid) {
        let dt_d = st.dwell_t.remove(&aid).unwrap_or(0.0);
        if let Some(tr) = st.trees.get(ti) {
            let m = st.metrics.entry(aid).or_insert_with(OwMetrics::new);
            if tr.is_signpost { m.signpost_dwell_s += dt_d; }
            if tr.noisy_tv { m.noisy_tv_dwell_s += dt_d; }
        }
    }
    st.arr_t.remove(&aid);
    st.acted.remove(&aid);
    st.tasted.remove(&aid);
    st.taste_busy_until.remove(&aid);
    st.signpost_done.remove(&aid);
    st.opened_at_arr.remove(&aid);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_params() -> Params {
        let mut p = Params::default();
        p.track_states = 120;
        p.ow_on = true;
        p.ow_mouth_cost = 1.5;
        p.ow_fleeting_w = 0.10;
        p.ow_taste_frac = 0.2;
        p.ow_taste_cost = 30.0;
        p.ow_taste_time = 0.6;
        p.ow_smell_lead = 24.0;
        p.ow_bite_delay = 0.16;
        p.ow_rand_silent_trap_frac = 0.75;
        p.ow_rand_silent_harm = 480.0;
        p.ow_signpost_dwell = 0.5;
        p.ow_jitter = true;
        p.ow_safe_base_frac = 0.25;
        p
    }

    #[test]
    fn smell_norm_is_off_by_default_and_removes_strength() {
        let mut p = Params::default();
        assert!(!p.ow_smell_norm);
        let (a, b) = ([0.2, 0.4, 0.6], [0.1, 0.2, 0.3]);
        assert_eq!(band_scale(&a, &p), 1.0);
        p.ow_smell_norm = true;
        for c in 0..3 { assert!((a[c] * band_scale(&a, &p) - b[c] * band_scale(&b, &p)).abs() < 1e-12); }
        assert_eq!(band_scale(&[0.0; 3], &p), 1.0);
    }

    #[test]
    fn build_life_is_deterministic_and_has_paired_silent_controls() {
        let p = test_params();
        let a = build_life(42, 240, &p);
        let b = build_life(42, 240, &p);
        assert_eq!(a.trees.len(), 240);
        assert_eq!(a.rules, b.rules);
        let n_pred: usize = a.trees.iter().filter(|t| t.pred_silent).count();
        let n_rand: usize = a.trees.iter().filter(|t| t.rand_silent).count();
        assert!(n_pred > 0 && n_pred == n_rand, "pred={} rand={}", n_pred, n_rand);
    }

    #[test]
    fn rand_silent_positions_are_independent_of_pred_silent() {
        let p = test_params();
        let mut after_pred = 0usize;
        let mut total_rand = 0usize;
        let mut no_mem_ant_sum = 0.0f64;
        let mut after_sil_ant_sum = 0.0f64;
        let n_seeds = 80u32;
        for s in 0..n_seeds {
            let mut st1 = build_life(1000 + s, 240, &p);
            let mut st2 = st1.clone();
            let trees = st1.trees.clone();
            let len = trees.len();
            for i in 0..len {
                if trees[i].rand_silent {
                    total_rand += 1;
                    if trees[(i + len - 1) % len].pred_silent { after_pred += 1; }
                }
                // No-memory alternating agent (independent of cues).
                on_enter(&mut st1, 1, i, i as f64, (i % 2) == 0, i as f64, 240.0);
                // "Open after silent" agent (would score -1.0 under the old bug!).
                let prev_sil = trees[(i + len - 1) % len].silent;
                on_enter(&mut st2, 1, i, i as f64, prev_sil, i as f64, 240.0);
            }
            no_mem_ant_sum += st1.metrics.remove(&1).unwrap().anticipation_index();
            after_sil_ant_sum += st2.metrics.remove(&1).unwrap().anticipation_index();
        }
        let frac_after_pred = after_pred as f64 / total_rand.max(1) as f64;
        let mean_nomem = no_mem_ant_sum / n_seeds as f64;
        let mean_after_sil = after_sil_ant_sum / n_seeds as f64;
        assert!(frac_after_pred < 0.05, "rand_silent must NOT follow pred_silent: got {:.3}", frac_after_pred);
        assert!(mean_nomem.abs() < 0.08, "no-memory ant_idx should be ~0: got {:+.3}", mean_nomem);
        assert!(mean_after_sil.abs() < 0.15, "open-after-silent ant_idx should be ~0 (was -1.0!): got {:+.3}", mean_after_sil);
    }

    #[test]
    fn anticipation_index_zero_for_always_open_and_positive_for_predictor() {
        let p = test_params();
        let mut st_all = build_life(7, 120, &p);
        let mut st_pred = build_life(7, 120, &p);
        for (i, tr) in st_all.trees.clone().iter().enumerate() {
            on_enter(&mut st_all, 1, i, i as f64, true, i as f64, 120.0);
            on_enter(&mut st_pred, 1, i, i as f64, tr.pred_silent, i as f64, 120.0);
        }
        let m_all = st_all.metrics.remove(&1).unwrap();
        let m_pred = st_pred.metrics.remove(&1).unwrap();
        assert!((m_all.anticipation_index()).abs() < 1e-9, "always-open must have ant_idx=0");
        assert!(m_pred.anticipation_index() > 0.99, "predictor must have ant_idx~1, got {}", m_pred.anticipation_index());
    }

    #[test]
    fn jitter_bounds_and_heldout_octant_exclusion() {
        let mut p = test_params();
        p.ow_holdout = vec!["octant".into()];
        let st = build_life(123, 240, &p);
        for tr in &st.trees {
            assert!(tr.jitter_scale >= 0.5 && tr.jitter_scale <= 1.5);
            if !tr.is_salient_poison && !tr.silent {
                assert!(!(tr.od[0] > 0.5 && tr.od[1] > 0.5 && tr.od[2] <= 0.5), "octant leaked: {:?}", tr.od);
            }
        }
        let mut p2 = test_params();
        p2.ow_holdout = vec!["only_octant".into()];
        let st2 = build_life(123, 240, &p2);
        let in_oct = st2.trees.iter().filter(|t| !t.is_salient_poison && !t.silent && t.od[0] > 0.5 && t.od[1] > 0.5 && t.od[2] <= 0.5).count();
        assert!(in_oct > 0, "only_octant should generate trees in the held-out octant");
    }

    #[test]
    fn references_use_real_smell_reflex_and_penalize_mouth_shut() {
        let p = test_params();
        let st = build_life(99, 240, &p);
        let tot_ref: f64 = st.ref_reflex.iter().sum();
        let tot_grd: f64 = st.ref_greedy.iter().sum();
        let tot_orc: f64 = st.ref_oracle.iter().sum();
        assert!(tot_ref >= 0.0, "best memoryless reflex must be >= mouth_shut (0), got {}", tot_ref);
        assert!(tot_orc > tot_grd && tot_orc > tot_ref, "orc={} grd={} ref={}", tot_orc, tot_grd, tot_ref);
        // Under real taste_cost/time and unknown salient_od, `eat_visible` can be <= 0, so check safe food gap directly.
        let mut p_safe = p.clone();
        p_safe.ow_safe_base_frac = 0.45;
        let st_s = build_life(99, 240, &p_safe);
        let m_shut = OwMetrics::new();
        let s_shut = surplus_score(&m_shut, &st_s.ref_reflex, &st_s.ref_oracle, &st_s.mod_weights);
        assert!(s_shut < 0.0, "mouth_shut must score strictly negative when a memoryless baseline is positive, got {}", s_shut);
    }

    #[test]
    fn salient_od_changes_across_lives_and_is_not_known_by_reflex() {
        let p = test_params();
        let st1 = build_life(11, 240, &p);
        let st2 = build_life(22, 240, &p);
        assert!(od_dist(&st1.rules.salient_od, &st2.rules.salient_od) > 0.05, "salient_od must vary across lives");
        for tr in &st1.trees {
            if !tr.is_salient_poison && !tr.silent && !tr.noisy_tv && tr.is_known_sp && !tr.is_signpost {
                assert!(od_dist(&tr.od, &st1.rules.salient_od) >= 0.21, "non-salient odour too close to salient_od");
            }
        }
        let (_e, m, _) = run_world_policy("owreflex", 202, 120.0, true);
        let m = m.expect("reflex metrics");
        assert!(m.salient_hit > 0, "honest memoryless owreflex must hit unknown salient poison traps, got salient_hit={}", m.salient_hit);
    }

    #[test]
    fn smell_lead_and_bite_delay_allow_avoidance_before_harm() {
        use crate::genome::{default_founders, FoundersFile};
        use crate::params::{default_species, BAND0, DT};
        use crate::world::World;
        let mut p = test_params();
        p.w = 12000.0; p.h = 80.0; // 100 px tree spacing (matches ow1 training worlds)
        p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false;
        p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.predation = false;
        p.floor_da = 0; p.floor_plastic = 0; p.floor_eta = 0.0;
        p.track_policy = "owreflex".into();
        let g = default_founders().lineages[0].genome_list()[0].clone();
        let ff = FoundersFile {
            world: None,
            lineages: vec![crate::genome::FounderLineage { name: "t".into(), count: 1, genome: Some(g), genomes: None }],
        };
        let mut w = World::new(404, p, default_species(), ff);
        for a in w.agents.iter_mut() { a.immortal = true; }
        // 1. Verify pre-contact odour preview on a non-silent tree (no contact inp[2] == 0).
        let ns_ti = w.ow.as_ref().unwrap().trees.iter().position(|t| !t.silent && t.is_salient_poison).unwrap();
        let tr_x = w.trees[ns_ti].x;
        let touch_r = w.agents[0].r + w.trees[ns_ti].r + 3.0;
        w.agents[0].x = (tr_x - touch_r - 12.0).rem_euclid(w.p.w);
        w.agents[0].y = w.trees[ns_ti].y;
        w.agents[0].ang = 0.0;
        w.tick();
        assert_eq!(w.agents[0].inp[2], 0.0, "preview must not report contact yet");
        let od_sum: f64 = (0..3).map(|c| w.agents[0].inp[23 + c]).sum();
        let band_sum: f64 = (0..15).map(|b| w.agents[0].inp[BAND0 + b]).sum();
        assert!(od_sum > 0.1 && band_sum > 0.1, "pre-contact odour preview must populate inp[23..25] and BAND0");
        // 2. Verify silent tree gives NO preview.
        let s_ti = w.ow.as_ref().unwrap().trees.iter().position(|t| t.silent).unwrap();
        w.agents[0].x = (w.trees[s_ti].x - touch_r - 12.0).rem_euclid(w.p.w);
        w.agents[0].y = w.trees[s_ti].y;
        w.tick();
        assert_eq!(w.agents[0].inp[23] + w.agents[0].inp[24] + w.agents[0].inp[25], 0.0, "silent tree must not leak preview odour");
        // 3. Verify bite_delay prevents immediate trap harm on arrival (mouth open for 0.05 s < 0.16 s).
        w.agents[0].x = tr_x;
        w.agents[0].y = w.trees[ns_ti].y;
        let aid = w.agents[0].id;
        for _ in 0..((0.05 / DT).round() as usize) { w.tick(); }
        let traps_early = w.ow.as_ref().unwrap().metrics.get(&aid).map(|m| m.traps_hit).unwrap_or(0);
        assert_eq!(traps_early, 0, "trap must NOT bite before ow_bite_delay=0.16s");
    }

    #[test]
    fn tasting_costs_energy_and_time() {
        use crate::genome::{default_founders, FoundersFile};
        use crate::params::{default_species, DT};
        use crate::world::World;
        let mut p = test_params();
        p.w = 12000.0; p.h = 80.0; // 100 px tree spacing (matches ow1 training worlds)
        p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false;
        p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.predation = false;
        p.floor_da = 0; p.floor_plastic = 0; p.floor_eta = 0.0;
        p.track_policy = "owgreedy".into();
        let g = default_founders().lineages[0].genome_list()[0].clone();
        let ff = FoundersFile {
            world: None,
            lineages: vec![crate::genome::FounderLineage { name: "t".into(), count: 1, genome: Some(g), genomes: None }],
        };
        let mut w = World::new(505, p, default_species(), ff);
        for a in w.agents.iter_mut() { a.immortal = true; }
        let trap_ti = w.ow.as_ref().unwrap().trees.iter().position(|t| !t.silent && t.is_trap && !t.is_salient_poison).unwrap();
        let harm = w.ow.as_ref().unwrap().trees[trap_ti].harm;
        let aid = w.agents[0].id;
        w.agents[0].x = w.trees[trap_ti].x;
        w.agents[0].y = w.trees[trap_ti].y;
        w.agents[0].food_e = 0.0;
        w.tick();
        let expected = -30.0 - harm * 0.2;
        assert!((w.agents[0].food_e - expected).abs() < 1e-6, "got {}, expected {}", w.agents[0].food_e, expected);
        let busy = w.ow.as_ref().unwrap().taste_busy_until.get(&aid).copied().unwrap_or(0.0);
        assert!(busy > w.t + 0.5, "taste pause must hold agent for ow_taste_time=0.6s");
        let x0 = w.agents[0].x;
        for _ in 0..((0.3 / DT).round() as usize) { w.tick(); }
        assert!((w.agents[0].x - x0).abs() < 1e-6, "agent must pause (fwd=0) during taste chewing delay");
    }

    #[test]
    fn lap_redraw_preserves_rules_and_permutes_ring() {
        let p = test_params();
        let mut st = build_life(55, 120, &p);
        let rules_before = st.rules.clone();
        let ods_before: Vec<[f64; 3]> = st.trees.iter().map(|t| t.od).collect();
        on_enter(&mut st, 1, 0, 1.0, true, 1.0, 120.0);
        assert!(st.cur_tree.contains_key(&1));
        redraw_lap(&mut st, &p);
        let ods_after: Vec<[f64; 3]> = st.trees.iter().map(|t| t.od).collect();
        assert_eq!(st.lap, 1);
        assert!(st.cur_tree.is_empty());
        assert_eq!(st.rules, rules_before, "redraw_lap MUST preserve all life rules!");
        assert_ne!(ods_before, ods_after, "redraw_lap should permute ring positions");
    }

    #[test]
    fn rule_timescale_generation_shares_rules_across_lives() {
        let mut p = test_params();
        p.ow_rule_timescale = "generation".into();
        p.ow_gen_idx = 7;
        let a = build_life(1, 120, &p);
        let b = build_life(999, 120, &p);
        assert_eq!(a.rules, b.rules, "same generation must share rules across lives");
        p.ow_gen_idx = 8;
        let c = build_life(1, 120, &p);
        assert_ne!(a.rules.plane_n, c.rules.plane_n, "next generation must redraw rules");
    }

    fn run_world_policy(policy: &str, seed: u32, seconds: f64, ow_on: bool) -> (f64, Option<OwMetrics>, crate::world::World) {
        use crate::genome::{default_founders, FoundersFile};
        use crate::params::{default_species, DT};
        use crate::world::World;
        let mut p = Params::default();
        p.track_states = 120;
        p.w = 6000.0;
        p.h = 80.0;
        p.reseed = false;
        p.min_pop = 0;
        p.tree_seeds = false;
        p.tree_life = false;
        p.repro_threshold = 1e9;
        p.mate_threshold = 1e9;
        p.predation = false;
        p.floor_da = 0;
        p.floor_plastic = 0;
        p.floor_eta = 0.0;
        p.track_policy = policy.into();
        p.ow_on = ow_on;
        p.ow_mouth_cost = 1.5;
        p.ow_fleeting_w = 0.10;
        p.ow_taste_frac = 0.2;
        p.ow_taste_cost = 30.0;
        p.ow_taste_time = 0.6;
        p.ow_smell_lead = 24.0;
        p.ow_bite_delay = 0.16;
        p.ow_rand_silent_trap_frac = 0.75;
        p.ow_rand_silent_harm = 480.0;
        p.ow_signpost_dwell = 0.5;
        p.ow_safe_base_frac = 0.25;
        p.ow_life_sec = seconds;
        let g = default_founders().lineages[0].genome_list()[0].clone();
        let ff = FoundersFile {
            world: None,
            lineages: vec![crate::genome::FounderLineage { name: "t".into(), count: 1, genome: Some(g), genomes: None }],
        };
        let mut w = World::new(seed, p, default_species(), ff);
        for a in w.agents.iter_mut() { a.immortal = true; }
        let n = (seconds / DT).round() as usize;
        for _ in 0..n { w.tick(); }
        let e = w.agents[0].food_e;
        let m = w.ow.as_ref().and_then(|s| s.metrics.get(&w.agents[0].id).cloned());
        (e, m, w)
    }

    #[test]
    fn world_byte_identical_when_ow_off() {
        let (e1, m1, w1) = run_world_policy("tour", 101, 20.0, false);
        let (e2, m2, w2) = run_world_policy("tour", 101, 20.0, false);
        assert!(m1.is_none() && m2.is_none());
        assert!(w1.ow.is_none() && w2.ow.is_none());
        assert_eq!(e1.to_bits(), e2.to_bits());
        assert_eq!(w1.agents[0].x.to_bits(), w2.agents[0].x.to_bits());
        assert_eq!(w1.agents[0].eaten, w2.agents[0].eaten);
    }

    #[test]
    fn world_policy_ordering_and_anticipation_index() {
        let (e_ref, m_ref, _) = run_world_policy("owreflex", 202, 120.0, true);
        let (e_grd, m_grd, _) = run_world_policy("owgreedy", 202, 120.0, true);
        let (e_orc, m_orc, _) = run_world_policy("oworacle", 202, 120.0, true);
        let m_orc = m_orc.expect("oracle metrics");
        let m_grd = m_grd.expect("greedy metrics");
        let m_ref = m_ref.expect("reflex metrics");
        assert!(e_orc > e_grd, "oracle {} should beat greedy {}", e_orc, e_grd);
        assert!(e_orc > e_ref, "oracle {} should beat smell_reflex {}", e_orc, e_ref);
        assert!(m_orc.anticipation_index() > 0.5, "oracle ant_idx={}", m_orc.anticipation_index());
        assert!(m_grd.taste_count > 0, "greedy should taste traps (1/10 cost)");
        assert_eq!(m_ref.taste_count, 0);
        // Real smell reflex opens its mouth on visible non-salient trees (no longer 0.0!).
        assert!(m_ref.mouth_open_frac() > 0.05, "owreflex must be a real smell reflex, got mouth={}", m_ref.mouth_open_frac());
    }

    #[test]
    fn world_silent_masking_and_tasting_fraction_and_signpost() {
        use crate::genome::{default_founders, FoundersFile};
        use crate::params::{default_species, BAND0, DT};
        use crate::world::World;
        let mut p = Params::default();
        p.track_states = 120;
        p.w = 6000.0;
        p.h = 80.0;
        p.reseed = false; p.min_pop = 0; p.tree_seeds = false; p.tree_life = false;
        p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.predation = false;
        p.floor_da = 0; p.floor_plastic = 0; p.floor_eta = 0.0;
        p.ow_on = true;
        p.ow_taste_frac = 0.1;
        p.ow_signpost_dwell = 0.5;
        p.ow_fleeting_w = 0.10;
        p.track_policy = "oworacle".into();
        let g = default_founders().lineages[0].genome_list()[0].clone();
        let ff = FoundersFile {
            world: None,
            lineages: vec![crate::genome::FounderLineage { name: "t".into(), count: 1, genome: Some(g), genomes: None }],
        };
        let mut w = World::new(303, p, default_species(), ff);
        assert_eq!(w.agents.len(), 1, "ow1 test world must spawn strictly 1 agent");
        for a in w.agents.iter_mut() { a.immortal = true; }
        let silent_ti = w.ow.as_ref().unwrap().trees.iter().position(|t| t.silent).expect("has silent tree");
        w.agents[0].x = w.trees[silent_ti].x;
        w.agents[0].y = w.trees[silent_ti].y;
        w.tick();
        assert_eq!(w.agents[0].inp[23], 0.0);
        assert_eq!(w.agents[0].inp[24], 0.0);
        assert_eq!(w.agents[0].inp[25], 0.0);
        for i in 0..4 { assert_eq!(w.agents[0].inp[10 + i], 0.0); }
        for b in 0..15 { assert_eq!(w.agents[0].inp[BAND0 + b], 0.0); }
        let sp_ti = w.ow.as_ref().unwrap().trees.iter().position(|t| t.is_signpost).expect("has signpost");
        let aid = w.agents[0].id;
        w.agents[0].x = w.trees[sp_ti].x;
        w.agents[0].y = w.trees[sp_ti].y;
        w.ow.as_mut().unwrap().last_x.remove(&aid);
        for _ in 0..((0.8 / DT).round() as usize) {
            if w.ow.as_ref().unwrap().signpost_done.get(&aid).copied().unwrap_or(false) { break; }
            w.tick();
        }
        let ows = w.ow.as_ref().unwrap();
        assert!(ows.revealed_segs.get(&aid).map(|m| !m.is_empty()).unwrap_or(false));
    }

    #[test]
    fn rand_silent_traps_punish_always_open_below_reflex_and_oracle() {
        use crate::genome::{default_founders, FoundersFile};
        use crate::params::{default_species, DT};
        use crate::world::World;
        for tpl in ["successor", "after_repeat", "count"] {
            let mut p = test_params();
            p.w = 18000.0;
            p.h = 80.0;
            p.track_states = 180;
            p.ow_templates = vec![tpl.into()];
            p.ow_weights = vec![1.0];
            p.ow_life_sec = 200.0;
            // 1. Check analytic references across 16 seeds.
            let mut sum_aopen = 0.0f64;
            let mut sum_ref = 0.0f64;
            let mut sum_orc = 0.0f64;
            let mut sum_eat_vis = 0.0f64;
            for s in 0..16u32 {
                let st = build_life(8000 + s, 180, &p);
                let tid = template_idx(tpl).unwrap();
                for tr in &st.trees {
                    if tr.rand_silent {
                        assert_eq!(tr.mod_id, tid, "rand_silent must inherit {} mod_id", tpl);
                    }
                }
                let tot_ao: f64 = st.ref_always_open.iter().sum();
                let tot_rf: f64 = st.ref_reflex.iter().sum();
                let tot_or: f64 = st.ref_oracle.iter().sum();
                sum_aopen += tot_ao;
                sum_ref += tot_rf;
                sum_orc += tot_or;
                let mc = p.ow_mouth_cost * 0.6;
                sum_eat_vis += st.trees.iter().filter(|t| !t.silent).map(|t| if t.is_trap { -t.harm - mc } else { t.energy - mc }).sum::<f64>();
            }
            assert!(sum_aopen < sum_orc * 0.5, "{tpl}: always_open {sum_aopen:.0} must be far below oracle {sum_orc:.0}");
            assert!(sum_aopen <= sum_ref + 1e-6, "{tpl}: always_open {sum_aopen:.0} must be <= ref_reflex {sum_ref:.0}");
            assert!(sum_aopen < sum_eat_vis, "{tpl}: always_open {sum_aopen:.0} must be < eat_visible {sum_eat_vis:.0}");

            // 2. Check live Rust scripted policies on the actual 1D ring.
            let run_pol = |pol: &str| -> f64 {
                let mut pp = p.clone();
                pp.reseed = false; pp.min_pop = 0; pp.tree_seeds = false; pp.tree_life = false;
                pp.repro_threshold = 1e9; pp.mate_threshold = 1e9; pp.predation = false;
                pp.floor_da = 0; pp.floor_plastic = 0; pp.floor_eta = 0.0;
                pp.track_policy = pol.into();
                let g = default_founders().lineages[0].genome_list()[0].clone();
                let ff = FoundersFile {
                    world: None,
                    lineages: vec![crate::genome::FounderLineage { name: "t".into(), count: 1, genome: Some(g), genomes: None }],
                };
                let mut w = World::new(9100001, pp, default_species(), ff);
                for a in w.agents.iter_mut() { a.immortal = true; }
                let n = (200.0 / DT).round() as usize;
                for _ in 0..n { w.tick(); }
                let aid = w.agents[0].id;
                w.ow.as_ref().unwrap().metrics.get(&aid).unwrap().total_energy
            };
            let e_ao = run_pol("owalwaysopen");
            let e_rf = run_pol("owreflex");
            let e_or = run_pol("oworacle");
            assert!(e_ao < e_or - 1000.0, "{tpl}: live always_open {e_ao:.0} must be clearly below oracle {e_or:.0}");
            assert!(e_ao <= e_rf + 200.0, "{tpl}: live always_open {e_ao:.0} must be below/near reflex {e_rf:.0}");
        }
    }
}
