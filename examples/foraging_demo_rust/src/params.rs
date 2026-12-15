use serde::{Deserialize, Serialize};
pub const DT: f64 = 1.0 / 30.0;
/// Inputs every brain has (sensory cells made at the start of development)
pub const NIN_BASE: usize = 33;
/// All inputs: the base ones, the taste inputs (fruit of species k under the mouth; sensory cells only in brains whose
/// genome has the `taste_cells` stage) and the social inputs (other foragers seen eating, left / right; sensory cells
/// only with the `social_cells` stage)
pub const NIN: usize = 38;
/// First taste input (taste0, taste1, taste2)
pub const TASTE0: usize = NIN_BASE;
/// First social input (seeL, seeR)
pub const SEE0: usize = NIN_BASE + 3;
pub const NOUT: usize = 8;
pub const SENSOR_TYPE: i32 = 8;
pub const MOTOR_TYPE: i32 = 9;
pub const TAG_K: usize = 9;
pub const TAG_SENS: usize = 0;
pub const TAG_TOUCH: usize = 1;
pub const TAG_DIET: usize = 2;
pub const TAG_REWARD: usize = 3;
pub const TAG_MOT: usize = 4;
#[allow(dead_code)]
pub const TAG_INT: usize = 5;
#[allow(dead_code)]
pub const TAG_INH: usize = 6;
#[allow(dead_code)]
pub const TAG_DA: usize = 7;
#[allow(dead_code)]
pub const TAG_NM: usize = 8;
pub const IN_LABELS: [&str; NIN] = [
"bias", "energy", "mouth", "bump", "clock", "speed",
"T0", "T1", "T2", "T3",
"F0", "F1", "F2", "F3",
"A0", "A1", "A2", "A3",
"partner",
"X0", "X1", "X2", "X3",
"S0", "S1", "S2",
"good", "bad", "day",
"odorL", "odorR", "headS", "headC",
"taste0", "taste1", "taste2",
"seeL", "seeR",
];
pub const OUT_LABELS: [&str; NOUT] = [
"fwd+", "fwd-", "left", "right", "eat", "bite", "repro", "mate",
];
pub const TRANSMITTERS: [&str; 5] = ["glu", "gaba", "da", "ach", "5ht"];
#[derive(Clone, Copy)]
pub struct ReceptorSpec {
pub name: &'static str,
pub tx_idx: usize,
pub sign: f64,
pub gain: f64,
pub immature: f64,
}
pub const RECEPTORS: [ReceptorSpec; 8] = [
ReceptorSpec { name: "AMPA", tx_idx: 0, sign: 1.0, gain: 1.0, immature: 1.0 },
ReceptorSpec { name: "NMDA", tx_idx: 0, sign: 1.0, gain: 0.5, immature: 1.0 },
ReceptorSpec { name: "GABA_A", tx_idx: 1, sign: -1.0, gain: 1.0, immature: 1.0 },
ReceptorSpec { name: "GABA_B", tx_idx: 1, sign: -1.0, gain: 0.5, immature: -1.0 },
ReceptorSpec { name: "D1", tx_idx: 2, sign: 1.0, gain: 0.5, immature: 1.0 },
ReceptorSpec { name: "D2", tx_idx: 2, sign: -1.0, gain: 0.5, immature: -1.0 },
ReceptorSpec { name: "nAChR", tx_idx: 3, sign: 1.0, gain: 1.0, immature: 1.0 },
ReceptorSpec { name: "5HT1A", tx_idx: 4, sign: -1.0, gain: 0.5, immature: -1.0 },
];
pub fn receptor_index(name: &str) -> Option<usize> {
RECEPTORS.iter().position(|r| r.name == name)
}
pub fn transmitter_index(name: &str) -> Option<usize> {
TRANSMITTERS.iter().position(|&t| t == name)
}
pub fn io_position(role: u8, k: usize) -> [f64; 3] {
if role == 1 {
let l = IN_LABELS[k];
let pos = match l {
"bias" => Some((0.5, 0.92)),
"clock" => Some((0.3, 0.92)),
"speed" => Some((0.7, 0.92)),
"odorL" => Some((0.08, 0.66)),
"odorR" => Some((0.92, 0.66)),
"headS" => Some((0.45, 0.45)),
"headC" => Some((0.55, 0.45)),
"mouth" => Some((0.5, 0.27)),
"S0" => Some((0.35, 0.24)),
"S1" => Some((0.5, 0.21)),
"S2" => Some((0.65, 0.24)),
"day" => Some((0.2, 0.24)),
"energy" => Some((0.8, 0.24)),
"partner" => Some((0.85, 0.1)),
"good" => Some((0.35, 0.05)),
"bad" => Some((0.65, 0.05)),
"bump" => Some((0.5, 0.05)),
"taste0" => Some((0.4, 0.3)),
"taste1" => Some((0.5, 0.31)),
"taste2" => Some((0.6, 0.3)),
"seeL" => Some((0.12, 0.78)),
"seeR" => Some((0.88, 0.78)),
_ => None,
};
if let Some((y, z)) = pos {
return [0.03, y, z];
}
let b = l.as_bytes();
let g = match b[0] as char {
'T' => 0.0,
'F' => 1.0,
'A' => 2.0,
'X' => 3.0,
_ => 0.0,
};
let i = (b[1] - b'0') as f64;
[0.03, 0.2 + 0.2 * i, 0.74 - 0.06 * g]
} else {
const MOTOR_POS: [[f64; 3]; NOUT] = [
[0.97, 0.4, 0.9],
[0.97, 0.6, 0.9],
[0.97, 0.3, 0.65],
[0.97, 0.7, 0.65],
[0.97, 0.5, 0.24],
[0.97, 0.5, 0.34],
[0.97, 0.3, 0.05],
[0.97, 0.7, 0.05],
];
MOTOR_POS[k]
}
}
pub fn io_tag(role: u8, k: usize) -> Vec<f64> {
let mut e = vec![0.0; TAG_K];
if role == 2 {
e[TAG_MOT] = 1.0;
return e;
}
let l = IN_LABELS[k];
e[TAG_SENS] = 1.0;
if l == "bump" || (l.starts_with('T') && l.len() == 2) {
e[TAG_TOUCH] = 1.0;
}
if l.starts_with('X') && l.len() == 2 {
e[TAG_DIET] = 1.0;
}
if l == "good" {
e[TAG_REWARD] = 1.0;
}
e
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Params {
#[serde(rename = "W")]
pub w: f64,
#[serde(rename = "H")]
pub h: f64,
pub tree_life: bool,
pub tree_seeds: bool,
pub habitat_on: bool,
/// chance that a new tree (at the start or from a seed) is of a random species instead of its patch's or its parent's
/// (0 = one-species patches, as before; 1 = species mixed everywhere)
pub tree_mix: f64,
pub show_habitat: bool,
pub max_trees: usize,
pub tree_spacing: f64,
pub regrow_mul: f64,
pub fruit_mul: f64,
pub metab: f64,
pub move_cost: f64,
pub brain_upkeep: f64,
pub syn_cost: f64,
pub cell_cost: f64,
pub spike_cost: f64,
/// energy per second per plastic synapse, times the genome's learning rate eta (a cost of learning; 0 = none)
pub plast_cost: f64,
pub body_size: f64,
pub body_speed: f64,
pub clock_f: f64,
pub whisk_ang_out: f64,
pub whisk_ang_in: f64,
pub whisk_len_out: f64,
pub whisk_len_in: f64,
pub pred_size: f64,
pub pred_speed: f64,
pub pred_whisk_len_out: f64,
pub pred_whisk_len_in: f64,
pub toxic_rule: String,
pub toxic_period: f64,
pub day_period: f64,
pub toxic_harm: f64,
pub toxic_ramp: f64,
pub min_path: usize,
pub min_indirect: f64,
pub learn_scale: f64,
pub plast_tau: f64,
pub da_space: f64,
pub da_tau: f64,
pub da_burst_max: f64,
pub da_dip_gain: f64,
pub reward_fallback: bool,
/// Third factor of the learning rule: "cells" (the phasic firing of the brain's dopamine cells, spread by daSpace) or
/// "meals" (the body's meal signal: +1 per good meal, -2 per toxic meal, decaying in 1 s, on every plastic synapse)
pub reward_source: String,
/// Rule epochs (0 = off): every `rule_epoch` seconds the world draws a new rule from `rule_families`; while on, toxicRule
/// is ignored. Families: "species" (one species toxic), "rich" (one species gives `rule_rich_mul` times its energy),
/// "time" (all fruit toxic by day or at night), "conj" (one species toxic only by day or only at night), "delayed" (one
/// species toxic, its harm felt only `rule_delay` seconds after the meal), "timetable" (every tree gets a new random
/// ripening phase)
pub rule_epoch: f64,
/// Comma-separated rule families drawn at each epoch
pub rule_families: String,
/// Energy multiplier of the rich species ("rich" family)
pub rule_rich_mul: f64,
/// Delay (s) between a toxic meal and its harm in the "delayed" family
pub rule_delay: f64,
/// rule family "sequence": the window (s) after a meal of the species `prev` in which species `sp` is rich (else toxic)
pub rule_seq_window: f64,
/// The meal signal of a good meal grows with the energy gained (energy / 25) instead of a constant +1
pub reward_by_energy: bool,
/// rules drawn from their own random numbers, a function of the world seed and the epoch only: every world of a seed
/// meets the same rules at the same times, whatever lives in it (paired comparisons); false = the world's random numbers
pub rule_seeded: bool,
/// the good-meal signal is multiplied by 2 x hunger (1 - energy / maxEnergy, before the meal): a meal is worth more when
/// hungry (homeostatic reward); the harm of toxic meals is unchanged
pub reward_by_need: bool,
/// reward prediction error (2026-12-06): when > 0, the signal of a good meal (after rewardByEnergy and rewardByNeed) is
/// its value minus the animal's running mean of good-meal values, and that mean moves toward each new value by this
/// fraction. A meal better than usual raises the plastic weights, one worse than usual lowers them; 0 = off (as before)
pub reward_rpe: f64,
/// a delayed-toxic meal gives the good-meal signal (and good = 1) when eaten, as a food that tastes normal; only the harm
/// comes later. Without it the missing signal at the meal tells a brain which fruit will harm it (batch v8 used that shortcut)
pub delay_sweet: bool,
/// 1D track (2026-12-07, batch tr1): when > 0, the world is a ring track with this many states (trees) at equal spacing
/// on one line (species 0, 1, 2, 0, 1, 2, ...); the animal only runs forward along it (turning is ignored), passes
/// through the states, tastes (smells) the state it stands in whether or not fruit is left, can eat only when nearly
/// stopped (forward output below `trackStop`), and sees no species or fruit ahead (no whisker species, no fruit signal,
/// no smell). The day input is the context of the side screens. 0 = the 2D orchard (unchanged)
pub track_states: usize,
/// 1D track: the forward output under which the animal counts as stopped and may eat
pub track_stop: f64,
/// 1D track: record every visit of a state (enter, leave, species, meals) for `micro --events`
pub track_log: bool,
/// 1D track: a scripted reference policy instead of the brain's motor outputs: "camp" (stop at the first state and stay),
/// "tour" (run, stop at every state while it has fruit, eat whatever it is), "oracle" (as tour, but skip every state that
/// is bad now: knows the rule, an upper bound), "learn1" (as tour, but avoid a species for the rest of the epoch after a
/// toxic meal there: one-shot aversion, no model), "infer" (learn1, and knows which two species are coupled: a meal at one
/// tells what the other gives now); "" = the brain (default)
pub track_policy: String,
/// 1D track (2026-12-09, batch tr3): the state's odour also reaches the brain on the inputs a 2D animal uses for what
/// its whiskers touch: the species input of the state's species (whether or not fruit is left) and the four fruit inputs
/// (when fruit is left), but only while the animal stands in the state (nothing is sensed ahead). Without it (tr1, tr2) the
/// odour reached only the taste input, which a 2D brain gets only at contact. false = as tr1 and tr2
pub track_whisker_odour: bool,
/// 1D track (2026-12-11, batch pt1): the three-patch task of Zeraati et al. (CCN 2025) on a 3-state ring. Standing in state i,
/// each eating attempt (one every `patchIsi` s, plus `patchHandling` s after a reward) gives one meal of `patchEnergy` with
/// probability p_i; a reward depletes it, p_i <- max(patchD p_i, patchPMin). A state with nobody in it replenishes towards
/// its maximum: p <- p_max - (p_max - p) patchR^(dt / patchTau). `patchShuffle`: the maxima are permuted at each life
/// (from the world seed), so that which state is rich must be learned during life. No toxic rule in these worlds.
pub patch_task: bool,
pub patch_p_max: Vec<f64>,
pub patch_d: f64,
pub patch_p_min: f64,
pub patch_r: f64,
pub patch_tau: f64,
pub patch_isi: f64,
pub patch_handling: f64,
pub patch_energy: f64,
pub patch_shuffle: bool,
/// patch task (batch pt2, 2026-12-12): if not empty, the regrowth time patchTau is drawn at each life from this set
/// (uniformly, from the world seed), so that a fixed rule tuned to one regrowth rate cannot win
pub patch_tau_set: Vec<f64>,
/// patch task (batch pt1 T3-T4): override visit lengths (25% forced short 0.4*med, 25% forced long 1.6*med)
pub patch_force: bool,
/// patch task (batch pt1 T3-T4): median stay duration (s) per state used when patchForce is true
pub patch_force_med: Vec<f64>,
/// GA lives (`ga`, src/ga.rs): only the meals from this time on (s) count in a life's score (patch task: the patches start
/// full and recover slowly, so the start of a life says little about the long-run rate). 0 = the whole life
pub count_from: f64,
/// threshold of the scripted policy "patchTheta" (patch task)
pub track_policy_theta: f64,
pub allow_by_hand: bool,
pub fixed_pipeline: bool,
pub elig_tau: f64,
/// Slow synaptic tag decay time constant (s, 0 = off): bridges 20-90 s poison delays via a two-stage tag (elig_a -> elig_b)
pub elig_slow_tau: f64,
/// Slow synaptic tag rise / transfer time constant (s) from stage A into stage B
pub elig_slow_rise: f64,
/// Multiplier on slow-tag dopamine plasticity relative to fast eligibility
pub elig_slow_scale: f64,
/// When true, stage-A slow tag captures coactivity weighted by meal salience (inp[26]+inp[27]), which is identical for safe and sweet-delayed toxic fruit
pub slow_tag_gate_meal: bool,
/// When true, slow credit assignment uses a 4-stage Erlang delay cascade (peaks at 3*elig_slow_rise s) gated on malaise (da_sig < 0) and heterosynaptically mean-centered per postsynaptic neuron
pub slow_tag_norm: bool,
/// Unsupervised associative Hebbian plasticity scale on internal hidden->hidden synapses (0 = off)
pub hebb_scale: f64,
/// Presynaptic trace time constant (s) for unsupervised associative learning of co-occurring / sequential states
pub hebb_tau: f64,
/// Slow running-mean firing rate time constant (s) used for covariance centering in Hebbian learning
pub hebb_avg_tau: f64,
/// Oja-style quadratic normalization coefficient keeping associative weights bounded
pub hebb_decay: f64,
/// Maximum evolvable slow working-memory time constant (s, 0 = off)
pub wm_max_tau: f64,
/// Gain multiplier for slow recurrent working-memory current
pub wm_scale: f64,
/// Duration of neutral Phase 1 (s) in the "precond" sensory-preconditioning world before Phase 2 revaluation
pub precond_phase1: f64,
/// Center-to-center distance (px) between paired (A, B) states during Phase 1 of "precond"
pub precond_close_dx: f64,
/// Adds switchable plastic associative projections between Kenyon cells (region 4) and inhibitory region 3 (p0 = 0 mutable)
pub add_assoc: bool,
pub cov_trace: bool,
pub avg_tau: f64,
pub homeo_rate: f64,
pub istdp: f64,
pub ach_gain: f64,
pub ht_gain: f64,
pub smell_range: f64,
/// How far a forager sees another forager eat (social inputs seeL / seeR, only in brains with the `social_cells` stage)
pub social_range: f64,
/// Rust only (off = 0, the HTML game has no such setting): each new tree draws its own season phase uniformly in
/// [0, treePhaseJitter) (as a per-tree override), so trees of one species ripen at different times.
pub tree_phase_jitter: f64,
/// Rust only (off by default): before a new world starts, every founder genome gets, in its first grow_axons stage, one
/// projection from each hidden region (1-5) to itself, plastic, with p0 = 0 (no synapse, no random draw) as a mutable gene
/// in [0, 1]: recurrent loops become reachable by mutation. Idempotent (tagged "recur").
pub add_recurrent: bool,
/// switchable projections (p0 = 0, mutable) from sensory inputs that no projection of a founder genome reads, to the hidden
/// cells and to the outputs: "" (none), a list of input labels ("energy") or "unconnected" (every base input not read)
pub sense_links: String,
pub toxic_delay: f64,
#[serde(rename = "floorDA")]
pub floor_da: usize,
pub floor_plastic: usize,
pub floor_eta: f64,
pub ticks: usize,
pub sensor_hz: f64,
pub motor_rate: f64,
pub motor_tau: f64,
pub dev_max_cells: usize,
pub dev_max_syn: usize,
pub dev_max_nodes: usize,
pub max_energy: f64,
pub start_energy: f64,
pub repro_threshold: f64,
pub repro_mode: String,
pub child_frac: f64,
pub repro_cost: f64,
pub lifespan: f64,
pub max_pop: usize,
pub min_pop: usize,
pub reseed: bool,
pub max_speed: f64,
pub max_turn: f64,
pub predation: bool,
pub bite_rate: f64,
pub bite_eff: f64,
pub corpse_frac: f64,
pub pred_bite_rate: f64,
pub pred_bite_eff: f64,
pub pred_metab: f64,
pub pred_max: usize,
pub pred_min: usize,
pub cannibal: bool,
pub foragers_eat_meat: bool,
pub sex_mode: String,
pub sexes: String,
pub mate_mode: String,
pub mate_threshold: f64,
pub mate_cooldown: f64,
pub mate_max_dist: f64,
pub speciation: bool,
pub species_dist: f64,
pub species_rep_every: f64,
pub mate_disjoint: f64,
pub asex_factor: f64,
pub mut_rate: f64,
pub mut_w: f64,
pub mut_sd: f64,
pub mut_add_syn: f64,
pub mut_del_syn: f64,
pub mut_add_node: f64,
pub mut_del_node: f64,
pub mut_stage_add: f64,
pub mut_stage_del: f64,
pub mut_stage_dup: f64,
pub mut_stage_swap: f64,
pub mut_stage_toggle: f64,
pub mut_eta: f64,
}
impl Default for Params {
fn default() -> Self {
Self {
w: 3200.0,
h: 2000.0,
tree_life: true,
tree_seeds: true,
habitat_on: true,
tree_mix: 0.0,
show_habitat: true,
max_trees: 200,
tree_spacing: 42.0,
regrow_mul: 1.5,
fruit_mul: 1.0,
metab: 0.8,
move_cost: 1.2,
brain_upkeep: 0.6,
syn_cost: 0.0,
cell_cost: 0.0,
spike_cost: 0.0,
plast_cost: 0.0,
body_size: 8.0,
body_speed: 1.0,
clock_f: 0.3,
whisk_ang_out: 1.1,
whisk_ang_in: 0.35,
whisk_len_out: 42.0,
whisk_len_in: 55.0,
pred_size: 10.0,
pred_speed: 1.25,
pred_whisk_len_out: 60.0,
pred_whisk_len_in: 80.0,
toxic_rule: "daynight".into(),
toxic_period: 150.0,
day_period: 60.0,
toxic_harm: 1.0,
toxic_ramp: 0.0,
min_path: 6,
min_indirect: 0.6,
learn_scale: 4000.0,
plast_tau: 300.0,
da_space: 0.3,
da_tau: 5.0,
da_burst_max: 2.0,
da_dip_gain: 3.0,
reward_fallback: false,
reward_source: "cells".into(),
rule_epoch: 0.0,
rule_families: "species,rich,time,conj,timetable".into(),
rule_rich_mul: 3.0,
rule_delay: 20.0,
rule_seq_window: 20.0,
reward_by_energy: false,
rule_seeded: false,
reward_by_need: false,
reward_rpe: 0.0,
delay_sweet: false,
track_states: 0,
track_stop: 0.2,
track_log: false,
track_policy: String::new(),
track_whisker_odour: false,
patch_task: false,
patch_p_max: vec![0.7, 1.0, 0.3],
patch_d: 0.9,
patch_p_min: 0.2,
patch_r: 0.9,
patch_tau: 36.0,
patch_isi: 2.0,
patch_handling: 0.5,
patch_energy: 25.0,
patch_shuffle: true,
count_from: 0.0,
patch_tau_set: Vec::new(),
patch_force: false,
patch_force_med: Vec::new(),
track_policy_theta: 0.5,
allow_by_hand: false,
fixed_pipeline: true,
elig_tau: 2.0,
elig_slow_tau: 0.0,
elig_slow_rise: 15.0,
elig_slow_scale: 0.12,
slow_tag_gate_meal: false,
slow_tag_norm: false,
hebb_scale: 0.0,
hebb_tau: 2.5,
hebb_avg_tau: 30.0,
hebb_decay: 0.5,
wm_max_tau: 0.0,
wm_scale: 2.0,
precond_phase1: 240.0,
precond_close_dx: 57.0,
add_assoc: false,
cov_trace: false,
avg_tau: 1.0,
homeo_rate: 0.5,
istdp: 1.0,
ach_gain: 1.0,
ht_gain: 0.3,
smell_range: 150.0,
social_range: 200.0,
tree_phase_jitter: 0.0,
add_recurrent: false,
sense_links: String::new(),
toxic_delay: 0.0,
floor_da: 2,
floor_plastic: 10,
floor_eta: 0.1,
ticks: 10,
sensor_hz: 300.0,
motor_rate: 0.15,
motor_tau: 0.12,
dev_max_cells: 160,
dev_max_syn: 2500,
dev_max_nodes: 2500,
max_energy: 200.0,
start_energy: 80.0,
repro_threshold: 140.0,
repro_mode: "auto".into(),
child_frac: 0.45,
repro_cost: 5.0,
lifespan: 400.0,
max_pop: 350,
min_pop: 16,
reseed: true,
max_speed: 70.0,
max_turn: 3.5,
predation: false,
bite_rate: 40.0,
bite_eff: 0.6,
corpse_frac: 0.3,
pred_bite_rate: 80.0,
pred_bite_eff: 0.8,
pred_metab: 0.6,
pred_max: 40,
pred_min: 4,
cannibal: false,
foragers_eat_meat: true,
sex_mode: "mixed".into(),
sexes: "herm".into(),
mate_mode: "auto".into(),
mate_threshold: 90.0,
mate_cooldown: 6.0,
mate_max_dist: 0.2,
speciation: true,
species_dist: 0.2,
species_rep_every: 30.0,
mate_disjoint: 0.25,
asex_factor: 1.25,
mut_rate: 2.0,
mut_w: 0.08,
mut_sd: 0.06,
mut_add_syn: 0.0,
mut_del_syn: 0.0,
mut_add_node: 0.0,
mut_del_node: 0.0,
mut_stage_add: 0.01,
mut_stage_del: 0.01,
mut_stage_dup: 0.01,
mut_stage_swap: 0.01,
mut_stage_toggle: 0.005,
mut_eta: 0.075,
}
}
}
#[derive(Clone, Copy, Debug)]
pub struct SpeciesBody {
pub size: f64,
pub speed: f64,
pub clock_f: f64,
pub w_ang: [f64; 4],
pub w_len: [f64; 4],
}
impl Params {
#[inline]
pub fn species_body(&self, pred: bool) -> SpeciesBody {
SpeciesBody {
size: if pred { self.pred_size } else { self.body_size },
speed: if pred { self.pred_speed } else { self.body_speed },
clock_f: self.clock_f,
w_ang: [-self.whisk_ang_out, -self.whisk_ang_in, self.whisk_ang_in, self.whisk_ang_out],
w_len: if pred {
[self.pred_whisk_len_out, self.pred_whisk_len_in, self.pred_whisk_len_in, self.pred_whisk_len_out]
} else {
[self.whisk_len_out, self.whisk_len_in, self.whisk_len_in, self.whisk_len_out]
},
}
}
pub fn apply_overrides(&mut self, obj: &serde_json::Value) {
if let (Ok(mut cur), Some(map)) = (serde_json::to_value(&*self), obj.as_object()) {
if let Some(cm) = cur.as_object_mut() {
for (k, v) in map {
cm.insert(k.clone(), v.clone());
}
}
if let Ok(updated) = serde_json::from_value(cur) {
*self = updated;
}
}
}
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct TreeSpecies {
pub name: String,
pub color: String,
pub tau: f64,
pub period: f64,
pub phase: f64,
pub duty: f64,
pub max: f64,
pub energy: f64,
pub rot: f64,
pub life: f64,
pub mature: f64,
pub seed_every: f64,
pub disperse: f64,
pub animal: f64,
pub pref: f64,
pub tol: f64,
#[serde(default)]
pub toxic: bool,
}
impl Default for TreeSpecies {
fn default() -> Self {
Self {
name: "Species".into(),
color: "#f0b44c".into(),
tau: 25.0,
period: 0.0,
phase: 0.0,
duty: 1.0,
max: 4.0,
energy: 22.0,
rot: 0.0,
life: 1000.0,
mature: 120.0,
seed_every: 45.0,
disperse: 80.0,
animal: 0.15,
pref: 0.5,
tol: 0.25,
toxic: false,
}
}
}
/// Merges a JSON list of objects, by position, into the given tree species (keys as in `paramsdump`, camelCase).
pub fn species_with_overrides(mut sp: Vec<TreeSpecies>, ov: Option<&serde_json::Value>) -> Vec<TreeSpecies> {
if let Some(list) = ov.and_then(|v| v.as_array()) {
for (i, o) in list.iter().enumerate() {
if i >= sp.len() { break; }
if let (Ok(mut cur), Some(map)) = (serde_json::to_value(&sp[i]), o.as_object()) {
if let Some(cm) = cur.as_object_mut() { for (k, v) in map { cm.insert(k.clone(), v.clone()); } }
if let Ok(u) = serde_json::from_value(cur) { sp[i] = u; }
}
}
}
sp
}
pub fn default_species() -> Vec<TreeSpecies> {
vec![
TreeSpecies {
name: "Fig".into(), color: "#f0b44c".into(),
tau: 25.0, period: 0.0, phase: 0.0, duty: 1.0, max: 4.0, energy: 22.0, rot: 0.0,
life: 1200.0, mature: 120.0, seed_every: 45.0, disperse: 70.0, animal: 0.1, pref: 0.75, tol: 0.2,
toxic: false,
},
TreeSpecies {
name: "Plum".into(), color: "#a97ae0".into(),
tau: 12.0, period: 160.0, phase: 0.0, duty: 0.5, max: 6.0, energy: 28.0, rot: 20.0,
life: 800.0, mature: 90.0, seed_every: 35.0, disperse: 90.0, animal: 0.2, pref: 0.45, tol: 0.18,
toxic: false,
},
TreeSpecies {
name: "Olive".into(), color: "#4fb7a8".into(),
tau: 12.0, period: 160.0, phase: 0.5, duty: 0.5, max: 6.0, energy: 28.0, rot: 20.0,
life: 1500.0, mature: 150.0, seed_every: 50.0, disperse: 60.0, animal: 0.15, pref: 0.18, tol: 0.18,
toxic: false,
},
]
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeOverrides {
#[serde(skip_serializing_if = "Option::is_none")] pub tau: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub period: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub phase: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub duty: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub max: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub energy: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub rot: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub life: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub mature: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub seed_every: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub disperse: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub animal: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub pref: Option<f64>,
#[serde(skip_serializing_if = "Option::is_none")] pub tol: Option<f64>,
}
