//! Genetic algorithm in microworlds (`whisker-orchard ga`, 2026-12-05).
//!
//! Every genome lives alone, immortal, in each training microworld (as `micro`): no births, no predators, no swarm.
//! Fitness (`fitness` in the spec) = mean over the training worlds and episodes of (energy of all meals in one life) / (the
//! mean energy of the generation on the same world and seed) ("relative", run ga1), or of the share of the generation's
//! genomes beaten on that world and seed ("rank", from run ga2). The founder's energy (`baseline.json`) is only a yardstick in the logs.
//! Each generation: the `elite` best are kept unchanged (and re-evaluated on new seeds), the `parents` best are the
//! breeding pool, and every other place goes to a child of two pool members (crossover, then mutation) or, with
//! probability 1 - `cross`, to a mutated copy of one. Every genome gets a number and its parents are written down
//! (`lineage.jsonl`), so any genome can be traced back to the founder. Training seeds (1 to 899 999) change every
//! generation and are the same for all genomes of a generation; the final test uses other seeds (from 1 000 001)
//! and worlds never used in training (`test`).
//!
//! Files in OUT: `spec.json`, `baseline.json`, `lineage.jsonl` (one line per genome and generation), `progress.txt`,
//! `parents.jsonl` (the full genome of every genome that ever entered the breeding pool, once), `pool/gNNNNN.json`
//! (the breeding pool every `snapshot_every` generations), `births.jsonl` (id, generation, parents, how it was made), `state.json` (the
//! population; the run resumes from it), and at the end `final/` (`final.json`, `final_lives.json` (every life, from batch tr1), `final.md`, `final_genomes.json`,
//! `line_of_descent.jsonl`).
use crate::genome::{self, FounderLineage, FoundersFile, Genome};
use crate::params::{self, Params, TreeSpecies, DT};
use crate::rng::Mulberry32;
use crate::world::World;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn d_pop() -> usize { 256 }
fn d_elite() -> usize { 8 }
fn d_parents() -> usize { 48 }
fn d_cross() -> f64 { 0.7 }
fn d_eps() -> usize { 4 }
fn d_secs() -> f64 { 600.0 }
fn d_final_top() -> usize { 16 }
fn d_final_eps() -> usize { 24 }
fn d_hours() -> f64 { 1e9 }
fn d_snap() -> usize { 50 }
fn d_true() -> bool { true }
fn d_fitness() -> String { "relative".into() }
fn d_plateau_every() -> usize { 10 }
fn d_plateau_min_gain() -> f64 { 0.01 }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spec {
    /// founders file (its first forager genome is the founder; all its forager genomes seed generation 0)
    pub founders: String,
    /// training microworlds (presets, as `micro --params`)
    pub train: Vec<String>,
    /// held-out microworlds, used only in the final test
    #[serde(default)]
    pub test: Vec<String>,
    #[serde(default = "d_pop")]
    pub pop: usize,
    pub gens: usize,
    /// episodes (lives) per genome, per training world, per generation
    #[serde(default = "d_eps")]
    pub episodes: usize,
    #[serde(default = "d_secs")]
    pub seconds: f64,
    #[serde(default = "d_elite")]
    pub elite: usize,
    #[serde(default = "d_parents")]
    pub parents: usize,
    #[serde(default = "d_cross")]
    pub cross: f64,
    /// overrides of the mutation settings (mutRate, fixedPipeline, mutStageToggle, mateDisjoint, ...)
    #[serde(default)]
    pub mutation: serde_json::Value,
    #[serde(default)]
    pub seed: u32,
    #[serde(default = "d_final_top")]
    pub final_top: usize,
    #[serde(default = "d_final_eps")]
    pub final_episodes: usize,
    /// wall-clock hours after which no new generation starts (the final test then runs)
    #[serde(default = "d_hours")]
    pub hours: f64,
    /// every this many generations, the breeding pool's genomes go to pool/gNNNNN.json (for the figures of gene change)
    #[serde(default = "d_snap")]
    pub snapshot_every: usize,
    /// "relative" (default, run ga1): energy / the generation's mean on the same world and seed; "rank": on each world
    /// and seed, the share of the other genomes of the generation that this genome beats (ties count half), in [0, 1]
    #[serde(default = "d_fitness")]
    pub fitness: String,
    /// false: the genomes are evaluated with learning off (learnScale 0) during evolution and in the founder's baseline,
    /// a control lineage that can only tune inborn behaviour (batch tr2); the final test still runs learning on and off
    #[serde(default = "d_true")]
    pub learning: bool,
    #[serde(default, rename = "_about")]
    pub about: String,
    /// batch cl2, early stop (off when plateau_patience = 0): every plateau_every generations the 16 best live on seeds
    /// 3 000 001..24 (learning on); score = mean over training worlds of (energy - founders' energy) / founders' SD
    #[serde(default = "d_plateau_every")]
    pub plateau_every: usize,
    #[serde(default)]
    pub plateau_patience: usize,
    #[serde(default = "d_plateau_min_gain")]
    pub plateau_min_gain: f64,
    /// batch cl4: for fitness "normalized", {training world name: [reflex, learn1]} (energy per life, lab/payoff_scan.py)
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub norm_ref: std::collections::HashMap<String, Vec<f64>>,
}

#[derive(Clone)]
pub struct MicroWorld {
    pub name: String,
    pub p: Params,
    pub species: Vec<TreeSpecies>,
}

/// A microworld preset, with the settings that `micro` forces (one immortal animal, a static orchard, no floors).
pub fn load_world(path: &str) -> MicroWorld {
    let txt = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
    let v: serde_json::Value = serde_json::from_str(&txt).unwrap_or_else(|e| panic!("parse {}: {}", path, e));
    let mut p = Params::default();
    p.apply_overrides(&v);
    let species = params::species_with_overrides(params::default_species(), v.get("species"));
    p.reseed = false; p.min_pop = 0; p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.predation = false;
    p.pred_min = 0; p.pred_max = 0; p.tree_seeds = false; p.tree_life = false;
    p.floor_da = 0; p.floor_plastic = 0; p.floor_eta = 0.0;
    let name = Path::new(path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    MicroWorld { name, p, species }
}

pub use crate::ow::{Life, OwLifeEval};

pub fn live_ow(g: &Genome, w: &MicroWorld, seed: u32, seconds: f64, learning_off: bool, gen_idx: usize) -> OwLifeEval {
    let mut p = w.p.clone();
    if learning_off { p.learn_scale = 0.0; }
    p.ow_gen_idx = gen_idx;
    p.ow_life_sec = seconds;
    let one = FoundersFile { world: None, lineages: vec![FounderLineage { name: "g".into(), count: 1, genome: Some(g.clone()), genomes: None }] };
    let mut wd = World::new(seed, p, w.species.clone(), one);
    for a in wd.agents.iter_mut() { a.immortal = true; }
    let n = (seconds / DT).round() as u64;
    for _ in 0..n { wd.tick(); }
    let mut l = Life::default();
    let mut ev = OwLifeEval::default();
    ev.share_by_mod = vec![0.0; crate::ow::n_mods()];
    ev.mod_energy = vec![0.0; crate::ow::n_mods()];
    ev.ref_reflex = vec![0.0; crate::ow::n_mods()];
    ev.ref_oracle = vec![0.0; crate::ow::n_mods()];
    if let Some(a) = wd.agents.iter().find(|a| !a.is_pred()) {
        l.energy = a.food_e; l.good = a.eaten; l.toxic = a.poisoned; l.rich = a.rich_meals;
        if let Some(ref st) = wd.ow {
            if let Some(m) = st.metrics.get(&a.id) {
                ev.share_by_mod = crate::ow::share_by_mod(m, &st.ref_reflex, &st.ref_oracle);
                ev.surplus = crate::ow::surplus_score(m, &st.ref_reflex, &st.ref_oracle, &st.mod_weights);
                ev.mod_energy = m.mod_energy.clone();
                ev.ref_reflex = st.ref_reflex.clone();
                ev.ref_oracle = st.ref_oracle.clone();
                ev.ant_idx = m.anticipation_index();
                ev.rep_transfer = m.first_repeat_transfer();
                ev.curiosity = m.curiosity_signs();
                ev.mouth_open_frac = m.mouth_open_frac();
            }
        }
    }
    ev.life = l;
    ev
}

pub fn evaluate_ow_lives(gs: &[Genome], ws: &[MicroWorld], episodes: usize, seed0: u32, seconds: f64, learning_off: bool, gen_idx: usize) -> Vec<Vec<Vec<OwLifeEval>>> {
    let jobs: Vec<(usize, usize, usize)> = (0..gs.len()).flat_map(|g| (0..ws.len()).flat_map(move |w| (0..episodes).map(move |e| (g, w, e)))).collect();
    let res: Vec<OwLifeEval> = jobs.par_iter().map(|&(g, w, e)| live_ow(&gs[g], &ws[w], seed0.wrapping_add(e as u32), seconds, learning_off, gen_idx)).collect();
    let mut out = vec![vec![vec![OwLifeEval::default(); episodes]; ws.len()]; gs.len()];
    for (&(g, w, e), ev) in jobs.iter().zip(res.into_iter()) { out[g][w][e] = ev; }
    out
}

pub fn live(g: &Genome, w: &MicroWorld, seed: u32, seconds: f64, learning_off: bool) -> Life {
    let mut p = w.p.clone();
    if learning_off { p.learn_scale = 0.0; }
    let one = FoundersFile { world: None, lineages: vec![FounderLineage { name: "g".into(), count: 1, genome: Some(g.clone()), genomes: None }] };
    let mut wd = World::new(seed, p, w.species.clone(), one);
    for a in wd.agents.iter_mut() { a.immortal = true; }
    let n = (seconds / DT).round() as u64;
    let tot = |wd: &World| {
        let mut l = Life::default();
        for a in wd.agents.iter().filter(|a| !a.is_pred()) {
            l.energy += a.food_e; l.good += a.eaten; l.toxic += a.poisoned; l.rich += a.rich_meals;
        }
        l
    };
    // countFrom > 0: only what is eaten from that time on counts (the world's setting)
    let mut start: Option<Life> = None;
    for _ in 0..n {
        wd.tick();
        if wd.p.count_from > 0.0 && start.is_none() && wd.t >= wd.p.count_from { start = Some(tot(&wd)); }
    }
    let mut l = tot(&wd);
    if let Some(s0) = start {
        l.energy -= s0.energy; l.good -= s0.good; l.toxic -= s0.toxic; l.rich -= s0.rich;
    }
    l
}

/// Every life, as [genome][world][episode]: seeds seed0, seed0 + 1, ...
pub fn evaluate_lives(gs: &[Genome], ws: &[MicroWorld], episodes: usize, seed0: u32, seconds: f64, learning_off: bool) -> Vec<Vec<Vec<Life>>> {
    let jobs: Vec<(usize, usize, usize)> = (0..gs.len()).flat_map(|g| (0..ws.len()).flat_map(move |w| (0..episodes).map(move |e| (g, w, e)))).collect();
    let res: Vec<Life> = jobs.par_iter().map(|&(g, w, e)| live(&gs[g], &ws[w], seed0.wrapping_add(e as u32), seconds, learning_off)).collect();
    let mut out = vec![vec![vec![Life::default(); episodes]; ws.len()]; gs.len()];
    for (&(g, w, e), l) in jobs.iter().zip(res.iter()) { out[g][w][e] = *l; }
    out
}

/// Fitness: the energy of each life divided by the population's mean energy on the same world and seed (seeds differ
/// much in how easy they are; every genome of a generation meets the same seeds), averaged over worlds and episodes.
pub fn relative_fitness(lives: &[Vec<Vec<Life>>]) -> Vec<f64> {
    let (ng, nw) = (lives.len(), lives.first().map_or(0, |x| x.len()));
    let ne = lives.first().and_then(|x| x.first()).map_or(0, |x| x.len());
    let mut fit = vec![0.0; ng];
    for w in 0..nw {
        for e in 0..ne {
            let m = (lives.iter().map(|g| g[w][e].energy).sum::<f64>() / ng as f64).max(1.0);
            for g in 0..ng { fit[g] += lives[g][w][e].energy / m; }
        }
    }
    let k = (nw * ne).max(1) as f64;
    fit.iter().map(|f| f / k).collect()
}

/// Rank fitness: on each world and seed, the share of the other genomes that this genome beats (ties count half),
/// averaged over worlds and episodes. Bounded in [0, 1]: one seed where nobody eats cannot make a ratio explode (the
/// flaw of `relative_fitness` seen in run ga1), and every world weighs the same whatever its scale of energy.
pub fn rank_fitness(lives: &[Vec<Vec<Life>>]) -> Vec<f64> {
    let (ng, nw) = (lives.len(), lives.first().map_or(0, |x| x.len()));
    let ne = lives.first().and_then(|x| x.first()).map_or(0, |x| x.len());
    let mut fit = vec![0.0; ng];
    if ng < 2 { return vec![0.5; ng]; }
    for w in 0..nw {
        for e in 0..ne {
            let mut v: Vec<(f64, usize)> = (0..ng).map(|g| (lives[g][w][e].energy, g)).collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut i = 0;
            while i < ng {
                let mut j = i;
                while j + 1 < ng && v[j + 1].0 == v[i].0 { j += 1; }
                // genomes i..=j tie: each beats i others and ties with (j - i) others
                let sc = (i as f64 + 0.5 * (j - i) as f64) / (ng - 1) as f64;
                for k in i..=j { fit[v[k].1] += sc; }
                i = j + 1;
            }
        }
    }
    let k = (nw * ne).max(1) as f64;
    fit.iter().map(|f| f / k).collect()
}

/// The fitness the spec asks for ("relative" or "rank").
/// Batch cl4: normalized fitness. Per life, (energy - reflex) / (learn1 - reflex) of its world (0 = the memoryless reflex,
/// 1 = the one-shot learner; the scripted rows of lab/payoff_scan.py, fixed numbers in the spec), averaged over worlds and
/// episodes. `refs[w]` = (reflex, learn1) of training world w.
pub fn normalized_fitness(lives: &[Vec<Vec<Life>>], refs: &[(f64, f64)]) -> Vec<f64> {
    lives.iter().map(|g| {
        let mut s = 0.0; let mut k = 0.0;
        for (w, eps) in g.iter().enumerate() {
            let (r, l) = refs[w];
            let d = (l - r).abs().max(1e-9);
            for e in eps { s += (e.energy - r) / d; k += 1.0; }
        }
        if k > 0.0 { s / k } else { 0.0 }
    }).collect()
}

/// Batch dh1: as normalized_fitness, but each world's mean score is clipped below at 0 before the mean over worlds, so a
/// world where the ancestor sits far below the reflex cannot dominate (the cl4 flaw)
pub fn normalized_fitness_clip0(lives: &[Vec<Vec<Life>>], refs: &[(f64, f64)]) -> Vec<f64> {
    lives.iter().map(|g| {
        let mut s = 0.0; let mut k = 0.0;
        for (w, eps) in g.iter().enumerate() {
            if eps.is_empty() { continue; }
            let (r, l) = refs[w];
            let d = (l - r).abs().max(1e-9);
            let m = eps.iter().map(|e| (e.energy - r) / d).sum::<f64>() / eps.len() as f64;
            s += m.max(0.0); k += 1.0;
        }
        if k > 0.0 { s / k } else { 0.0 }
    }).collect()
}

/// The fitness of a run: its spec's `fitness`, with the training worlds' `norm_ref` for "normalized".
pub fn fitness_for(spec: &Spec, train: &[MicroWorld], lives: &[Vec<Vec<Life>>]) -> Vec<f64> {
    if spec.fitness == "ow_surplus" || spec.fitness == "ow_per_rule_surplus" {
        return relative_fitness(lives);
    }
    if spec.fitness == "normalized" {
        let refs: Vec<(f64, f64)> = train.iter().map(|w| {
            let v = spec.norm_ref.get(&w.name).unwrap_or_else(|| panic!("normalized fitness: no norm_ref for world {}", w.name));
            (v[0], v[1])
        }).collect();
        return normalized_fitness(lives, &refs);
    }
    if spec.fitness == "normalized_clip0" {
        let refs: Vec<(f64, f64)> = train.iter().map(|w| {
            let v = spec.norm_ref.get(&w.name).unwrap_or_else(|| panic!("normalized fitness: no norm_ref for world {}", w.name));
            (v[0], v[1])
        }).collect();
        return normalized_fitness_clip0(lives, &refs);
    }
    fitness_of(&spec.fitness, lives)
}

pub fn fitness_of(kind: &str, lives: &[Vec<Vec<Life>>]) -> Vec<f64> {
    match kind {
        "rank" => rank_fitness(lives),
        "relative" => relative_fitness(lives),
        "energy" => lives.iter().map(|g| {
            let mut s = 0.0; let mut k = 0.0;
            for eps in g { for e in eps { s += e.energy; k += 1.0; } }
            if k > 0.0 { s / k } else { 0.0 }
        }).collect(),
        other => panic!("unknown fitness {:?} (relative, rank, or energy)", other),
    }
}

/// Batch da1: the reach of a genome's dopamine signal on the brain it grows in world `w` with seed `seed` (as in a life):
/// {"reach": share of the postsynaptic cells of plastic synapses with da_near >= 0.5, "n_post", "n_da"}
pub fn da_reach_of(g: &Genome, w: &MicroWorld, seed: u32) -> serde_json::Value {
    let one = FoundersFile { world: None, lineages: vec![FounderLineage { name: "g".into(), count: 1, genome: Some(g.clone()), genomes: None }] };
    let wd = World::new(seed, w.p.clone(), w.species.clone(), one);
    match wd.agents.iter().find(|a| !a.is_pred()) {
        Some(a) => {
            let r = crate::lif::da_reach(&a.net);
            let pl = crate::lif::da_placement(&a.tis, &a.net);
            serde_json::json!({"reach": r.map(|x| x.0), "n_post": r.map(|x| x.1), "n_da": a.net.da.len(),
                "d_nearest_med": pl.map(|x| x.0), "d_centroid_med": pl.map(|x| x.1)})
        }
        None => serde_json::json!({"reach": null, "n_post": null, "n_da": 0}),
    }
}

/// Batch cl2: plateau decision over the scores of the checks so far (oldest first). A check improves when its score is
/// above best + min_gain x max(best, 0); the run stops when the last `patience` checks did not improve.
/// Returns (stop, best score, checks since the last improvement).
pub fn plateau_stop(scores: &[f64], patience: usize, min_gain: f64) -> (bool, f64, usize) {
    let mut best = f64::NEG_INFINITY;
    let mut since = 0usize;
    for &s in scores {
        if s > best + min_gain * best.max(0.0) { best = s; since = 0; } else { since += 1; }
    }
    (patience > 0 && since >= patience, best, since)
}

/// Batch cl2: the plateau score of `top` (learning on, seeds 3 000 001..24): mean over the training worlds of
/// (mean energy - the founders' mean energy) / the founders' SD over the 24 seeds. The founders' numbers are measured once
/// and kept in OUT/plateau_ref.json. Returns (score, mean energy per world).
pub fn plateau_score(top: &[Genome], f0: &[Genome], train: &[MicroWorld], seconds: f64, out: &Path) -> (f64, Vec<f64>) {
    const N: usize = 24;
    const SEED: u32 = 3_000_001;
    let per_seed = |gs: &[Genome]| -> Vec<Vec<f64>> {
        let l = evaluate_lives(gs, train, N, SEED, seconds, false);
        (0..train.len()).map(|w| (0..N).map(|e| l.iter().map(|g| g[w][e].energy).sum::<f64>() / gs.len() as f64).collect()).collect()
    };
    let rf = out.join("plateau_ref.json");
    let (rm, rs): (Vec<f64>, Vec<f64>) = match fs::read_to_string(&rf).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) {
        Some(v) => (serde_json::from_value(v["mean"].clone()).unwrap(), serde_json::from_value(v["sd"].clone()).unwrap()),
        None => {
            let ps = per_seed(f0);
            let m: Vec<f64> = ps.iter().map(|x| x.iter().sum::<f64>() / N as f64).collect();
            let sd: Vec<f64> = ps.iter().zip(&m).map(|(x, mu)| (x.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / (N as f64 - 1.0)).sqrt()).collect();
            write_atomic(&rf, &serde_json::json!({"about": "founders' energy per training world, learning on, seeds 3000001..24", "mean": m, "sd": sd}).to_string());
            (m, sd)
        }
    };
    let ps = per_seed(top);
    let means: Vec<f64> = ps.iter().map(|x| x.iter().sum::<f64>() / N as f64).collect();
    let score = means.iter().zip(rm.iter().zip(&rs)).map(|(m, (r, s))| (m - r) / s.max(1e-9)).sum::<f64>() / means.len().max(1) as f64;
    (score, means)
}

fn means(lv: &[Vec<Life>]) -> Vec<Life> {
    lv.iter().map(|eps| {
        let k = eps.len().max(1) as f64;
        let mut o = Life::default();
        for l in eps { o.energy += l.energy / k; o.good += l.good; o.toxic += l.toxic; o.rich += l.rich; }
        o
    }).collect()
}

/// Mean over episodes, for every (genome, world): seeds seed0, seed0 + 1, ...
pub fn evaluate(gs: &[Genome], ws: &[MicroWorld], episodes: usize, seed0: u32, seconds: f64, learning_off: bool) -> Vec<Vec<Life>> {
    let jobs: Vec<(usize, usize, usize)> = (0..gs.len()).flat_map(|g| (0..ws.len()).flat_map(move |w| (0..episodes).map(move |e| (g, w, e)))).collect();
    let res: Vec<Life> = jobs.par_iter().map(|&(g, w, e)| live(&gs[g], &ws[w], seed0.wrapping_add(e as u32), seconds, learning_off)).collect();
    let mut out = vec![vec![Life::default(); ws.len()]; gs.len()];
    let k = episodes.max(1) as f64;
    for (&(g, w, _), l) in jobs.iter().zip(res.iter()) {
        let o = &mut out[g][w];
        o.energy += l.energy / k; o.good += l.good; o.toxic += l.toxic; o.rich += l.rich;
    }
    out
}

#[derive(Serialize, Deserialize)]
struct State {
    gen: usize,
    next_id: u64,
    ids: Vec<u64>,
    pop: Vec<Genome>,
    stored: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ow_weights: Vec<f64>,
}

fn append(path: &Path, line: &str) {
    let mut f = OpenOptions::new().create(true).append(true).open(path).expect("cannot append");
    writeln!(f, "{}", line).expect("cannot write");
}

fn write_atomic(path: &Path, txt: &str) {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, txt).expect("cannot write");
    fs::rename(&tmp, path).expect("cannot rename");
}

fn stamp() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("unix {}", t)
}

pub fn foragers(ff: &FoundersFile) -> Vec<Genome> {
    founder_names(ff).into_iter().map(|x| x.1).collect()
}

/// The forager genomes of a founders file with the name of their lineage, in the order `foragers` gives (so that a
/// founder's birth line can name where it came from, e.g. "ga id 141177" for a genome of an earlier run).
fn founder_names(ff: &FoundersFile) -> Vec<(String, Genome)> {
    ff.lineages.iter().flat_map(|l| l.genome_list().into_iter().map(move |g| (l.name.clone(), g)))
        .filter(|x| x.1.body.diet != "pred").collect()
}

/// The genome as evaluated: switchable links that the training worlds add (idempotent), cache rebuilt.
pub fn prepare(mut g: Genome, w0: &Params) -> Genome {
    if w0.add_recurrent { genome::add_recurrent(&mut g); }
    if w0.add_assoc { genome::add_assoc(&mut g); }
    if !w0.sense_links.trim().is_empty() { genome::add_sense_links(&mut g, &w0.sense_links); }
    g.rebuild_cache();
    g
}

pub fn run(spec_path: &Path, out: &Path, final_only: bool) {
    let spec: Spec = serde_json::from_str(&fs::read_to_string(spec_path).expect("read spec")).expect("parse spec");
    fs::create_dir_all(out).expect("cannot create OUT");
    let t0 = Instant::now();
    let mut train: Vec<MicroWorld> = spec.train.iter().map(|s| load_world(s)).collect();
    let test: Vec<MicroWorld> = spec.test.iter().map(|s| load_world(s)).collect();
    let ow_active = train.iter().any(|w| w.p.ow_on) || spec.fitness == "ow_surplus" || spec.fitness == "ow_per_rule_surplus";
    let mut mp = train[0].p.clone();
    mp.apply_overrides(&spec.mutation);
    mp.floor_eta = 0.0;
    let ff: FoundersFile = serde_json::from_str(&fs::read_to_string(&spec.founders).expect("read founders")).expect("parse founders");
    let f0: Vec<Genome> = foragers(&ff).into_iter().map(|g| prepare(g, &train[0].p)).collect();
    assert!(!f0.is_empty(), "no forager genome in the founders file");
    let progress = out.join("progress.txt");
    let lineage = out.join("lineage.jsonl");
    let parents_file = out.join("parents.jsonl");
    let state_file = out.join("state.json");
    let spec_copy = out.join("spec.json");
    if !spec_copy.exists() { fs::write(&spec_copy, serde_json::to_string_pretty(&spec).unwrap()).unwrap(); }

    // the founder's energy in each training world, on seeds 900 001.. (never used for training or the final test)
    let base_file = out.join("baseline.json");
    let baseline: Vec<f64> = if base_file.exists() {
        serde_json::from_str(&fs::read_to_string(&base_file).unwrap()).unwrap()
    } else {
        let r = evaluate(&f0[..1], &train, spec.final_episodes, 900_001, spec.seconds, !spec.learning);
        let b: Vec<f64> = r[0].iter().map(|l| l.energy.max(1.0)).collect();
        fs::write(&base_file, serde_json::to_string(&b).unwrap()).unwrap();
        append(&progress, &format!("{} baseline (founder energy per training world {:?}): {:?}", stamp(), spec.train, b));
        b
    };

    let mut st: State = if state_file.exists() {
        serde_json::from_str(&fs::read_to_string(&state_file).unwrap()).expect("parse state")
    } else {
        // generation 0: the founders, then mutated copies of them
        let mut rng = Mulberry32::new(spec.seed ^ 0x5EED_0000);
        let mut pop = f0.clone();
        while pop.len() < spec.pop {
            let mut g = f0[pop.len() % f0.len()].clone();
            genome::mutate(&mut g, 1.0, &mp, &mut rng);
            pop.push(g);
        }
        pop.truncate(spec.pop);
        let ids: Vec<u64> = (0..pop.len() as u64).collect();
        // founders: their lineage name in the founders file ("from"); mutants: the founder they were copied from (since
        // 2026-12-09; before, gen-0 mutants had no parent written: founder = id % number of founders)
        let fnames: Vec<String> = founder_names(&ff).into_iter().map(|x| x.0).collect();
        let nf = f0.len();
        for i in 0..pop.len() {
            let line = if i < nf {
                serde_json::json!({"id": i, "gen": 0, "parents": [], "op": "founder", "from": fnames.get(i).cloned().unwrap_or_default()})
            } else {
                serde_json::json!({"id": i, "gen": 0, "parents": [i % nf], "op": "founder_mutant"})
            };
            append(&out.join("births.jsonl"), &line.to_string());
        }
        append(&progress, &format!("{} start: pop {}, gens {}, {} training worlds x {} episodes x {} s, elite {}, pool {}, cross {}{}",
            stamp(), spec.pop, spec.gens, train.len(), spec.episodes, spec.seconds, spec.elite, spec.parents, spec.cross,
            if spec.learning { "" } else { ", learning off during evolution" }));
        State { gen: 0, next_id: pop.len() as u64, ids, pop, stored: vec![], ow_weights: vec![] }
    };
    if ow_active && !st.ow_weights.is_empty() {
        for tw in train.iter_mut() {
            if tw.p.ow_on { tw.p.ow_weights = st.ow_weights.clone(); }
        }
    }
    let mut stored: HashSet<u64> = st.stored.iter().cloned().collect();
    let mut last_fit: Vec<(u64, f64)> = vec![];

    while !final_only && st.gen < spec.gens {
        if t0.elapsed().as_secs_f64() > spec.hours * 3600.0 { append(&progress, &format!("{} time limit reached before generation {}", stamp(), st.gen)); break; }
        if out.join("STOP").exists() { append(&progress, &format!("{} STOP file found before generation {}", stamp(), st.gen)); break; }
        let tg = Instant::now();
        let seed0 = 1 + ((st.gen * spec.episodes) % 899_000) as u32;
        let ow_evals = if ow_active {
            Some(evaluate_ow_lives(&st.pop, &train, spec.episodes, seed0, spec.seconds, !spec.learning, st.gen))
        } else {
            None
        };
        let lives: Vec<Vec<Vec<Life>>> = if let Some(ref evs) = ow_evals {
            evs.iter().map(|g| g.iter().map(|w| w.iter().map(|e| e.life).collect()).collect()).collect()
        } else {
            evaluate_lives(&st.pop, &train, spec.episodes, seed0, spec.seconds, !spec.learning)
        };
        let fit: Vec<f64> = if let (true, Some(ref evs)) = (spec.fitness == "ow_per_rule_surplus", &ow_evals) {
            let weights: Vec<f64> = train.iter().find(|w| w.p.ow_on).map(|w| {
                let act = crate::ow::active_templates(&w.p);
                let mut mw = vec![0.0; crate::ow::n_mods()];
                let mut sw = 0.0;
                for (i, t) in act.iter().enumerate() {
                    if let Some(id) = crate::ow::template_idx(t) {
                        let wt = w.p.ow_weights.get(i).copied().unwrap_or(1.0).max(0.0);
                        mw[id] = wt; sw += wt;
                    }
                }
                if sw > 0.0 { for x in mw.iter_mut() { *x /= sw; } }
                mw
            }).unwrap_or_default();
            evs.iter().map(|g| {
                let flat: Vec<OwLifeEval> = g.iter().flat_map(|w| w.iter().cloned()).collect();
                crate::ow::per_rule_surplus_pooled(&flat, &weights)
            }).collect()
        } else if let (true, Some(ref evs)) = (spec.fitness == "ow_surplus", &ow_evals) {
            evs.iter().map(|g| {
                let mut s = 0.0; let mut k = 0.0;
                for eps in g {
                    for e in eps { s += e.surplus; k += 1.0; }
                }
                if k > 0.0 { s / k } else { 0.0 }
            }).collect()
        } else {
            fitness_for(&spec, &train, &lives)
        };
        let r: Vec<Vec<Life>> = lives.iter().map(|g| means(g)).collect();
        for (i, ws) in r.iter().enumerate() {
            // fit: the selection fitness (spec.fitness); vs_founder: mean energy / the founder's, per world
            let vs: Vec<f64> = ws.iter().zip(baseline.iter()).map(|(l, b)| (l.energy / b * 1000.0).round() / 1000.0).collect();
            append(&lineage, &serde_json::json!({"gen": st.gen, "id": st.ids[i], "fit": fit[i], "vs_founder": vs, "seed0": seed0,
                "energy": ws.iter().map(|l| (l.energy * 10.0).round() / 10.0).collect::<Vec<_>>(),
                "good": ws.iter().map(|l| l.good).collect::<Vec<_>>(), "toxic": ws.iter().map(|l| l.toxic).collect::<Vec<_>>(),
                "rich": ws.iter().map(|l| l.rich).collect::<Vec<_>>()}).to_string());
        }
        // rank (ties: the older genome first, so that the order does not depend on the machine)
        let mut order: Vec<usize> = (0..st.pop.len()).collect();
        order.sort_by(|&a, &b| fit[b].total_cmp(&fit[a]).then(st.ids[a].cmp(&st.ids[b])));
        last_fit = order.iter().map(|&i| (st.ids[i], fit[i])).collect();
        let pool: Vec<usize> = order.iter().take(spec.parents.min(order.len())).cloned().collect();
        // ow1: per-generation probe log & Arm B adaptive sampler
        if let Some(ref evs) = ow_evals {
            let nm = crate::ow::n_mods();
            let mut mean_sh = vec![0.0; nm];
            let mut pool_best_sh = vec![f64::NEG_INFINITY; nm];
            let mut mean_ant = 0.0; let mut mean_rep = 0.0; let mut mean_mo = 0.0;
            let mut mean_cur = [0.0f64; 4];
            let mut cnt = 0.0;
            let pool_set: HashSet<usize> = pool.iter().copied().collect();
            for (gi, g) in evs.iter().enumerate() {
                let mut g_sh = vec![0.0; nm]; let mut gk = 0.0;
                for eps in g {
                    for e in eps {
                        for m in 0..nm {
                            let v = e.share_by_mod.get(m).copied().unwrap_or(0.0);
                            mean_sh[m] += v; g_sh[m] += v;
                        }
                        mean_ant += e.ant_idx;
                        mean_rep += e.rep_transfer;
                        mean_mo += e.mouth_open_frac;
                        for c in 0..4 { mean_cur[c] += e.curiosity[c]; }
                        cnt += 1.0; gk += 1.0;
                    }
                }
                if pool_set.contains(&gi) && gk > 0.0 {
                    for m in 0..nm {
                        let gm = g_sh[m] / gk;
                        if gm > pool_best_sh[m] { pool_best_sh[m] = gm; }
                    }
                }
            }
            if cnt > 0.0 {
                for m in 0..nm { mean_sh[m] /= cnt; }
                mean_ant /= cnt; mean_rep /= cnt; mean_mo /= cnt;
                for c in 0..4 { mean_cur[c] /= cnt; }
            }
            for m in 0..nm { if !pool_best_sh[m].is_finite() { pool_best_sh[m] = 0.0; } }
            let act_templates = train.iter().find(|w| w.p.ow_on).map(|w| crate::ow::active_templates(&w.p)).unwrap_or_default();
            let cur_weights = train.iter().find(|w| w.p.ow_on).map(|w| w.p.ow_weights.clone()).unwrap_or_default();
            let best_i = order[0];
            let mut sh_map = serde_json::Map::new();
            for (m, &v) in mean_sh.iter().enumerate() {
                sh_map.insert(crate::ow::mod_name(m).to_string(), serde_json::json!((v * 10000.0).round() / 10000.0));
            }
            append(&out.join("ow_probes.jsonl"), &serde_json::json!({
                "gen": st.gen,
                "best_surplus": (fit[best_i] * 10000.0).round() / 10000.0,
                "mean_surplus": (fit.iter().sum::<f64>() / fit.len().max(1) as f64 * 10000.0).round() / 10000.0,
                "best_energy": (r[best_i].iter().map(|l| l.energy).sum::<f64>() / r[best_i].len().max(1) as f64 * 10.0).round() / 10.0,
                "mean_energy": (r.iter().map(|ws| ws.iter().map(|l| l.energy).sum::<f64>() / ws.len().max(1) as f64).sum::<f64>() / r.len().max(1) as f64 * 10.0).round() / 10.0,
                "share_by_mod": sh_map,
                "anticipation_index": (mean_ant * 10000.0).round() / 10000.0,
                "first_repeat_transfer": (mean_rep * 10000.0).round() / 10000.0,
                "curiosity_signs": mean_cur.iter().map(|x| (x * 10000.0).round() / 10000.0).collect::<Vec<_>>(),
                "mouth_open_frac": (mean_mo * 10000.0).round() / 10000.0,
                "templates": act_templates,
                "ow_weights": cur_weights,
            }).to_string());
            if train.iter().any(|w| w.p.ow_on && w.p.ow_arm == "adaptive") && st.gen > 0 && st.gen % 10 == 0 && !act_templates.is_empty() {
                let mut raw = Vec::with_capacity(act_templates.len());
                for t in &act_templates {
                    let mid = crate::ow::template_idx(t).unwrap_or(1);
                    let ms = mean_sh.get(mid).copied().unwrap_or(0.0);
                    let bs = pool_best_sh.get(mid).copied().unwrap_or(ms);
                    let gap = (1.0 - ms).clamp(0.0, 1.0);
                    let learn = (bs - ms).max(0.0);
                    raw.push(0.05_f64.max(gap * (learn + 0.05)));
                }
                let sum: f64 = raw.iter().sum();
                let norm: Vec<f64> = raw.iter().map(|x| (x / sum * 10000.0).round() / 10000.0).collect();
                for tw in train.iter_mut() {
                    if tw.p.ow_on { tw.p.ow_weights = norm.clone(); }
                }
                st.ow_weights = norm.clone();
                append(&out.join("ow_weights.jsonl"), &serde_json::json!({
                    "gen": st.gen,
                    "templates": act_templates,
                    "weights": norm,
                    "mean_share": act_templates.iter().map(|t| mean_sh[crate::ow::template_idx(t).unwrap_or(1)]).collect::<Vec<_>>(),
                    "best_share": act_templates.iter().map(|t| pool_best_sh[crate::ow::template_idx(t).unwrap_or(1)]).collect::<Vec<_>>(),
                }).to_string());
            }
        }
        // batch da1: da_space and reach of every elite, only in runs whose genomes carry the gene (old runs unchanged)
        if st.pop.iter().any(|g| g.body.da_space.is_some() || g.body.da_rec_out.is_some() || g.body.da_rec_hid.is_some() || g.body.da_cut.is_some()) {
            let el: Vec<usize> = order.iter().take(spec.elite.min(order.len())).cloned().collect();
            let rows: Vec<String> = el.par_iter().enumerate().map(|(rank, &i)| {
                let mut j = da_reach_of(&st.pop[i], &train[0], seed0);
                j["gen"] = serde_json::json!(st.gen); j["rank"] = serde_json::json!(rank); j["id"] = serde_json::json!(st.ids[i]);
                j["fit"] = serde_json::json!(fit[i]); j["da_space"] = serde_json::json!(st.pop[i].body.da_space);
                j["da_rec_out"] = serde_json::json!(st.pop[i].body.da_rec_out); j["da_rec_hid"] = serde_json::json!(st.pop[i].body.da_rec_hid);
                j["da_cut"] = serde_json::json!(st.pop[i].body.da_cut);
                j.to_string()
            }).collect();
            for r in rows { append(&out.join("da_space.jsonl"), &r); }
        }
        for &i in &pool {
            if stored.insert(st.ids[i]) {
                append(&parents_file, &serde_json::json!({"id": st.ids[i], "gen": st.gen, "genome": &st.pop[i]}).to_string());
            }
        }
        if spec.snapshot_every > 0 && (st.gen % spec.snapshot_every == 0 || st.gen + 1 >= spec.gens) {
            fs::create_dir_all(out.join("pool")).unwrap();
            let ff = FoundersFile { world: None, lineages: pool.iter().map(|&i| FounderLineage { name: format!("ga id {} (gen {}, fit {:.3})", st.ids[i], st.gen, fit[i]),
                count: 1, genome: Some(st.pop[i].clone()), genomes: None }).collect() };
            fs::write(out.join("pool").join(format!("g{:05}.json", st.gen)), serde_json::to_string(&ff).unwrap()).unwrap();
        }
        let mean = fit.iter().sum::<f64>() / fit.len() as f64;
        let best = order[0];
        let vsf = |i: usize| r[i].iter().zip(baseline.iter()).map(|(l, b)| l.energy / b).sum::<f64>() / baseline.len() as f64;
        let pool_vsf = pool.iter().map(|&i| vsf(i)).sum::<f64>() / pool.len() as f64;
        // mean energy per training world of the breeding pool and of the whole generation (from batch tr2: the ratio to the
        // founder's means nothing in a world where the founder's energy is below 1, as in track_coupled30)
        let mean_e = |idx: &[usize]| (0..baseline.len()).map(|w| (idx.iter().map(|&i| r[i][w].energy).sum::<f64>() / idx.len() as f64).round()).collect::<Vec<_>>();
        let all_idx: Vec<usize> = (0..r.len()).collect();
        append(&progress, &format!("{} gen {} done in {:.0} s: best {:.3} (id {}, energy {:?}), mean {:.3}, pool from {:.3}; energy / founder's: pool {:.2}, all {:.2}; mean energy: pool {:?}, all {:?}",
            stamp(), st.gen, tg.elapsed().as_secs_f64(), fit[best], st.ids[best],
            r[best].iter().map(|l| l.energy.round()).collect::<Vec<_>>(), mean, fit[*pool.last().unwrap()], pool_vsf,
            (0..r.len()).map(vsf).sum::<f64>() / r.len() as f64, mean_e(&pool), mean_e(&all_idx)));
        // batch cl2: elites of this generation, and the early stop on a plateau (off when plateau_patience = 0)
        if spec.plateau_patience > 0 {
            let el: Vec<serde_json::Value> = order.iter().take(spec.elite.max(1).min(order.len()))
                .map(|&i| serde_json::json!({"id": st.ids[i], "gen": st.gen, "fit": fit[i], "genome": &st.pop[i]})).collect();
            write_atomic(&out.join("elites.json"), &serde_json::json!({"gen": st.gen, "elites": el}).to_string());
            if st.gen % spec.plateau_every.max(1) == 0 {
                let top: Vec<Genome> = order.iter().take(16.min(order.len())).map(|&i| st.pop[i].clone()).collect();
                let (score, means) = plateau_score(&top, &f0, &train, spec.seconds, out);
                append(&out.join("plateau.jsonl"), &serde_json::json!({"gen": st.gen, "score": score, "mean_energy": means}).to_string());
                let scores: Vec<f64> = fs::read_to_string(out.join("plateau.jsonl")).unwrap_or_default().lines()
                    .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).filter_map(|v| v["score"].as_f64()).collect();
                let (stop, best, since) = plateau_stop(&scores, spec.plateau_patience, spec.plateau_min_gain);
                if stop {
                    append(&progress, &format!("{} plateau: no check improved on the best score {:.4} by more than {} x best for {} checks (every {} generations); stopping after generation {}",
                        stamp(), best, spec.plateau_min_gain, since, spec.plateau_every, st.gen));
                    st.gen += 1;
                    break;
                }
            }
        }
        if st.gen + 1 >= spec.gens { st.gen += 1; break; }
        // next generation
        let mut rng = Mulberry32::new(spec.seed.wrapping_mul(2654435761).wrapping_add(st.gen as u32 + 1));
        let mut pop = Vec::with_capacity(spec.pop);
        let mut ids = Vec::with_capacity(spec.pop);
        for &i in order.iter().take(spec.elite.min(order.len())) { pop.push(st.pop[i].clone()); ids.push(st.ids[i]); }
        while pop.len() < spec.pop {
            let a = pool[rng.rint(pool.len())];
            let (child, parents, op) = if pool.len() > 1 && rng.next_f64() < spec.cross {
                let mut b = pool[rng.rint(pool.len())];
                while b == a { b = pool[rng.rint(pool.len())]; }
                // the fitter parent first: its body and its stage order are kept
                let (x, y) = if fit[a] >= fit[b] { (a, b) } else { (b, a) };
                let mut c = genome::crossover(&st.pop[x], &st.pop[y], &mp, &mut rng);
                genome::mutate(&mut c, 1.0, &mp, &mut rng);
                (c, vec![st.ids[x], st.ids[y]], "cross")
            } else {
                let mut c = st.pop[a].clone();
                genome::mutate(&mut c, 1.0, &mp, &mut rng);
                (c, vec![st.ids[a]], "mutant")
            };
            let id = st.next_id; st.next_id += 1;
            append(&out.join("births.jsonl"), &serde_json::json!({"id": id, "gen": st.gen + 1, "parents": parents, "op": op}).to_string());
            pop.push(child); ids.push(id);
        }
        st.pop = pop; st.ids = ids; st.gen += 1;
        st.stored = stored.iter().cloned().collect();
        st.stored.sort();
        write_atomic(&state_file, &serde_json::to_string(&st).unwrap());
    }
    final_test(&spec, out, &st, &last_fit, &f0, &train, &test);
    append(&progress, &format!("{} DONE after {:.0} s", stamp(), t0.elapsed().as_secs_f64()));
}

/// Final test: the founder and the `final_top` best genomes of the last generation, on the training and the held-out
/// worlds, learning on and off, seeds 1 000 001.. (never used before).
fn final_test(spec: &Spec, out: &Path, st: &State, last_fit: &[(u64, f64)], f0: &[Genome], train: &[MicroWorld], test: &[MicroWorld]) {
    let founder = &f0[0];
    let fd: PathBuf = out.join("final");
    fs::create_dir_all(&fd).unwrap();
    let progress = out.join("progress.txt");
    // rank the current population: by its last evaluation if that covers it, else by a new one (seeds 950 001..)
    let known: HashMap<u64, f64> = last_fit.iter().cloned().collect();
    let fit: Vec<f64> = if st.ids.iter().all(|id| known.contains_key(id)) {
        st.ids.iter().map(|id| known[id]).collect()
    } else {
        fitness_for(spec, train, &evaluate_lives(&st.pop, train, spec.episodes, 950_001, spec.seconds, !spec.learning))
    };
    let mut order: Vec<usize> = (0..st.pop.len()).collect();
    order.sort_by(|&a, &b| fit[b].total_cmp(&fit[a]).then(st.ids[a].cmp(&st.ids[b])));
    let top: Vec<(u64, Genome)> = order.iter().take(spec.final_top).map(|&i| (st.ids[i], st.pop[i].clone())).collect();
    let mut gs: Vec<Genome> = vec![founder.clone()];
    gs.extend(top.iter().map(|x| x.1.clone()));
    let names: Vec<String> = std::iter::once("founder".to_string()).chain(top.iter().map(|x| format!("id {}", x.0))).collect();
    let worlds: Vec<MicroWorld> = train.iter().chain(test.iter()).cloned().collect();
    let kinds: Vec<&str> = train.iter().map(|_| "train").chain(test.iter().map(|_| "held-out")).collect();
    let on_l = evaluate_lives(&gs, &worlds, spec.final_episodes, 1_000_001, spec.seconds, false);
    let off_l = evaluate_lives(&gs, &worlds, spec.final_episodes, 1_000_001, spec.seconds, true);
    let on: Vec<Vec<Life>> = on_l.iter().map(|g| means(g)).collect();
    let off: Vec<Vec<Life>> = off_l.iter().map(|g| means(g)).collect();
    // every life of the final test (from batch tr1): the unit of replication for error bars
    let mut lives_rows = vec![];
    for (i, n) in names.iter().enumerate() {
        for (w, mw) in worlds.iter().enumerate() {
            lives_rows.push(serde_json::json!({"genome": n, "world": mw.name, "kind": kinds[w], "seed0": 1_000_001u32, "on": on_l[i][w], "off": off_l[i][w]}));
        }
    }
    fs::write(fd.join("final_lives.json"), serde_json::to_string(&lives_rows).unwrap()).unwrap();
    let mut rows = vec![];
    for (i, n) in names.iter().enumerate() {
        for (w, mw) in worlds.iter().enumerate() {
            rows.push(serde_json::json!({"genome": n, "world": mw.name, "kind": kinds[w], "on": on[i][w], "off": off[i][w]}));
        }
    }
    fs::write(fd.join("final.json"), serde_json::to_string_pretty(&rows).unwrap()).unwrap();
    // a short table: energy per world, learning on / off, founder against the mean of the top genomes
    let mut md = String::from("| world | kind | founder, on / off | best genomes (mean), on / off | toxic meals, founder / best (on) | rich meals, founder / best (on) |\n|---|---|---|---|---|---|\n");
    let k = top.len().max(1) as f64;
    for (w, mw) in worlds.iter().enumerate() {
        let m = |v: &Vec<Vec<Life>>, f: &dyn Fn(&Life) -> f64| (1..gs.len()).map(|i| f(&v[i][w])).sum::<f64>() / k;
        let ep = spec.final_episodes as f64;
        md += &format!("| {} | {} | {:.0} / {:.0} | {:.0} / {:.0} | {:.1} / {:.1} | {:.1} / {:.1} |\n", mw.name, kinds[w],
            on[0][w].energy, off[0][w].energy, m(&on, &|l| l.energy), m(&off, &|l| l.energy),
            on[0][w].toxic as f64 / ep, m(&on, &|l| l.toxic as f64) / ep, on[0][w].rich as f64 / ep, m(&on, &|l| l.rich as f64) / ep);
    }
    fs::write(fd.join("final.md"), md).unwrap();
    let ff = FoundersFile { world: None, lineages: top.iter().map(|(id, g)| FounderLineage { name: format!("ga id {}", id), count: 1, genome: Some(g.clone()), genomes: None }).collect() };
    fs::write(fd.join("final_genomes.json"), serde_json::to_string(&ff).unwrap()).unwrap();
    // line of descent of the best genome: follow the first (fitter) parent back to a founder
    let mut parent_of: HashMap<u64, (usize, Vec<u64>, String)> = HashMap::new();
    if let Ok(f) = fs::File::open(out.join("births.jsonl")) {
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                let id = v["id"].as_u64().unwrap_or(0);
                let ps: Vec<u64> = v["parents"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
                parent_of.insert(id, (v["gen"].as_u64().unwrap_or(0) as usize, ps, v["op"].as_str().unwrap_or("").to_string()));
            }
        }
    }
    let mut stored: HashMap<u64, serde_json::Value> = HashMap::new();
    if let Ok(f) = fs::File::open(out.join("parents.jsonl")) {
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
                if let Some(id) = v["id"].as_u64() { stored.insert(id, v["genome"].clone()); }
            }
        }
    }
    if let Some((best, g)) = top.first() {
        let mut cur = *best;
        let mut lines = vec![serde_json::json!({"id": cur, "gen": parent_of.get(&cur).map(|x| x.0), "parents": parent_of.get(&cur).map(|x| x.1.clone()), "genome": g}).to_string()];
        let mut seen = HashSet::new();
        while let Some((_, ps, _)) = parent_of.get(&cur) {
            if ps.is_empty() || !seen.insert(cur) { break; }
            cur = ps[0];
            let e = parent_of.get(&cur);
            lines.push(serde_json::json!({"id": cur, "gen": e.map(|x| x.0), "parents": e.map(|x| x.1.clone()), "op": e.map(|x| x.2.clone()),
                "genome": stored.get(&cur).cloned()
                    // a founder that never entered the breeding pool: its genome is in the founders file (ids 0.. = f0)
                    .or_else(|| if e.map_or(false, |x| x.2 == "founder") { f0.get(cur as usize).and_then(|g| serde_json::to_value(g).ok()) } else { None })
                    .unwrap_or(serde_json::Value::Null)}).to_string());
        }
        lines.reverse();
        fs::write(fd.join("line_of_descent.jsonl"), lines.join("\n") + "\n").unwrap();
    }
    append(&progress, &format!("{} final test written ({} genomes, {} worlds, {} episodes)", stamp(), gs.len(), worlds.len(), spec.final_episodes));
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lv(e: &[f64]) -> Vec<Vec<Vec<Life>>> {
        e.iter().map(|&x| vec![vec![Life { energy: x, ..Life::default() }]]).collect()
    }
    /// Batch cl2: the plateau rule, and a GA on a flat fitness (0.1-s lives: nobody eats) that stops after `patience` checks;
    /// with the feature off (absent or patience 0) the run is unchanged.
    #[test]
    fn plateau_stop_rule_and_flat_run() {
        assert_eq!(plateau_stop(&[1.0, 2.0, 2.01, 2.0, 1.5], 3, 0.01), (true, 2.0, 3));
        assert_eq!(plateau_stop(&[1.0, 2.0, 2.03, 2.0], 3, 0.01), (false, 2.03, 1));
        assert!(!plateau_stop(&[0.0; 10], 0, 0.01).0);
        let root = env!("CARGO_MANIFEST_DIR");
        let tmp = std::env::temp_dir().join(format!("cl2_plateau_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let spec = |extra: &str| -> String { format!(r#"{{"founders": "{r}/lab/wm_founders.json", "train": ["{r}/lab/track_species.json"], "pop": 6, "gens": 40,
            "episodes": 1, "seconds": 0.1, "elite": 2, "parents": 3, "final_top": 2, "final_episodes": 1, "seed": 5, "fitness": "rank"{extra}}}"#, r = root, extra = extra) };
        let run = |name: &str, extra: &str| -> PathBuf {
            let d = tmp.join(name); fs::create_dir_all(&d).unwrap();
            let sp = d.join("spec_in.json"); fs::write(&sp, spec(extra)).unwrap();
            run(&sp, &d.join("out"), false); d.join("out")
        };
        let a = run("flat", r#", "plateau_every": 2, "plateau_patience": 3"#);
        let prog = fs::read_to_string(a.join("progress.txt")).unwrap();
        assert!(prog.contains("plateau:"), "{}", prog);
        let checks = fs::read_to_string(a.join("plateau.jsonl")).unwrap().lines().count();
        assert_eq!(checks, 4, "first check sets the best, then 3 checks without gain");
        assert!(prog.contains("stopping after generation 6"));
        assert!(a.join("elites.json").exists() && a.join("final").join("final_genomes.json").exists());
        let b = run("off_absent", "");
        let c = run("off_zero", r#", "plateau_patience": 0"#);
        for f in ["lineage.jsonl", "births.jsonl", "final/final_lives.json"] {
            assert_eq!(fs::read_to_string(b.join(f)).unwrap(), fs::read_to_string(c.join(f)).unwrap(), "{}", f);
        }
        assert!(!b.join("plateau.jsonl").exists() && !b.join("elites.json").exists());
        let _ = fs::remove_dir_all(&tmp);
    }
    /// Batch cl2: trackShuffle keeps the six trees and their species, shuffles their order per life, and is off by default.
    #[test]
    fn track_shuffle_permutes_species_order() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut w = load_world(&format!("{}/lab/track_species.json", root));
        assert!(!w.p.track_shuffle);
        let order = |w: &MicroWorld, seed: u32| -> Vec<usize> {
            let wd = World::new(seed, w.p.clone(), w.species.clone(), FoundersFile { world: None, lineages: vec![] });
            let mut t: Vec<(i64, usize)> = wd.trees.iter().map(|t| ((t.x * 10.0) as i64, t.sp)).collect(); t.sort(); t.iter().map(|x| x.1).collect()
        };
        let fixed: Vec<Vec<usize>> = (1..=20).map(|s| order(&w, s)).collect();
        assert!(fixed.iter().all(|o| o == &vec![0, 1, 2, 0, 1, 2]));
        w.p.track_shuffle = true;
        let sh: Vec<Vec<usize>> = (1..=20).map(|s| order(&w, s)).collect();
        for o in &sh { let mut c = o.clone(); c.sort(); assert_eq!(c, vec![0, 0, 1, 1, 2, 2]); }
        assert!(sh.iter().any(|o| o != &vec![0, 1, 2, 0, 1, 2]));
    }
    /// Batch cl4: the normalized fitness is 0 at the reflex, 1 at the one-shot learner, per world, averaged.
    #[test]
    fn normalized_fitness_clip0_floor() {
        let l = |e: f64| Life { energy: e, ..Life::default() };
        // world 0 far below the reflex (score -5), world 1 at +0.5: clipped mean = (0 + 0.5) / 2
        let lives = vec![vec![vec![l(-400.0)], vec![l(0.0)]]];
        let f = normalized_fitness_clip0(&lives, &[(100.0, 200.0), (-50.0, 50.0)]);
        assert!((f[0] - 0.25).abs() < 1e-12);
    }
    #[test]
    fn normalized_fitness_scale() {
        let l = |e: f64| Life { energy: e, ..Life::default() };
        let lives = vec![vec![vec![l(100.0), l(100.0)], vec![l(-50.0)]], vec![vec![l(300.0), l(200.0)], vec![l(50.0)]]];
        let f = normalized_fitness(&lives, &[(100.0, 300.0), (-50.0, 50.0)]);
        assert_eq!(f[0], 0.0);
        assert!((f[1] - (1.0 + 0.5 + 1.0) / 3.0).abs() < 1e-12);
    }
    #[test]
    fn rank_fitness_bounded_and_ties_half() {
        // a seed where nobody eats except one genome: relative fitness explodes, rank fitness does not
        let r = rank_fitness(&lv(&[0.0, 0.0, 0.0, 50.0]));
        assert_eq!(r, vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0]);
        assert!(relative_fitness(&lv(&[0.0, 0.0, 0.0, 50.0]))[3] > 3.9);
        let r = rank_fitness(&lv(&[3.0, 1.0, 2.0]));
        assert_eq!(r, vec![1.0, 0.0, 0.5]);
    }
    #[test]
    fn energy_fitness_is_raw_mean_energy() {
        let l = |e: f64| Life { energy: e, ..Life::default() };
        let lives = vec![
            vec![vec![l(-100.0), l(300.0)]],
            vec![vec![l(-500.0), l(-100.0)]],
            vec![vec![l(0.0), l(0.0)]],
        ];
        let f = fitness_of("energy", &lives);
        assert_eq!(f, vec![100.0, -300.0, 0.0]);
    }
}
