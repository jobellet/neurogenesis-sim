//! `probe`: laboratory tests of evolved genomes (Rust only; README "Probe battery").
//!
//! One immortal forager alone in a small arena with three trees far apart (beyond smell range). Each tree ripens in its own
//! window of a common cycle (period `period` s, ripe for `duty` of it, phases 0, 1/3, 2/3: A, then B, then C), so fruit is
//! never in two trees at once and a ripe tree can be smelled only from close by. An agent that knows where the trees are and
//! when they ripen (a map with timing: a simple world model) can be at the right tree when it ripens; a reactive agent finds
//! ripe trees by wandering into their smell. Measured per life, early (first half) and late (second half):
//! - meals per minute;
//! - mean latency from a tree's ripening to the agent's first arrival there (s; capped at the ripe window);
//! - anticipation: share of arrivals in the `antic` seconds before a tree ripens (no fruit and no smell yet), against the
//!   share expected if arrivals were spread evenly over the cycle (antic / period).
//! Each genome is tested with learning on and off (learnScale = 0) on the same developments and arenas. Unit of
//! replication: one life (one development, one arena seed). Output: JSON with every life and the summary per genome.
use crate::genome::{FoundersFile, Genome};
use crate::params::{default_species, Params, TreeOverrides, DT};
use crate::world::World;
use rayon::prelude::*;
use serde_json::{json, Value};

pub struct ProbeCfg {
    pub period: f64,
    pub duty: f64,
    pub seconds: f64,
    pub lives: u32,
    pub smell: f64,
    pub antic: f64,
    pub size: f64,
}

struct Life {
    meals: [f64; 2],
    latency: [f64; 2],
    antic: [f64; 2],
    arrivals: [u32; 2],
}

fn one_life(g: &Genome, world_cfg: Option<&Value>, c: &ProbeCfg, seed: u32, learn: bool) -> Life {
    let mut p = Params::default();
    if let Some(w) = world_cfg { p.apply_overrides(w); }
    let ov = json!({
        "W": c.size, "H": c.size, "treeSeeds": false, "treeLife": false, "predation": false, "reseed": false,
        "minPop": 0, "maxPop": 1, "toxicRule": "none", "smellRange": c.smell, "treePhaseJitter": 0.0,
        "reproThreshold": 1.0e12, "habitatOn": false
    });
    p.apply_overrides(&ov);
    if !learn { p.learn_scale = 0.0; }
    let mut w = World::from_empty(seed, p, default_species(), FoundersFile { world: None, lineages: vec![] });
    let s = c.size;
    let pos = [(0.25 * s, 0.25 * s), (0.75 * s, 0.25 * s), (0.5 * s, 0.8 * s)];
    for (i, &(x, y)) in pos.iter().enumerate() {
        let own = TreeOverrides {
            period: Some(c.period), phase: Some(1.0 - i as f64 / 3.0), duty: Some(c.duty), tau: Some(2.0), max: Some(4.0),
            rot: Some(2.0), life: Some(1.0e12), mature: Some(1.0), seed_every: Some(1.0e12), ..Default::default()
        };
        w.add_tree(x, y, 0, Some(16.0), false, Some(10.0), Some(own));
    }
    let lid = w.new_lineage("probe".into(), 0.0, g, 0);
    let mut a = w.build_agent(g.clone(), 0.5 * s, 0.5 * s, lid, 100.0, Some(seed.wrapping_mul(2654435761)));
    a.immortal = true;
    w.agents.push(a);
    let n = (c.seconds / DT).round() as u64;
    let half = c.seconds / 2.0;
    let mut near = [false; 3];
    let mut meals = [0f64; 2];
    let mut last_eaten = 0u32;
    let mut arrivals = [0u32; 2];
    let mut antic_n = [0u32; 2];
    let mut lat: [Vec<f64>; 2] = [vec![], vec![]];
    let mut waiting: [Option<f64>; 3] = [None; 3]; // ripening time of the current window, until the agent arrives
    let mut was_ripe = [false; 3];
    for _ in 0..n {
        w.tick();
        let t = w.t;
        let h = if t < half { 0 } else { 1 };
        let Some(ag) = w.agents.first() else { break };
        if ag.eaten > last_eaten { meals[h] += (ag.eaten - last_eaten) as f64; last_eaten = ag.eaten; }
        for (i, tr) in w.trees.iter().enumerate().take(3) {
            let ripe = w.in_season(tr);
            if ripe && !was_ripe[i] { waiting[i] = Some(t); }
            if !ripe { waiting[i] = None; }
            was_ripe[i] = ripe;
            let d = (ag.x - tr.x).hypot(ag.y - tr.y);
            let inside = d < tr.r + ag.r + 12.0;
            if inside && !near[i] {
                arrivals[h] += 1;
                // phase of this tree's cycle at arrival: seconds until it next ripens
                let f = ((t / c.period + 1.0 - i as f64 / 3.0) % 1.0 + 1.0) % 1.0;
                let until = (1.0 - f) * c.period;
                if !ripe && until <= c.antic { antic_n[h] += 1; }
                if let Some(t0) = waiting[i] { lat[h].push(t - t0); waiting[i] = None; }
            }
            near[i] = inside;
        }
    }
    let cap = c.duty * c.period;
    let mut out = Life { meals: [0.0; 2], latency: [f64::NAN; 2], antic: [f64::NAN; 2], arrivals };
    for h in 0..2 {
        out.meals[h] = meals[h] / (half / 60.0);
        // windows the agent never reached count as the whole ripe window
        let windows = (half / c.period).floor().max(1.0);
        let missed = (windows - lat[h].len() as f64).max(0.0);
        out.latency[h] = (lat[h].iter().sum::<f64>() + missed * cap) / (lat[h].len() as f64 + missed);
        if arrivals[h] > 0 { out.antic[h] = antic_n[h] as f64 / arrivals[h] as f64; }
    }
    out
}

fn mean_ci(v: &[f64]) -> Value {
    let x: Vec<f64> = v.iter().cloned().filter(|z| z.is_finite()).collect();
    let n = x.len() as f64;
    if n < 2.0 { return json!({"mean": x.first(), "ci95": null, "n": n}); }
    let m = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|z| (z - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let h = 1.96 * sd / n.sqrt();
    json!({"mean": m, "ci95": [m - h, m + h], "n": n})
}

pub fn run(ff: &FoundersFile, c: &ProbeCfg) -> Value {
    let mut genomes = vec![];
    for l in &ff.lineages {
        for (gi, g) in l.genome_list().into_iter().enumerate() {
            if g.is_pred() { continue; }
            genomes.push((format!("{} #{}", l.name, gi), g));
        }
    }
    let mut res = vec![];
    for (name, g) in &genomes {
        let mut by_cond = serde_json::Map::new();
        for learn in [true, false] {
            let lives: Vec<Life> = (0..c.lives).into_par_iter()
                .map(|k| one_life(g, ff.world.as_ref(), c, 1000 + k, learn)).collect();
            let col = |f: &dyn Fn(&Life) -> f64| -> Vec<f64> { lives.iter().map(|l| f(l)).collect() };
            let d_lat: Vec<f64> = lives.iter().map(|l| l.latency[1] - l.latency[0]).collect();
            by_cond.insert(if learn { "learning_on".into() } else { "learning_off".into() }, json!({
                "meals_per_min": {"early": mean_ci(&col(&|l| l.meals[0])), "late": mean_ci(&col(&|l| l.meals[1]))},
                "latency_s": {"early": mean_ci(&col(&|l| l.latency[0])), "late": mean_ci(&col(&|l| l.latency[1]))},
                "latency_late_minus_early": mean_ci(&d_lat),
                "anticipation_share": {"early": mean_ci(&col(&|l| l.antic[0])), "late": mean_ci(&col(&|l| l.antic[1]))},
                "arrivals": {"early": mean_ci(&col(&|l| l.arrivals[0] as f64)), "late": mean_ci(&col(&|l| l.arrivals[1] as f64))},
                "lives": lives.iter().map(|l| json!({"meals": l.meals, "latency": l.latency, "antic": l.antic,
                                                      "arrivals": l.arrivals})).collect::<Vec<_>>(),
            }));
        }
        let g_ = |c: &str, k: &str, h: &str| by_cond[c][k][h]["mean"].as_f64().unwrap_or(f64::NAN);
        eprintln!("probe: {} | late, learning on / off: meals/min {:.2} / {:.2}, latency {:.1} / {:.1} s, anticipation {:.2} / {:.2} \
(chance {:.2}); early on: meals {:.2}, latency {:.1}, anticipation {:.2}", name,
            g_("learning_on", "meals_per_min", "late"), g_("learning_off", "meals_per_min", "late"),
            g_("learning_on", "latency_s", "late"), g_("learning_off", "latency_s", "late"),
            g_("learning_on", "anticipation_share", "late"), g_("learning_off", "anticipation_share", "late"), c.antic / c.period,
            g_("learning_on", "meals_per_min", "early"), g_("learning_on", "latency_s", "early"), g_("learning_on", "anticipation_share", "early"));
        res.push(json!({"genome": name, "results": by_cond}));
    }
    json!({
        "test": "three trees ripening in turn, beyond smell range; one immortal forager; learning on vs off",
        "period_s": c.period, "duty": c.duty, "seconds": c.seconds, "lives": c.lives, "smell_range": c.smell,
        "arena": c.size, "anticipation_window_s": c.antic, "anticipation_chance": c.antic / c.period,
        "how_to_read": "A forager that learns where and when (map with timing) shows, late vs early and on vs off: more meals, \
shorter latency from ripening to arrival, and an anticipation share above chance. A reactive forager shows none of the three.",
        "genomes": res,
    })
}
