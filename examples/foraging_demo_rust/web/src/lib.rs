//! The simulator for a web page: the same source files as the command-line program, behind a few C functions.
//! Requests and answers are JSON texts in the module's memory: the page writes a text at `buf_alloc(len)`, calls a
//! function, and reads the answer at `out_ptr()` / `out_len()`. Built by `../build_web.py`.
#![allow(dead_code)]

#[path = "../../src/clock.rs"] mod clock;
#[path = "../../src/dendrite.rs"] mod dendrite;
#[path = "../../src/dev.rs"] mod dev;
#[path = "../../src/expr.rs"] mod expr;
#[path = "../../src/genome.rs"] mod genome;
#[path = "../../src/jsmath.rs"] mod jsmath;
#[path = "../../src/lif.rs"] mod lif;
#[path = "../../src/morpho.rs"] mod morpho;
#[path = "../../src/ow.rs"] mod ow;
#[path = "../../src/ow2.rs"] mod ow2;
#[path = "../../src/params.rs"] mod params;
#[path = "../../src/rng.rs"] mod rng;
#[path = "../../src/tissue.rs"] mod tissue;
#[path = "../../src/world.rs"] mod world;

use params::{Params, DT};
use serde_json::{json, Value};
use std::cell::RefCell;

/// One life on the page: a grown animal in the full simulator, or a scripted or hand-driven one in the 2-D orchard alone
pub enum Sim {
    Brain { w: Box<world::World>, spikes: Vec<u16>, scripted: bool },
    Walk { w: ow2::Ow2World, a: ow2::Walker, bot: Option<ow2::Bot>, hand: [f64; 4], mouth: bool },
}

struct State { sim: Option<Sim>, events: Vec<Value>, last: (f64, u32, u32), input: Vec<u8>, out: Vec<u8> }

thread_local! {
    static S: RefCell<State> = const { RefCell::new(State { sim: None, events: Vec::new(), last: (0.0, 0, 0), input: Vec::new(), out: Vec::new() }) };
}

fn request(s: &State) -> Value { serde_json::from_slice(&s.input).unwrap_or(Value::Null) }
fn r1(x: f64) -> f64 { (x * 10.0).round() / 10.0 }
fn r3(x: f64) -> f64 { (x * 1000.0).round() / 1000.0 }

#[no_mangle]
pub extern "C" fn buf_alloc(n: usize) -> *mut u8 { S.with(|s| { let mut s = s.borrow_mut(); s.input = vec![0; n]; s.input.as_mut_ptr() }) }
#[no_mangle]
pub extern "C" fn out_ptr() -> *const u8 { S.with(|s| s.borrow().out.as_ptr()) }
#[no_mangle]
pub extern "C" fn out_len() -> usize { S.with(|s| s.borrow().out.len()) }

/// Parameters as `whisker-orchard micro` sets them: one animal, no births, no predators, no reseeding
pub fn micro_params(world: &Value) -> (Params, Vec<params::TreeSpecies>) {
    let mut p = Params::default();
    p.apply_overrides(world);
    p.reseed = false; p.min_pop = 0; p.repro_threshold = 1e9; p.mate_threshold = 1e9; p.predation = false;
    p.pred_min = 0; p.pred_max = 0; p.tree_seeds = false; p.tree_life = false;
    p.floor_da = 0; p.floor_plastic = 0; p.floor_eta = 0.0;
    (p, params::species_with_overrides(params::default_species(), world.get("species")))
}

/// A new life. Request: {"world": {...}, "genome": {...} or null, "seed": n, "control": "brain" | "hand" | scripted name,
/// "learning": bool}. Without a genome the life runs in the 2-D orchard alone (no brain is grown).
pub fn start(q: &Value) -> Value {
    let seed = q["seed"].as_u64().unwrap_or(1) as u32;
    let control = q["control"].as_str().unwrap_or("brain").to_string();
    let (mut p, species) = micro_params(&q["world"]);
    let sim = if q["genome"].is_null() {
        let w = ow2::Ow2World::new(seed, &p.ow2);
        let a = ow2::Walker::new(&w, seed);
        let bot = ow2::BotKind::parse(&control).map(|k| ow2::Bot::new(k, seed, w.sites.len(), w.cfg.n_fog));
        Sim::Walk { w, a, bot, hand: [0.0; 4], mouth: false }
    } else {
        let mut g: genome::Genome = match serde_json::from_value(q["genome"].clone()) { Ok(g) => g, Err(e) => return json!({"error": e.to_string()}) };
        if q["learning"] == json!(false) { p.learn_scale = 0.0; }
        let scripted = control != "brain" && control != "hand";
        if scripted { p.track_policy = control.clone(); }
        if p.add_recurrent { genome::add_recurrent(&mut g); }
        if p.add_assoc { genome::add_assoc(&mut g); }
        if !p.sense_links.trim().is_empty() { let l = p.sense_links.clone(); genome::add_sense_links(&mut g, &l); }
        g.rebuild_cache();
        let ff = genome::FoundersFile { world: None, lineages: vec![genome::FounderLineage { name: "g".into(), count: 1, genome: Some(g), genomes: None }] };
        let mut w = world::World::new(seed, p, species, ff);
        for a in w.agents.iter_mut() { a.immortal = true; }
        if control == "hand" { w.manual = Some([0.0; 4]); }
        let n = w.agents.first().map(|a| a.st.cnt.len()).unwrap_or(0);
        Sim::Brain { w: Box::new(w), spikes: vec![0; n], scripted }
    };
    let ans = layout(&sim);
    S.with(|s| { let mut s = s.borrow_mut(); s.sim = Some(sim); s.events.clear(); s.last = (0.0, 0, 0); });
    ans
}

/// What does not change (often) during a life: size, trees, groves, rules, brain
fn layout(sim: &Sim) -> Value {
    match sim {
        Sim::Walk { w, .. } => json!({"orchard": orchard(w)}),
        Sim::Brain { w, .. } => {
            let mut v = json!({"brain": w.agents.first().map(brain)});
            if let Some(st) = &w.ow2 { v["orchard"] = orchard(&st.w); }
            if let Some(st) = &w.ow { v["ring"] = json!({"w": w.p.w, "trees": ring_trees(w), "rules": {"repeat": st.repeat_sign, "every": st.count_n, "jackpot": st.jackpot_sp},
                "ref": {"open": st.ref_always_open, "reflex": st.ref_reflex, "oracle": st.ref_oracle}, "mods": 10}); }
            v
        }
    }
}

fn ring_trees(w: &world::World) -> Value {
    let Some(st) = &w.ow else { return Value::Null };
    json!(w.trees.iter().zip(&st.trees).map(|(t, o)| json!({"x": r1(t.x), "od": [r3(o.od[0] * o.jitter_scale), r3(o.od[1] * o.jitter_scale), r3(o.od[2] * o.jitter_scale)],
        "mute": o.silent, "hid": o.pred_silent, "trap": o.is_trap, "e": if o.is_trap { -o.harm } else { o.energy }, "mod": o.mod_id, "second": o.is_repeat_2nd,
        "sign": if o.is_signpost { o.signpost_val as i32 } else { 0 }, "post": o.is_signpost, "tv": o.noisy_tv, "dark": o.dark_seg, "pred": o.is_predictor, "novel": o.is_novel, "seg": o.seg_id})).collect::<Vec<_>>())
}

fn orchard(w: &ow2::Ow2World) -> Value {
    let r = &w.rules;
    json!({"w": w.w, "h": w.h, "r": w.cfg.tree_r, "spacing": w.cfg.spacing, "groveR": w.cfg.grove_r * w.cfg.spacing,
        "groves": w.groves.iter().map(|g| json!([r1(g.0), r1(g.1), match g.2 { ow2::Ground::Dark => "dark", ow2::Ground::Fog(_) => "fog", _ => "light" }])).collect::<Vec<_>>(),
        "sites": w.sites.iter().map(|s| json!([r1(s.x), r1(s.y), kind_code(s.kind)])).collect::<Vec<_>>(),
        "rules": {"plane": r.plane.map(r3), "poison": r.poison_od, "herald": r.herald_od, "novel": r.novel_od, "jackpot": r.jackpot_sp, "twinGood": r.twin_good,
            "event": match r.herald { ow2::Herald::Species => json!("species"), ow2::Herald::Twin => json!("twin"), ow2::Herald::Count(n) => json!(n) },
            "sector": r.sector, "dir0": r.dir0, "signFlip": r.sign_flip, "levels": (0..8).map(|j| r.level(j)).collect::<Vec<_>>()}})
}

fn kind_code(k: ow2::Kind) -> i32 {
    match k { ow2::Kind::Mute => 0, ow2::Kind::Map => 1, ow2::Kind::Herald => 2, ow2::Kind::Poison => 3, ow2::Kind::Novel(_) => 4, ow2::Kind::Twin(_) => 5, ow2::Kind::Noisy => 6, ow2::Kind::Sign => 7 }
}

/// Cells (position, region, role, sign) and a sample of the synapses of a grown brain
fn brain(a: &world::Agent) -> Value {
    let t = &a.tis;
    let ne = t.syn.pre.len();
    let step = (ne / 2500).max(1);
    json!({"n": t.n, "e": ne, "plastic": t.syn.plastic.iter().filter(|&&x| x != 0).count(),
        "x": t.x.iter().map(|&v| r3(v)).collect::<Vec<_>>(), "y": t.y.iter().map(|&v| r3(v)).collect::<Vec<_>>(), "z": t.z.iter().map(|&v| r3(v)).collect::<Vec<_>>(),
        "region": t.region, "role": t.role, "io": t.io, "sign": t.sign, "alive": t.alive,
        "da": (0..t.n).map(|i| t.typ[i] == 7).collect::<Vec<_>>(),
        "syn": (0..ne).step_by(step).map(|k| json!([t.syn.pre[k], t.syn.post[k], t.syn.plastic[k]])).collect::<Vec<_>>()})
}

/// `n` steps of 1/30 s
pub fn run(sim: &mut Sim, n: u32, events: &mut Vec<Value>, last: &mut (f64, u32, u32)) {
    for _ in 0..n {
        match sim {
            Sim::Walk { w, a, bot, hand, mouth } => {
                w.tick(DT);
                let c = match bot { Some(b) => b.act(w, &a.life, a.x, a.y, a.ang, a.r), None => (hand[0], hand[1], hand[2] > 0.0, hand[3] > 0.0) };
                let o = a.step(w, c.0, c.1, c.2, c.3, DT);
                if let Some(b) = bot { b.learn(w, &a.life, &o); }
                note(events, w.t, &o, &a.life);
                *mouth = c.2;
            }
            Sim::Brain { w, spikes, .. } => {
                w.tick();
                let Some(a) = w.agents.first() else { continue };
                for (s, &c) in spikes.iter_mut().zip(&a.st.cnt) { *s = s.saturating_add(c); }
                if a.eaten != last.1 || a.poisoned != last.2 {
                    events.push(json!({"t": r1(w.t), "ev": if a.eaten != last.1 { "good" } else { "bad" }, "de": r1(a.food_e - last.0), "x": r1(a.x), "y": r1(a.y)}));
                    if events.len() > 400 { events.remove(0); }
                }
                *last = (a.food_e, a.eaten, a.poisoned);
            }
        }
    }
}

fn note(events: &mut Vec<Value>, t: f64, o: &ow2::Out, l: &ow2::Life) {
    if o.ev == ow2::Event::None { return; }
    let (name, sign) = match o.ev { ow2::Event::Sign(v) => ("sign", v), ow2::Event::Food => ("food", 1), ow2::Event::Trap => ("trap", -1), ow2::Event::Hidden => ("hidden", 1),
        ow2::Event::Bitter => ("bitter", -1), ow2::Event::TasteGood => ("tasteGood", 1), ow2::Event::TasteBad => ("tasteBad", -1), _ => ("tasteEmpty", -1) };
    events.push(json!({"t": r1(t), "ev": name, "v": sign, "de": r1(o.de), "site": o.site, "k": l.trail.map(|x| x.k).unwrap_or(0), "start": o.trail_start}));
    if events.len() > 400 { events.remove(0); }
}

/// The state to draw now. `reveal` adds what the animal cannot sense.
pub fn frame(sim: &mut Sim, events: &mut Vec<Value>, reveal: bool) -> Value {
    let ev = std::mem::take(events);
    match sim {
        Sim::Walk { w, a, bot, mouth, .. } => {
            let mut v = orchard_frame(w, &a.life, a.x, a.y, a.ang, a.r, reveal);
            v["ev"] = json!(ev);
            v["mouth"] = json!(*mouth);
            if let Some(b) = bot { v["known"] = json!(b.steps_known()); v["belief"] = json!(r3(b.belief)); }
            v
        }
        Sim::Brain { w, spikes, scripted } => {
            let Some(a) = w.agents.first() else { return Value::Null };
            let mut v = json!({"t": r3(w.t), "x": r1(a.x), "y": r1(a.y), "ang": r3(a.ang), "e": r1(a.food_e), "fwd": r3(a.last_fwd), "mouth": a.last_eat > 0.0, "good": r3(a.good), "bad": r3(a.bad),
                "da": r3(a.dopa), "eaten": a.eaten, "harmed": a.poisoned, "inp": a.inp.iter().map(|&x| r3(x)).collect::<Vec<_>>()});
            if !*scripted { v["spk"] = json!(spikes); }
            spikes.fill(0);
            if let Some(st) = &w.ow2 {
                let none = ow2::Life::default();
                let o = orchard_frame(&st.w, st.lives.get(&a.id).unwrap_or(&none), a.x, a.y, a.ang, a.r, reveal);
                for (k, x) in o.as_object().unwrap() { v[k] = x.clone(); }
                v["mouth"] = json!(a.last_eat > 0.0);
            }
            if let Some(st) = &w.ow {
                let m = st.metrics.get(&a.id);
                v["lap"] = json!(st.lap);
                v["mods"] = json!(m.map(|m| m.mod_energy.iter().map(|&x| r1(x)).collect::<Vec<_>>()));
                v["cur"] = json!(st.cur_tree.get(&a.id));
                v["tasted"] = json!(st.tasted.get(&a.id));
                v["acted"] = json!(st.acted.get(&a.id));
                v["sign"] = json!(st.signpost_done.get(&a.id));
                v["openFrac"] = json!(m.map(|m| r3(m.mouth_open_frac())));
            }
            v["ev"] = json!(ev);
            v
        }
    }
}

fn orchard_frame(w: &ow2::Ow2World, l: &ow2::Life, x: f64, y: f64, ang: f64, r: f64, reveal: bool) -> Value {
    let s = w.sense(l, x, y, r);
    let mut v = json!({"t": r3(w.t), "x": r1(x), "y": r1(y), "ang": r3(ang), "e": r1(l.m.energy), "m": l.m, "light": s.light, "contact": s.contact, "od": s.od, "odSite": s.od_site,
        "tasteGood": s.tasted_good, "tasteBad": s.tasted_bad, "hold": l.busy_until > w.t, "acted": l.acted, "sign": l.sign_read,
        "fruit": w.sites.iter().map(|s| s.fruit as u8).collect::<Vec<_>>(), "ods": w.sites.iter().map(|s| s.od.map(r3)).collect::<Vec<_>>()});
    if reveal {
        v["val"] = json!((0..w.sites.len()).map(|i| w.value(i)).collect::<Vec<_>>());
        v["fog"] = json!((0..w.cfg.n_fog).map(|g| w.fog_flipped(g as u8)).collect::<Vec<_>>());
        if let Some(tr) = &l.trail {
            let mut path = Vec::new();
            let mut q = *tr;
            for _ in 0..8 { let (k, i, d) = w.next_step(&q); path.push(json!([i, k])); q = ow2::Trail { at: i, k: q.k + 1, dir: d, deadline: 0.0 }; }
            v["next"] = json!(path);
        }
    }
    if let Some(tr) = &l.trail { v["trail"] = json!({"at": tr.at, "k": tr.k, "left": r1(tr.deadline - w.t)}); }
    v
}

fn answer(v: Value) { S.with(|s| s.borrow_mut().out = v.to_string().into_bytes()); }

#[no_mangle]
pub extern "C" fn sim_start() { let q = S.with(|s| request(&s.borrow())); let v = start(&q); answer(v); }

/// Hands of the person: forward (-1 to 1), turn (-1 left to 1 right), mouth and tongue (> 0 = open, out)
#[no_mangle]
pub extern "C" fn sim_hand(fwd: f64, turn: f64, mouth: f64, tongue: f64) {
    S.with(|s| match s.borrow_mut().sim.as_mut() {
        Some(Sim::Walk { hand, .. }) => *hand = [fwd, turn, mouth, tongue],
        Some(Sim::Brain { w, .. }) => if w.manual.is_some() { w.manual = Some([fwd, turn, mouth, tongue]) },
        None => {}
    });
}

#[no_mangle]
pub extern "C" fn sim_step(n: u32) {
    S.with(|s| { let s = &mut *s.borrow_mut(); if let Some(sim) = s.sim.as_mut() { run(sim, n, &mut s.events, &mut s.last); } });
}

#[no_mangle]
pub extern "C" fn sim_frame(reveal: u32) {
    let v = S.with(|s| { let s = &mut *s.borrow_mut(); match s.sim.as_mut() { Some(sim) => frame(sim, &mut s.events, reveal != 0), None => Value::Null } });
    answer(v);
}

/// The trees of the ring as they stand now (they are dealt again after every lap)
#[no_mangle]
pub extern "C" fn sim_ring() {
    let v = S.with(|s| match s.borrow().sim.as_ref() { Some(Sim::Brain { w, .. }) => ring_trees(w), _ => Value::Null });
    answer(v);
}

/// Whole lives of scripted animals in the 2-D orchard. Request: {"world", "seed", "seconds", "bins", "bots": [names]}.
/// Answer: for each name the energy at the end of each bin.
#[no_mangle]
pub extern "C" fn sim_bots() {
    let q = S.with(|s| request(&s.borrow()));
    let (p, _) = micro_params(&q["world"]);
    let bins = q["bins"].as_u64().unwrap_or(60) as usize;
    let mut out = serde_json::Map::new();
    for b in q["bots"].as_array().into_iter().flatten().filter_map(|b| b.as_str()) {
        let Some(k) = ow2::BotKind::parse(b) else { continue };
        let (m, parts) = ow2::run_bot(k, q["seed"].as_u64().unwrap_or(1) as u32, &p.ow2, q["seconds"].as_f64().unwrap_or(600.0), bins);
        let mut e = 0.0;
        out.insert(b.into(), json!({"curve": parts.iter().map(|x| { e += x; e.round() }).collect::<Vec<_>>(), "m": m}));
    }
    answer(Value::Object(out));
}
