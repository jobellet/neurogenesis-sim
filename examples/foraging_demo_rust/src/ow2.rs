//! `ow2` (2026-12-22): a 2-D orchard whose hidden rules are nested and never end (the 2-D equivalent of `ow1`).
//!
//! Off by default (`Params::ow2_on == false`): no other world changes.
//!
//! The orchard is a hexagonal grid of trees on a torus. One site in three is a mute tree: it has no smell, and it is bitter
//! unless a hidden fruit is there. All rules are drawn from the life's seed, so nothing can be stored in the genes except
//! the way to look for rules. Every rule needs the one before it:
//!
//! | depth | rule                                                                                     | `ow1` template           |
//! |-------|------------------------------------------------------------------------------------------|--------------------------|
//! | 1     | a plane in the 3-D smell space separates food from traps                                 | value_map, novel_jackpot |
//! | 2     | in dark groves the map is flipped                                                        | context_gate             |
//! | 3     | in fog groves the map is flipped or not, redrawn every `fogPeriod` s; a signpost tells   | signpost                 |
//! | 4     | an event (a species, the second of a twin, every n-th meal) puts a hidden ripe fruit on  | successor, after_repeat, |
//! |       | the mute tree in one compass sector                                                      | count                    |
//! | 5     | after each hidden fruit the next one is one step further, with a fixed turn: a trail     | (new, needs 2-D)         |
//! | 6     | every n1-th turn of the trail is another turn                                            | count, nested once       |
//! | 7     | every (n1 n2)-th turn is another one again, and so on without a last level               | count, nested again      |
//!
//! The k-th fruit of a trail pays `trailBase + trailGain * k`: a longer run without an error pays more per step, so every
//! deeper rule is worth learning, and only the length of the life limits how deep it pays to go.
//!
//! The module also holds scripted animals (`Bot`): memoryless ones, ones told the rules up to a depth, and two that start
//! with nothing and learn (`Rote` remembers what worked at each step, `Model` infers the nested rule).

use crate::rng::{fmix32, Mulberry32};
use crate::params::{BAND0, NIN, TASTE0};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Ow2Cfg {
    /// trees per row (a multiple of 3) and rows (even); distance between neighbouring trees (px)
    pub nx: usize,
    pub ny: usize,
    pub spacing: f64,
    pub tree_r: f64,
    pub food: f64,
    pub trap_harm: f64,
    pub poison_harm: f64,
    pub jackpot: f64,
    /// in fog groves food and harm are both multiplied by this (blind eating there must lose, not gain)
    pub fog_mul: f64,
    /// harm of opening the mouth at a mute tree without a hidden fruit
    pub mute_harm: f64,
    pub trail_base: f64,
    pub trail_gain: f64,
    /// time (s) the next hidden fruit waits
    pub trail_window: f64,
    pub regrow: f64,
    pub mouth_cost: f64,
    pub bite_delay: f64,
    /// a hidden fruit is caught only with the mouth open within this time (s) of arrival
    pub catch_window: f64,
    pub taste_cost: f64,
    pub taste_time: f64,
    pub taste_frac: f64,
    pub sign_dwell: f64,
    pub smell_lead: f64,
    pub fog_period: f64,
    pub n_dark: usize,
    pub n_fog: usize,
    /// in dark groves food and harm are both multiplied by this
    pub dark_mul: f64,
    /// reach (px) of the smell that the two nostrils compare to steer
    pub smell_lambda: f64,
    /// radius of a grove, in tree distances
    pub grove_r: f64,
    /// deepest level of the nested turn rule (0 = no last level)
    pub max_level: usize,
}

impl Default for Ow2Cfg {
    fn default() -> Self {
        Self {
            nx: 15, ny: 14, spacing: 90.0, tree_r: 16.0,
            food: 60.0, trap_harm: 120.0, poison_harm: 180.0, jackpot: 300.0, fog_mul: 3.0, mute_harm: 80.0,
            trail_base: 80.0, trail_gain: 20.0, trail_window: 12.0, regrow: 90.0,
            mouth_cost: 1.5, bite_delay: 0.16, catch_window: 0.1, taste_cost: 30.0, taste_time: 0.6, taste_frac: 0.2,
            sign_dwell: 0.5, smell_lead: 24.0, fog_period: 60.0, n_dark: 2, n_fog: 2, dark_mul: 2.0, smell_lambda: 30.0, grove_r: 2.1, max_level: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Kind { Mute, Map, Herald, Poison, Novel(u8), Twin(usize), Noisy, Sign }

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Ground { Light, Dark, Fog(u8) }

#[derive(Clone, Debug)]
pub struct Site {
    pub x: f64,
    pub y: f64,
    pub kind: Kind,
    pub ground: Ground,
    pub od: [f64; 3],
    pub fruit: bool,
    pub regrow_at: f64,
    /// twins: the partner has been eaten, this is now the second one
    pub second: bool,
}

/// What starts a trail in this life
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Herald { Species, Twin, Count(u32) }

/// The turns (in steps of 60 degrees) that the trail rule may use; a half turn is left out
pub const TURNS: [i32; 5] = [-2, -1, 0, 1, 2];
/// Compass directions from a mute tree to its six nearest mute trees: 30 + 60 d degrees
fn dir_angle(d: i32) -> f64 { (30.0 + 60.0 * d.rem_euclid(6) as f64) * PI / 180.0 }
/// Compass direction of the three sectors in which the first hidden fruit can lie
pub fn sector_angle(s: i32) -> f64 { (30.0 + 120.0 * s.rem_euclid(3) as f64) * PI / 180.0 }

#[derive(Clone, Debug)]
pub struct Rules {
    pub seed: u32,
    pub plane: [f64; 3],
    pub poison_od: [f64; 3],
    pub herald_od: [f64; 3],
    pub novel_od: [[f64; 3]; 5],
    pub jackpot_sp: u8,
    pub twin_good: bool,
    pub herald: Herald,
    pub sector: i32,
    /// direction of the second step of every trail
    pub dir0: i32,
    pub sign_flip: bool,
    /// the nested turn rule: `levels[0] = (1, base turn)`, `levels[j] = (n_j, turn)`, made on demand
    pub max_level: usize,
}

impl Rules {
    pub fn draw(seed: u32, max_level: usize) -> Self {
        let mut r = Mulberry32::new(fmix32(seed ^ 0x2D0A_5EED));
        let mut plane = [0.0f64; 3];
        loop {
            for v in plane.iter_mut() { *v = r.range(-1.0, 1.0); }
            let n = (plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]).sqrt();
            if n > 0.2 { for v in plane.iter_mut() { *v /= n; } break; }
        }
        // the fixed odours of a life lie apart from each other
        let mut fixed: Vec<[f64; 3]> = Vec::new();
        while fixed.len() < 7 {
            let mut o = rand_od(&mut r);
            for _ in 0..200 {
                if fixed.iter().all(|f| od_dist(f, &o) > 0.3) { break; }
                o = rand_od(&mut r);
            }
            fixed.push(o);
        }
        let herald = match r.rint(3) { 0 => Herald::Species, 1 => Herald::Twin, _ => Herald::Count(2 + r.rint(3) as u32) };
        Self {
            seed, plane,
            poison_od: fixed[0], herald_od: fixed[1],
            novel_od: [fixed[2], fixed[3], fixed[4], fixed[5], fixed[6]],
            jackpot_sp: r.rint(5) as u8,
            twin_good: r.next_f64() < 0.5,
            herald,
            sector: r.rint(3) as i32,
            dir0: r.rint(6) as i32,
            sign_flip: r.next_f64() < 0.5,
            max_level,
        }
    }

    /// (n_j, turn_j) of level `j`; level 0 is the base turn (n = 1). The turn of a level always differs from that of the
    /// level below, so whoever ignores level j is wrong at every one of its events.
    pub fn level(&self, j: usize) -> (u32, i32) {
        let mut prev = 99;
        let mut out = (1, 0);
        for i in 0..=j {
            let mut r = Mulberry32::new(fmix32(self.seed ^ 0x7A11_0000 ^ (i as u32).wrapping_mul(0x9E37_79B1)));
            let n = if i == 0 { 1 } else { 2 + r.rint(3) as u32 };
            let opts: Vec<i32> = TURNS.iter().copied().filter(|&t| t != prev).collect();
            let a = opts[r.rint(opts.len())];
            prev = a;
            out = (n, a);
        }
        out
    }

    /// Which level decides turn number `m` (m >= 1), and the turn
    pub fn turn(&self, m: u32) -> (usize, i32) {
        let (mut j, mut nn) = (0usize, 1u64);
        let mut a = self.level(0).1;
        loop {
            if self.max_level > 0 && j >= self.max_level { break; }
            let (n, t) = self.level(j + 1);
            nn *= n as u64;
            if m as u64 % nn != 0 { break; }
            j += 1;
            a = t;
        }
        (j, a)
    }
}

pub fn od_dist(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}
fn rand_od(r: &mut Mulberry32) -> [f64; 3] { [r.range(0.08, 0.92), r.range(0.08, 0.92), r.range(0.08, 0.92)] }
fn wrap_angle(mut a: f64) -> f64 {
    while a > PI { a -= 2.0 * PI; }
    while a <= -PI { a += 2.0 * PI; }
    a
}

/// A trail of hidden fruits under way
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trail {
    /// the tree the next step starts from
    pub at: usize,
    /// hidden fruits already caught on this trail
    pub k: u32,
    /// compass direction of the last step (0-5)
    pub dir: i32,
    pub deadline: f64,
}

pub const M_POISON: usize = 0;
pub const M_MAP: usize = 1;
pub const M_DARK: usize = 2;
pub const M_FOG: usize = 3;
pub const M_NOVEL: usize = 4;
pub const M_TWIN: usize = 5;
pub const M_HERALD: usize = 6;
pub const M_TRAIL: usize = 7;
pub const M_MUTE: usize = 8;
pub const M_COST: usize = 9;
pub const MOD_NAMES: [&str; 10] = ["poison", "map", "dark", "fog", "novel", "twin", "herald", "trail", "mute", "cost"];

/// Names of the trail step kinds: first fruit, second step, base turn, then one per nested level
pub const N_STEP: usize = 12;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Metrics {
    pub energy: f64,
    pub by_mod: [f64; 10],
    /// trail steps tried and caught, by what decides them: 0 = first fruit, 1 = second step, 2 = base turn, 2 + j = level j
    pub tries: [u32; N_STEP],
    pub hits: [u32; N_STEP],
    pub best_run: u32,
    pub trails: u32,
    pub meals: u32,
    pub traps: u32,
    pub mute_wrong: u32,
    pub tastes: u32,
}

/// What one animal has done and where it stands (its private state in the world)
#[derive(Clone, Debug, Default)]
pub struct Life {
    pub cur: Option<usize>,
    pub arr_t: f64,
    pub acted: bool,
    pub tasted: bool,
    pub busy_until: f64,
    pub dwell: f64,
    pub sign_read: Option<i8>,
    pub noisy_od: [f64; 3],
    pub trail: Option<Trail>,
    pub food_meals: u32,
    pub m: Metrics,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Event { None, Food, Trap, Hidden, Bitter, TasteGood, TasteBad, TasteEmpty, Sign(i8) }

/// What happened in one step of an animal: energy, dopamine signal, whether it must stand still (sampling), the event
#[derive(Clone, Copy, Debug)]
pub struct Out { pub de: f64, pub da: f64, pub good: bool, pub bad: bool, pub hold: bool, pub ev: Event, pub site: Option<usize>, pub trail_start: bool }

/// What the animal can sense of the trees at a place
#[derive(Clone, Copy, Debug, Default)]
pub struct Sense {
    /// index of the tree in contact
    pub contact: Option<usize>,
    /// smell of the tree in contact, or of the nearest one within `smellLead` of contact; None for mute or bare trees
    pub od: Option<[f64; 3]>,
    pub od_site: Option<usize>,
    /// 0 in the light, 1 in a dark grove, 0.5 in fog
    pub light: f64,
    pub tasted_good: bool,
    pub tasted_bad: bool,
}

#[derive(Clone, Debug)]
pub struct Ow2World {
    pub cfg: Ow2Cfg,
    pub rules: Rules,
    pub sites: Vec<Site>,
    pub groves: Vec<(f64, f64, Ground)>,
    pub t: f64,
    pub w: f64,
    pub h: f64,
    dy: f64,
    rng: Mulberry32,
}

impl Ow2World {
    pub fn new(seed: u32, cfg: &Ow2Cfg) -> Self {
        let mut cfg = cfg.clone();
        cfg.nx = (cfg.nx.max(9) / 3) * 3;
        cfg.ny = (cfg.ny.max(8) / 2) * 2;
        let rules = Rules::draw(seed, cfg.max_level);
        let dy = cfg.spacing * 3f64.sqrt() / 2.0;
        let (w, h) = (cfg.nx as f64 * cfg.spacing, cfg.ny as f64 * dy);
        let mut s = Self { rules, sites: Vec::new(), groves: Vec::new(), t: 0.0, w, h, dy, rng: Mulberry32::new(fmix32(seed ^ 0x51E5_0D02)), cfg };
        s.place();
        s
    }

    /// Shortest vector from a to b on the torus
    pub fn delta(&self, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64) {
        let mut dx = (bx - ax).rem_euclid(self.w);
        if dx > self.w * 0.5 { dx -= self.w; }
        let mut dy = (by - ay).rem_euclid(self.h);
        if dy > self.h * 0.5 { dy -= self.h; }
        (dx, dy)
    }

    /// Index of the grid site nearest to a point, and its distance
    pub fn nearest(&self, x: f64, y: f64) -> (usize, f64) {
        let (nx, ny) = (self.cfg.nx as i64, self.cfg.ny as i64);
        let row0 = (y / self.dy).round() as i64;
        let (mut bi, mut bd) = (0usize, f64::INFINITY);
        for row in row0 - 1..=row0 + 1 {
            let r = row.rem_euclid(ny);
            let shift = if r % 2 == 1 { 0.5 } else { 0.0 };
            let c = ((x / self.cfg.spacing - shift).round() as i64).rem_euclid(nx);
            let i = (r * nx + c) as usize;
            let (dx, dyy) = self.delta(x, y, self.sites[i].x, self.sites[i].y);
            let d = dx.hypot(dyy);
            if d < bd { bd = d; bi = i; }
        }
        (bi, bd)
    }

    /// The site at a compass direction and distance from another one
    pub fn site_at(&self, from: usize, ang: f64, dist: f64) -> usize {
        let s = &self.sites[from];
        self.nearest((s.x + ang.cos() * dist).rem_euclid(self.w), (s.y + ang.sin() * dist).rem_euclid(self.h)).0
    }

    /// The mute tree one trail step away in direction `d`
    pub fn mute_step(&self, from: usize, d: i32) -> usize { self.site_at(from, dir_angle(d), self.cfg.spacing * 3f64.sqrt()) }

    /// The mute neighbour of a smelling tree whose compass direction lies in sector `s`
    pub fn mute_sector(&self, from: usize, s: i32) -> usize {
        let want = sector_angle(s);
        let mut best = (from, 9.0);
        for k in 0..6 {
            let a = k as f64 * PI / 3.0;
            let i = self.site_at(from, a, self.cfg.spacing);
            if self.sites[i].kind != Kind::Mute { continue; }
            let off = wrap_angle(a - want).abs();
            if off < best.1 { best = (i, off); }
        }
        best.0
    }

    fn place(&mut self) {
        let (nx, ny) = (self.cfg.nx, self.cfg.ny);
        let c = self.cfg.clone();
        for r in 0..ny {
            for q in 0..nx {
                let x = (q as f64 + if r % 2 == 1 { 0.5 } else { 0.0 }) * c.spacing;
                // three colours of the hexagonal grid: neighbours always differ; colour 0 is mute
                let axial = q as i64 - (r as i64 - (r as i64 & 1)) / 2;
                let mute = (axial - r as i64).rem_euclid(3) == 0;
                self.sites.push(Site { x, y: r as f64 * self.dy, kind: if mute { Kind::Mute } else { Kind::Map }, ground: Ground::Light,
                    od: [0.0; 3], fruit: !mute, regrow_at: 0.0, second: false });
            }
        }
        // groves: discs around smelling trees, apart from each other
        let gr = c.grove_r * c.spacing;
        for g in 0..c.n_dark + c.n_fog {
            let ground = if g < c.n_dark { Ground::Dark } else { Ground::Fog((g - c.n_dark) as u8) };
            for att in 0..400 {
                let i = self.rng.rint(self.sites.len());
                if self.sites[i].kind == Kind::Mute { continue; }
                let (x, y) = (self.sites[i].x, self.sites[i].y);
                let ok = self.groves.iter().all(|&(gx, gy, _)| { let d = self.delta(x, y, gx, gy); d.0.hypot(d.1) > 2.0 * gr + 0.6 * c.spacing });
                if !ok && att < 399 { continue; }
                if !ok { break; }
                self.groves.push((x, y, ground));
                if let Ground::Fog(_) = ground { self.sites[i].kind = Kind::Sign; }
                break;
            }
        }
        for i in 0..self.sites.len() { self.sites[i].ground = self.ground_at(self.sites[i].x, self.sites[i].y); }
        // the kinds of the smelling trees, in fixed shares of the grid
        let mut free: Vec<usize> = (0..self.sites.len()).filter(|&i| self.sites[i].kind == Kind::Map).collect();
        for i in (1..free.len()).rev() { let j = self.rng.rint(i + 1); free.swap(i, j); }
        let n = free.len();
        let share = |f: f64| ((n as f64 * f).round() as usize).max(1);
        // twins first (they need two free neighbours), all in the light so that only the twin rule decides their value
        let mut twins = 0;
        for a in free.clone() {
            if twins >= share(0.06) { break; }
            if self.sites[a].kind != Kind::Map || self.sites[a].ground != Ground::Light { continue; }
            for k in 0..6 {
                let b = self.site_at(a, k as f64 * PI / 3.0, c.spacing);
                if self.sites[b].kind == Kind::Map && self.sites[b].ground == Ground::Light {
                    self.sites[a].kind = Kind::Twin(b);
                    self.sites[b].kind = Kind::Twin(a);
                    twins += 1;
                    break;
                }
            }
        }
        let mut rest: Vec<usize> = free.into_iter().filter(|&i| self.sites[i].kind == Kind::Map).collect();
        let take = |rest: &mut Vec<usize>, sites: &mut Vec<Site>, k: usize, f: &dyn Fn(usize) -> Kind| {
            for j in 0..k { if let Some(i) = rest.pop() { sites[i].kind = f(j); } }
        };
        take(&mut rest, &mut self.sites, share(0.13), &|_| Kind::Herald);
        take(&mut rest, &mut self.sites, share(0.09), &|_| Kind::Poison);
        take(&mut rest, &mut self.sites, share(0.10), &|j| Kind::Novel((j % 5) as u8));
        take(&mut rest, &mut self.sites, share(0.04), &|_| Kind::Noisy);
        for i in 0..self.sites.len() { self.fresh_odour(i); }
    }

    /// A new smell for a tree: fixed (with a small jitter) for the fixed species, a fresh draw for the others
    fn fresh_odour(&mut self, i: usize) {
        let jit = |o: [f64; 3], r: &mut Mulberry32| [o[0] + r.range(-0.03, 0.03), o[1] + r.range(-0.03, 0.03), o[2] + r.range(-0.03, 0.03)];
        self.sites[i].od = match self.sites[i].kind {
            Kind::Mute => [0.0; 3],
            Kind::Herald => jit(self.rules.herald_od, &mut self.rng),
            Kind::Poison => jit(self.rules.poison_od, &mut self.rng),
            Kind::Novel(s) => jit(self.rules.novel_od[s as usize], &mut self.rng),
            Kind::Twin(b) if b < i && self.sites[b].fruit => self.sites[b].od,
            _ => {
                // away from the fixed odours, and not on the edge of the map
                let mut o = rand_od(&mut self.rng);
                for _ in 0..200 {
                    let fixed_ok = od_dist(&o, &self.rules.poison_od) > 0.15 && od_dist(&o, &self.rules.herald_od) > 0.15
                        && self.rules.novel_od.iter().all(|f| od_dist(&o, f) > 0.15);
                    if fixed_ok && self.plane_side(&o).abs() > 0.04 { break; }
                    o = rand_od(&mut self.rng);
                }
                o
            }
        };
    }

    fn plane_side(&self, o: &[f64; 3]) -> f64 { (0..3).map(|c| (o[c] - 0.5) * self.rules.plane[c]).sum() }

    pub fn ground_at(&self, x: f64, y: f64) -> Ground {
        let r = self.cfg.grove_r * self.cfg.spacing;
        for &(gx, gy, g) in &self.groves {
            let (dx, dy) = self.delta(x, y, gx, gy);
            if dx.hypot(dy) <= r { return g; }
        }
        Ground::Light
    }

    /// Is the smell map flipped in fog grove `g` now? (redrawn every `fogPeriod` s)
    pub fn fog_flipped(&self, g: u8) -> bool {
        let ep = (self.t / self.cfg.fog_period).floor() as u32;
        fmix32(self.rules.seed ^ 0xF06_0000 ^ (g as u32).wrapping_mul(0x9E37_79B1) ^ ep.wrapping_mul(0x85EB_CA6B)) & 1 == 1
    }

    /// Energy of the visible fruit of a tree (negative = harm)
    pub fn value(&self, i: usize) -> f64 {
        let s = &self.sites[i];
        let c = &self.cfg;
        match s.kind {
            Kind::Mute | Kind::Noisy | Kind::Sign => 0.0,
            Kind::Herald => c.food,
            Kind::Poison => -c.poison_harm,
            Kind::Novel(sp) => if sp == self.rules.jackpot_sp { c.jackpot } else { -c.trap_harm },
            Kind::Twin(_) => if !s.second { c.food } else if self.rules.twin_good { 2.0 * c.food } else { -c.trap_harm },
            Kind::Map => {
                let (flip, mul) = match s.ground { Ground::Light => (false, 1.0), Ground::Dark => (true, c.dark_mul), Ground::Fog(g) => (self.fog_flipped(g), c.fog_mul) };
                if (self.plane_side(&s.od) >= 0.0) != flip { c.food * mul } else { -c.trap_harm * mul }
            }
        }
    }

    fn module(&self, i: usize) -> usize {
        match self.sites[i].kind {
            Kind::Mute => M_MUTE,
            Kind::Herald => M_HERALD,
            Kind::Poison => M_POISON,
            Kind::Novel(_) => M_NOVEL,
            Kind::Twin(_) => M_TWIN,
            Kind::Noisy | Kind::Sign => M_COST,
            Kind::Map => match self.sites[i].ground { Ground::Light => M_MAP, Ground::Dark => M_DARK, Ground::Fog(_) => M_FOG },
        }
    }

    /// What decides the next step of a trail (0 first fruit, 1 second step, 2 + j = level j) and the tree it leads to
    pub fn next_step(&self, tr: &Trail) -> (usize, usize, i32) {
        if tr.k == 0 { return (0, self.mute_sector(tr.at, self.rules.sector), 0); }
        if tr.k == 1 { return (1, self.mute_step(tr.at, self.rules.dir0), self.rules.dir0); }
        let (lv, a) = self.rules.turn(tr.k - 1);
        let d = (tr.dir + a).rem_euclid(6);
        ((2 + lv).min(N_STEP - 1), self.mute_step(tr.at, d), d)
    }

    /// Clock and regrowth
    pub fn tick(&mut self, dt: f64) {
        self.t += dt;
        for i in 0..self.sites.len() {
            if !self.sites[i].fruit && self.sites[i].kind != Kind::Mute && self.t >= self.sites[i].regrow_at {
                self.sites[i].second = false;
                self.sites[i].fruit = true;
                self.fresh_odour(i);
            }
        }
    }

    fn eaten(&mut self, i: usize) {
        self.sites[i].fruit = false;
        let t_back = self.t + self.cfg.regrow;
        self.sites[i].regrow_at = t_back;
        if let Kind::Twin(b) = self.sites[i].kind {
            // the partner becomes the second one; once both are gone they come back together with a new smell
            if self.sites[b].fruit { self.sites[b].second = true; self.sites[i].regrow_at = f64::INFINITY; }
            else { self.sites[b].regrow_at = t_back; self.sites[i].regrow_at = t_back; }
        }
    }

    pub fn sense(&self, lf: &Life, x: f64, y: f64, r: f64) -> Sense {
        let (i, d) = self.nearest(x, y);
        let touch = r + self.cfg.tree_r + 3.0;
        let mut s = Sense { light: match self.ground_at(x, y) { Ground::Light => 0.0, Ground::Dark => 1.0, Ground::Fog(_) => 0.5 }, ..Sense::default() };
        if d < touch { s.contact = Some(i); }
        let st = &self.sites[i];
        if d < touch + self.cfg.smell_lead && st.kind != Kind::Mute && st.fruit {
            s.od_site = Some(i);
            s.od = Some(if st.kind == Kind::Noisy { if lf.cur == Some(i) { lf.noisy_od } else { [0.5; 3] } } else { st.od });
        }
        if s.contact.is_some() && lf.cur == s.contact {
            if lf.tasted {
                let good = if st.kind == Kind::Mute { self.hidden_here(lf, i) } else { self.value(i) > 0.0 };
                s.tasted_good = good;
                s.tasted_bad = !good;
            }
            if let Some(v) = lf.sign_read { if v > 0 { s.tasted_good = true } else { s.tasted_bad = true } }
        }
        s
    }

    fn hidden_here(&self, lf: &Life, i: usize) -> bool { lf.trail.map(|tr| self.next_step(&tr).1 == i).unwrap_or(false) }

    /// One step of an animal at (x, y): arrival, tasting, biting, signposts, trail. Moving is up to the caller.
    pub fn interact(&mut self, lf: &mut Life, x: f64, y: f64, r: f64, mouth: bool, tongue: bool, slow: bool, dt: f64) -> Out {
        let mut o = Out { de: 0.0, da: 0.0, good: false, bad: false, hold: false, ev: Event::None, site: None, trail_start: false };
        if let Some(tr) = lf.trail { if self.t > tr.deadline { lf.trail = None; } }
        let (ni, nd) = self.nearest(x, y);
        let here = if nd < r + self.cfg.tree_r + 3.0 { Some(ni) } else { None };
        if here != lf.cur {
            lf.cur = here;
            lf.arr_t = self.t;
            lf.acted = false;
            lf.tasted = false;
            lf.dwell = 0.0;
            lf.sign_read = None;
            if here.map(|i| self.sites[i].kind == Kind::Noisy).unwrap_or(false) { lf.noisy_od = rand_od(&mut self.rng); }
        }
        if mouth {
            let c = self.cfg.mouth_cost * dt;
            o.de -= c;
            lf.m.by_mod[M_COST] -= c;
        }
        o.hold = lf.busy_until > self.t + 1e-9;
        if let Some(i) = here {
            o.site = Some(i);
            match self.sites[i].kind {
                Kind::Sign => {
                    if slow { lf.dwell += dt; }
                    if lf.sign_read.is_none() && lf.dwell >= self.cfg.sign_dwell {
                        if let Ground::Fog(g) = self.sites[i].ground {
                            let v = if self.fog_flipped(g) != self.rules.sign_flip { -1 } else { 1 };
                            lf.sign_read = Some(v);
                            o.ev = Event::Sign(v);
                        }
                    }
                }
                Kind::Noisy => {}
                Kind::Mute => {
                    let hidden = self.hidden_here(lf, i);
                    if !o.hold && !lf.acted && tongue && !lf.tasted {
                        lf.tasted = true;
                        lf.busy_until = self.t + self.cfg.taste_time;
                        o.hold = true;
                        lf.m.tastes += 1;
                        let c = self.cfg.taste_cost + if hidden { 0.0 } else { self.cfg.taste_frac * self.cfg.mute_harm };
                        o.de -= c;
                        lf.m.by_mod[M_COST] -= c;
                        o.ev = if hidden { Event::TasteGood } else { Event::TasteEmpty };
                        o.da = if hidden { 0.5 } else { -1.0 };
                        o.good = hidden;
                        o.bad = !hidden;
                        if !hidden { self.trail_miss(lf); }
                    } else if !o.hold && !lf.acted && mouth && (lf.tasted || self.t - lf.arr_t <= self.cfg.catch_window + 1e-9) {
                        lf.acted = true;
                        if hidden {
                            let tr = lf.trail.unwrap();
                            let (kind, _, dir) = self.next_step(&tr);
                            let k = tr.k + 1;
                            let e = self.cfg.trail_base + self.cfg.trail_gain * k as f64;
                            o.de += e;
                            o.da += e / 25.0;
                            o.good = true;
                            o.ev = Event::Hidden;
                            lf.m.by_mod[M_TRAIL] += e;
                            lf.m.tries[kind] += 1;
                            lf.m.hits[kind] += 1;
                            lf.m.best_run = lf.m.best_run.max(k);
                            lf.trail = Some(Trail { at: i, k, dir, deadline: self.t + self.cfg.trail_window });
                        } else {
                            let e = self.cfg.mute_harm;
                            o.de -= e;
                            o.da -= e / 25.0;
                            o.bad = true;
                            o.ev = Event::Bitter;
                            lf.m.by_mod[M_MUTE] -= e;
                            lf.m.mute_wrong += 1;
                            self.trail_miss(lf);
                        }
                    }
                }
                _ if self.sites[i].fruit && !lf.acted && !o.hold => {
                    let v = self.value(i);
                    let md = self.module(i);
                    if tongue && !lf.tasted {
                        lf.tasted = true;
                        lf.busy_until = self.t + self.cfg.taste_time;
                        o.hold = true;
                        lf.m.tastes += 1;
                        let c = self.cfg.taste_cost + if v < 0.0 { -v * self.cfg.taste_frac } else { 0.0 };
                        o.de -= c;
                        lf.m.by_mod[M_COST] -= c;
                        o.ev = if v > 0.0 { Event::TasteGood } else { Event::TasteBad };
                        o.da = v / 25.0;
                        o.good = v > 0.0;
                        o.bad = v < 0.0;
                    } else if mouth && self.t - lf.arr_t >= self.cfg.bite_delay - 1e-9 {
                        lf.acted = true;
                        o.de += v;
                        o.da += v / 25.0;
                        lf.m.by_mod[md] += v;
                        let (kind, second) = (self.sites[i].kind, self.sites[i].second);
                        self.eaten(i);
                        if v > 0.0 {
                            o.good = true;
                            o.ev = Event::Food;
                            lf.m.meals += 1;
                            lf.food_meals += 1;
                        } else {
                            o.bad = true;
                            o.ev = Event::Trap;
                            lf.m.traps += 1;
                        }
                        let starts = match self.rules.herald {
                            Herald::Species => kind == Kind::Herald,
                            Herald::Twin => matches!(kind, Kind::Twin(_)) && second,
                            Herald::Count(n) => v > 0.0 && lf.food_meals % n == 0,
                        };
                        if starts {
                            lf.trail = Some(Trail { at: i, k: 0, dir: 0, deadline: self.t + self.cfg.trail_window });
                            lf.m.trails += 1;
                            o.trail_start = true;
                        }
                    }
                }
                _ => {}
            }
        }
        lf.m.energy += o.de;
        o
    }

    /// A wrong mute tree ends the trail
    fn trail_miss(&self, lf: &mut Life) {
        if let Some(tr) = lf.trail { lf.m.tries[self.next_step(&tr).0] += 1; }
        lf.trail = None;
    }
}

/// The world as the simulator holds it: the orchard, and for each animal its life and (scripted animals) its controller
#[derive(Clone, Debug)]
pub struct Ow2State {
    pub w: Ow2World,
    pub lives: HashMap<u64, Life>,
    pub bots: HashMap<u64, Bot>,
}

impl Ow2State {
    pub fn new(seed: u32, cfg: &Ow2Cfg) -> Self { Self { w: Ow2World::new(seed, cfg), lives: HashMap::new(), bots: HashMap::new() } }
}

/// What a grown animal's whiskers and nose bring: whisker lengths to the first hit, and what each whisker feels
/// (0 nothing or a mute or bare tree, 1 a tree with visible fruit)
pub struct Felt { pub w_hit: [f64; 4], pub w_f: [u8; 4] }

impl Ow2World {
    /// Fills the sensory inputs of a grown animal at (x, y, ang). The numbers of the inputs are those of the other worlds:
    /// 2 contact, 6-9 whisker touch, 10-13 whisker feels fruit, 23-25 and the odour bands smell of the tree at hand,
    /// 28 light (0), fog (0.5) or dark (1), 29 / 30 smell at the left / right nostril, 33 / 34 taste good / bad.
    /// Nothing here tells a mute tree with a hidden fruit from one without.
    #[allow(clippy::too_many_arguments)]
    pub fn brain_inputs(&self, lf: &Life, x: f64, y: f64, ang: f64, r: f64, w_ang: &[f64; 4], w_len: &[f64; 4], band_width: f64,
        band_scale: &dyn Fn(&[f64; 3]) -> f64, inp: &mut [f64; NIN]) -> Felt {
        let mut out = Felt { w_hit: [0.0; 4], w_f: [0; 4] };
        for i in 0..4 { out.w_hit[i] = r + w_len[i]; }
        let u: Vec<(f64, f64)> = w_ang.iter().map(|a| ((ang + a).cos(), (ang + a).sin())).collect();
        let max_l = w_len.iter().cloned().fold(0.0, f64::max);
        let (lam, tr) = (self.cfg.smell_lambda, self.cfg.tree_r);
        let cut = 3.0 * lam + 1.5 * r;
        let nose = |a: f64| ((ang + a).cos() * r * 1.5, (ang + a).sin() * r * 1.5);
        let ((lx, ly), (rx, ry)) = (nose(-0.7), nose(0.7));
        let (mut sl, mut sr) = (0.0, 0.0);
        let far = cut.max(r + max_l + tr);
        for s in &self.sites {
            let (dx, dy) = self.delta(x, y, s.x, s.y);
            if dx.abs() > far || dy.abs() > far { continue; }
            let d2 = dx * dx + dy * dy;
            let fruit = s.kind != Kind::Mute && s.fruit;
            if fruit && d2 < cut * cut {
                sl += (-(dx - lx).hypot(dy - ly) / lam).exp();
                sr += (-(dx - rx).hypot(dy - ry) / lam).exp();
            }
            for i in 0..4 {
                let tt = dx * u[i].0 + dy * u[i].1;
                let c2 = d2 - tt * tt;
                if c2 > tr * tr { continue; }
                let h = (tr * tr - c2).sqrt();
                if tt + h < 0.0 { continue; }
                let th = (tt - h).max(0.0);
                if th > r + w_len[i] { continue; }
                let sv = 1.0 - (th - r).max(0.0) / w_len[i];
                if sv > inp[6 + i] { inp[6 + i] = sv; out.w_hit[i] = th.max(r); }
                if fruit && sv > inp[10 + i] { inp[10 + i] = sv; out.w_f[i] = 1; }
            }
        }
        inp[29] = 1.0 - (-sl).exp();
        inp[30] = 1.0 - (-sr).exp();
        let s = self.sense(lf, x, y, r);
        inp[2] = if s.contact.is_some() { 1.0 } else { 0.0 };
        inp[28] = s.light;
        if s.tasted_good { inp[TASTE0] = 1.0; }
        if s.tasted_bad { inp[TASTE0 + 1] = 1.0; }
        if let Some(od) = s.od {
            let k = band_scale(&od);
            for c in 0..3 {
                inp[23 + c] = od[c];
                for b in 0..5 {
                    let z = ((od[c] * k).clamp(0.0, 1.0) - 0.25 * b as f64) / band_width.max(1e-3);
                    inp[BAND0 + 5 * c + b] = (-0.5 * z * z).exp();
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Scripted animals
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BotKind {
    /// never opens the mouth
    Shut,
    /// mouth always open
    Open,
    /// eats every tree that smells (no memory)
    Eat,
    /// tastes every tree that smells, eats it if good (no memory)
    TasteAll,
    /// eats every tree that smells on one kind of ground only: 0 light, 1 dark, 2 fog (no memory)
    EatOn(u8),
    /// told all rules up to this depth (1 map, 2 dark, 3 fog, 4 first hidden fruit, 5 trail with the base turn, 5 + j = level j)
    Know(usize),
    /// starts with nothing; learns the map, the groves and the events; remembers what worked at each trail step
    Rote,
    /// the same, but infers the nested turn rule from the steps it has seen
    Model,
}

impl BotKind {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "shut" => Self::Shut, "open" => Self::Open, "eat" => Self::Eat, "taste" => Self::TasteAll, "eatlight" => Self::EatOn(0), "eatdark" => Self::EatOn(1), "eatfog" => Self::EatOn(2), "rote" => Self::Rote, "model" => Self::Model,
            _ => Self::Know(s.strip_prefix("know")?.parse().ok()?),
        })
    }
    fn learns(self) -> bool { matches!(self, Self::Rote | Self::Model) }
}

/// Values learned from meals and tastes: fixed species as prototypes; the map as a plane, or (Rote) as remembered examples
#[derive(Clone, Debug, Default)]
struct Values {
    proto: Vec<([f64; 3], f64, f64)>,
    w: [f64; 4],
    mem: Vec<([f64; 3], usize, f64)>,
    /// log odds that the map is flipped, by ground: 0 dark, 1 fog with sign +, 2 fog with sign -
    flip: [f64; 3],
    repeat: [f64; 2],
}

fn sig(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }

impl Values {
    fn proto_of(&self, od: &[f64; 3]) -> Option<usize> { self.proto.iter().position(|p| od_dist(&p.0, od) < 0.07 && p.1 + p.2 >= 2.0) }
    fn plane_p(&self, od: &[f64; 3]) -> f64 { sig(self.w[0] * (od[0] - 0.5) + self.w[1] * (od[1] - 0.5) + self.w[2] * (od[2] - 0.5) + self.w[3]) }
    /// chance that a tree of this smell on this ground (0 light, 1 dark, 2 / 3 fog by sign, 4 fog unread) is food
    fn p(&self, od: &[f64; 3], g: usize, rote: bool) -> f64 {
        if let Some(i) = self.proto_of(od) { let q = &self.proto[i]; return (q.1 + 0.2) / (q.1 + q.2 + 0.4); }
        if g == 4 { return 0.5; }
        if rote {
            let (mut a, mut b) = (0.25, 0.25);
            for (o, gg, y) in &self.mem { if *gg == g { let k = (-od_dist(o, od).powi(2) / 0.045).exp(); if *y > 0.0 { a += k } else { b += k } } }
            return a / (a + b);
        }
        let q = self.plane_p(od);
        if g == 0 { return q; }
        let f = sig(self.flip[g - 1]);
        q * (1.0 - f) + (1.0 - q) * f
    }
    fn seen(&self, g: usize) -> f64 { self.mem.iter().filter(|m| m.1 == g).count() as f64 }
    fn learn(&mut self, od: &[f64; 3], g: usize, good: bool) {
        if let Some(q) = self.proto.iter_mut().find(|q| od_dist(&q.0, od) < 0.07) { if good { q.1 += 1.0 } else { q.2 += 1.0 } }
        else { self.proto.push((*od, if good { 1.0 } else { 0.0 }, if good { 0.0 } else { 1.0 })); }
        if self.proto_of(od).is_some() || g == 4 { return; }
        if g > 0 {
            let q = self.plane_p(od).clamp(0.05, 0.95);
            self.flip[g - 1] = (self.flip[g - 1] + if good { ((1.0 - q) / q).ln() } else { (q / (1.0 - q)).ln() }).clamp(-8.0, 8.0);
        }
        self.mem.push((*od, g, if good { 1.0 } else { -1.0 }));
        // the plane: a few passes of logistic regression over everything seen, each ground with its believed sign
        for _ in 0..12 {
            for (o, gg, y) in &self.mem {
                let s = if *gg == 0 { 1.0 } else { 1.0 - 2.0 * sig(self.flip[*gg - 1]) };
                if s.abs() < 0.6 || self.proto.iter().any(|p| p.1 + p.2 >= 2.0 && od_dist(&p.0, o) < 0.07) { continue; }
                let x = [o[0] - 0.5, o[1] - 0.5, o[2] - 0.5, 0.0];
                let z: f64 = (0..3).map(|c| self.w[c] * x[c]).sum::<f64>() + self.w[3];
                let e = (if y * s > 0.0 { 1.0 } else { 0.0 }) - sig(z);
                for c in 0..3 { self.w[c] += 1.5 * e * x[c] - 0.002 * self.w[c]; }
                self.w[3] += 0.05 * e - 0.01 * self.w[3];
            }
        }
    }
}

/// What a trail step has shown so far: the turn that worked, and those that did not (bit mask)
#[derive(Clone, Copy, Debug, Default)]
struct Seen { ok: Option<i32>, no: u8 }

/// Chance of each value at index `i` (1-based) of a nested sequence, given what is known of its elements.
/// The sequence u has u_i = a for i not a multiple of n, and u_(n i) = v_i, itself nested, with another first value.
/// Returns (evidence of the data, evidence times P(u_i = each of the 5 turns)).
fn nested(known: &[(u32, Seen)], i: u32, not: Option<usize>, depth: usize) -> (f64, [f64; 5]) {
    let mut z = 0.0;
    let mut out = [0.0; 5];
    let fits = |s: &Seen, a: usize| match s.ok { Some(t) => TURNS[a] == t, None => s.no & (1 << a) == 0 };
    for a in 0..5 {
        if Some(a) == not { continue; }
        for n in 2..5u32 {
            if !known.iter().filter(|(k, _)| k % n != 0).all(|(_, s)| fits(s, a)) { continue; }
            let sub: Vec<(u32, Seen)> = known.iter().filter(|(k, _)| k % n == 0).map(|&(k, s)| (k / n, s)).collect();
            let deeper = i % n == 0;
            if sub.is_empty() && !deeper { z += 1.0; out[a] += 1.0; continue; }
            if depth >= 9 { z += 1.0; continue; }
            // deeper levels are asked only where the data or the question reach them
            let (z2, o2) = nested(&sub, if deeper { i / n } else { 1 }, Some(a), depth + 1);
            z += z2;
            if deeper { for (x, y) in out.iter_mut().zip(o2) { *x += y; } } else { out[a] += z2; }
        }
    }
    let norm = if not.is_some() { 12.0 } else { 15.0 };
    for x in out.iter_mut() { *x /= norm; }
    (z / norm, out)
}

/// What starts trails: hypotheses that a scripted learner rules out one by one
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cause { Proto(usize), Second, Every(u32) }

#[derive(Clone, Debug)]
pub struct Bot {
    pub kind: BotKind,
    rng: Mulberry32,
    /// time of the last visit of each tree
    seen_t: Vec<f64>,
    goal: Option<usize>,
    vals: Values,
    /// sign read in each fog grove, and the fog period it belongs to
    signs: Vec<Option<(i8, i64)>>,
    fog_flip: [f64; 2],
    dead: Vec<(Cause, i32)>,
    sure: Option<(Cause, i32)>,
    dir0: Seen,
    turns: Vec<Seen>,
    /// the trail as the animal believes it: tree, steps done, direction, and the step it tries now
    run: Option<(usize, u32, i32)>,
    trying: Option<(usize, i32, f64)>,
    causes_now: Vec<Cause>,
    last_od: Option<([f64; 3], f64)>,
    meals: u32,
    cur_od: Option<([f64; 3], usize)>,
    /// `Know` animals above depth 3 follow the true rule up to their depth
    pub belief: f64,
}

impl Bot {
    pub fn new(kind: BotKind, seed: u32, n_sites: usize, n_fog: usize) -> Self {
        Self {
            kind, rng: Mulberry32::new(fmix32(seed ^ 0xB07_0001)), seen_t: vec![-1e9; n_sites], goal: None, vals: Values::default(),
            signs: vec![None; n_fog.max(1)], fog_flip: [0.0; 2], dead: Vec::new(), sure: None, dir0: Seen::default(), turns: Vec::new(),
            run: None, trying: None, causes_now: Vec::new(), last_od: None, meals: 0, cur_od: None, belief: 0.0,
        }
    }

    fn period(w: &Ow2World) -> i64 { (w.t / w.cfg.fog_period).floor() as i64 }

    /// ground code for the value memory: 0 light, 1 dark, 2 fog with sign +, 3 fog with sign -, 4 fog, sign not read
    fn ground(&self, w: &Ow2World, i: usize) -> usize {
        match w.sites[i].ground {
            Ground::Light => 0,
            Ground::Dark => 1,
            Ground::Fog(g) => match self.signs[g as usize] { Some((v, p)) if p == Self::period(w) => if v > 0 { 2 } else { 3 }, _ => 4 },
        }
    }

    /// Mouth and tongue at a smelling tree
    fn choose(&self, w: &Ow2World, lf: &Life, i: usize, od: &[f64; 3], s: &Sense) -> (bool, bool) {
        let st = &w.sites[i];
        match self.kind {
            BotKind::Shut => (false, false),
            BotKind::Open => (true, false),
            BotKind::Eat => (true, false),
            BotKind::EatOn(g) => (match st.ground { Ground::Light => 0, Ground::Dark => 1, Ground::Fog(_) => 2 } == g, false),
            BotKind::TasteAll => if lf.tasted && lf.cur == Some(i) { (s.tasted_good, false) } else { (false, true) },
            BotKind::Know(d) => {
                let v = w.value(i);
                let known = match (st.kind, st.ground) {
                    (Kind::Map, Ground::Light) => d >= 1,
                    (Kind::Map, Ground::Dark) => d >= 2,
                    (Kind::Map, Ground::Fog(_)) => d >= 3 && self.ground(w, i) != 4,
                    _ => d >= 1,
                };
                (known && v > 0.0, false)
            }
            BotKind::Rote | BotKind::Model => {
                if lf.cur == Some(i) && lf.tasted { return (s.tasted_good, false); }
                let c = &w.cfg;
                let g = self.ground(w, i);
                let repeat = self.last_od.map(|(o, t)| od_dist(&o, od) < 0.005 && w.t - t < 60.0).unwrap_or(false);
                let (p, n) = if repeat {
                    ((self.vals.repeat[0] + 0.5) / (self.vals.repeat[0] + self.vals.repeat[1] + 1.0), self.vals.repeat[0] + self.vals.repeat[1])
                } else { (self.vals.p(od, g, self.kind == BotKind::Rote), self.vals.seen(g)) };
                let mul = match g { 0 => 1.0, 1 => c.dark_mul, _ => c.fog_mul };
                let (f, h) = (c.food * mul, c.trap_harm * mul);
                let eat = p * f - (1.0 - p) * h;
                let info = if g == 4 { 0.0 } else { 90.0 * 4.0 * p * (1.0 - p) * (1.0 - n / 14.0).max(0.0) };
                let taste = -c.taste_cost - (1.0 - p) * c.taste_frac * h + p * f - 12.0 + info;
                if eat > 0.0 && eat >= taste { (true, false) } else if taste > 0.0 { (false, true) } else { (false, false) }
            }
        }
    }

    /// Chance of each next step at this point of a trail, as the animal sees it: (direction, probability)
    fn guess(&self, k: u32, dir: i32) -> (i32, f64) {
        let pick = |p: &[f64]| -> (usize, f64) {
            let s: f64 = p.iter().sum();
            let mut b = (0, -1.0);
            for (i, &x) in p.iter().enumerate() { if x > b.1 { b = (i, x); } }
            (b.0, if s > 0.0 { b.1 / s } else { 0.0 })
        };
        if k == 1 {
            if let Some(d) = self.dir0.ok { return (d, 1.0); }
            let p: Vec<f64> = (0..6).map(|d| if self.dir0.no & (1 << d) == 0 { 1.0 } else { 0.0 }).collect();
            let (i, q) = pick(&p);
            return (i as i32, q);
        }
        let m = k - 1;
        let sn = self.turns.get(m as usize - 1).copied().unwrap_or_default();
        if let Some(a) = sn.ok { return ((dir + a).rem_euclid(6), 1.0); }
        let p: Vec<f64> = if self.kind == BotKind::Model {
            let known: Vec<(u32, Seen)> = self.turns.iter().enumerate().filter(|(_, s)| s.ok.is_some() || s.no != 0).map(|(i, &s)| (i as u32 + 1, s)).collect();
            nested(&known, m, None, 0).1.to_vec()
        } else { (0..5).map(|a| if sn.no & (1 << a) == 0 { 1.0 } else { 0.0 }).collect() };
        let (a, q) = pick(&p);
        ((dir + TURNS[a]).rem_euclid(6), q)
    }

    /// The hidden-fruit tree the animal wants to try now, if any
    fn plan_step(&mut self, w: &Ow2World, lf: &Life) -> Option<(usize, i32)> {
        if let BotKind::Know(d) = self.kind {
            let tr = lf.trail?;
            let (kind, site, dir) = w.next_step(&tr);
            // depth 4 knows the first fruit, 5 the second step and the base turn, 5 + j level j
            let need = match kind { 0 => 4, 1 | 2 => 5, j => 3 + j };
            return if d >= need { Some((site, dir)) } else { None };
        }
        let (at, k, dir) = self.run?;
        if k == 0 {
            // which sector? the one with most of the belief that is left
            let mut best = (0, 0.0);
            let mut tot = 0.0;
            for s in 0..3 {
                let q: f64 = self.causes_now.iter().filter(|c| !self.dead.contains(&(**c, s))).map(|c| self.prior(c)).sum();
                tot += q;
                if q > best.1 { best = (s, q); }
            }
            let sure = self.sure;
            if let Some((c, s)) = sure { return if self.causes_now.contains(&c) { Some((w.mute_sector(at, s), s)) } else { None }; }
            let all: f64 = self.alive_mass();
            self.belief = if all > 0.0 { best.1 / all } else { 0.0 };
            return if tot > 0.0 && self.belief > 0.03 { Some((w.mute_sector(at, best.0), best.0)) } else { None };
        }
        let (d, q) = self.guess(k, dir);
        self.belief = q;
        if q <= 0.0 { return None; }
        Some((w.mute_step(at, d), d))
    }

    fn prior(&self, c: &Cause) -> f64 {
        match c { Cause::Proto(_) => 1.0 / 3.0 / (self.vals.proto.iter().filter(|p| p.1 >= 2.0).count().max(1) as f64), Cause::Second => 1.0 / 3.0, Cause::Every(_) => 1.0 / 9.0 }
    }
    fn alive_mass(&self) -> f64 {
        let mut z = 0.0;
        let mut add = |c: Cause| for s in 0..3 { if !self.dead.contains(&(c, s)) { z += self.prior(&c); } };
        for (i, p) in self.vals.proto.iter().enumerate() { if p.1 >= 2.0 { add(Cause::Proto(i)); } }
        add(Cause::Second);
        for n in 2..5 { add(Cause::Every(n)); }
        z
    }

    /// Next tree to visit while foraging: the nearest one with fruit not visited lately, ahead rather than behind
    fn next_tree(&mut self, w: &Ow2World, x: f64, y: f64, ang: f64) -> usize {
        // an animal that knows fog groves need a sign reads it before it eats there
        let mut best = (0usize, f64::INFINITY);
        for (i, s) in w.sites.iter().enumerate() {
            if s.kind == Kind::Mute || s.kind == Kind::Sign || !s.fruit || w.t - self.seen_t[i] < 45.0 { continue; }
            let (dx, dy) = w.delta(x, y, s.x, s.y);
            let d = dx.hypot(dy);
            if d < 30.0 { continue; }
            let turn = wrap_angle(dy.atan2(dx) - ang).abs();
            let c = d + 22.0 * turn + 12.0 * self.rng.next_f64();
            if c < best.1 { best = (i, c); }
        }
        let i = best.0;
        let reads = matches!(self.kind, BotKind::Know(d) if d >= 3) || self.kind.learns();
        if let (true, Ground::Fog(g)) = (reads, w.sites[i].ground) {
            if self.ground(w, i) == 4 && (w.t / w.cfg.fog_period).fract() < 0.75 {
                if let Some(j) = w.sites.iter().position(|s| s.kind == Kind::Sign && s.ground == Ground::Fog(g)) { return j; }
            }
        }
        i
    }

    /// Motor command (forward 0-1, turn -1 to 1, mouth, tongue) from what the animal senses
    pub fn act(&mut self, w: &Ow2World, lf: &Life, x: f64, y: f64, ang: f64, r: f64) -> (f64, f64, bool, bool) {
        let s = w.sense(lf, x, y, r);
        if let Some(i) = s.contact { self.seen_t[i] = w.t; }
        let (mut mouth, mut tongue) = (self.kind == BotKind::Open, false);
        let mut fwd = 1.0;
        let hidden = self.plan_step(w, lf);
        if let (Some(i), Some(od)) = (s.od_site, s.od) {
            // on the way along a trail the smelling trees are left alone
            if hidden.is_none() {
                let (m, t) = self.choose(w, lf, i, &od, &s);
                mouth |= m;
                tongue |= t && s.contact == Some(i);
                self.cur_od = Some((od, i));
            }
        }
        if s.contact.map(|i| w.sites[i].kind == Kind::Sign && self.goal == Some(i)).unwrap_or(false) && lf.sign_read.is_none() { fwd = 0.0; }
        let target = match hidden {
            Some((site, d)) => {
                self.trying = Some((site, d, w.t));
                let (dx, dy) = w.delta(x, y, w.sites[site].x, w.sites[site].y);
                if dx.hypot(dy) < r + w.cfg.tree_r + 9.0 { mouth = true; }
                self.goal = None;
                site
            }
            None => {
                self.trying = None;
                let redo = match self.goal {
                    None => true,
                    Some(g) => {
                        let (dx, dy) = w.delta(x, y, w.sites[g].x, w.sites[g].y);
                        let sign = w.sites[g].kind == Kind::Sign;
                        let done = if sign { lf.sign_read.is_some() && lf.cur == Some(g) } else { dx.hypot(dy) < 6.0 || (!w.sites[g].fruit && lf.cur != Some(g)) || (lf.cur == Some(g) && lf.acted) };
                        done
                    }
                };
                if redo { self.goal = Some(self.next_tree(w, x, y, ang)); }
                self.goal.unwrap()
            }
        };
        let (dx, dy) = w.delta(x, y, w.sites[target].x, w.sites[target].y);
        let e = wrap_angle(dy.atan2(dx) - ang);
        let turn = (e * 6.0).clamp(-1.0, 1.0);
        if e.abs() > 0.9 { fwd = f64::min(fwd, 0.15); }
        (fwd, turn, mouth, tongue)
    }

    /// Learn from what happened
    pub fn learn(&mut self, w: &Ow2World, lf: &Life, o: &Out) {
        if let (Event::Sign(v), Some(i)) = (o.ev, o.site) {
            if let Ground::Fog(g) = w.sites[i].ground { self.signs[g as usize] = Some((v, Self::period(w))); }
        }
        if !self.kind.learns() { return; }
        let good = matches!(o.ev, Event::Food | Event::TasteGood);
        if let (Event::Food | Event::Trap | Event::TasteGood | Event::TasteBad, Some(i)) = (o.ev, o.site) {
            if w.sites[i].kind != Kind::Mute {
                let od = self.cur_od.filter(|c| c.1 == i).map(|c| c.0).unwrap_or(w.sites[i].od);
                let g = self.ground(w, i);
                let repeat = self.last_od.map(|(p, t)| od_dist(&p, &od) < 0.005 && w.t - t < 60.0).unwrap_or(false);
                let first = !lf.tasted || matches!(o.ev, Event::TasteGood | Event::TasteBad);
                if first { if repeat { self.vals.repeat[if good { 0 } else { 1 }] += 1.0; } else { self.vals.learn(&od, g, good); } }
                if matches!(o.ev, Event::Food | Event::Trap) {
                    if o.ev == Event::Food { self.meals += 1; }
                    let mut cs = Vec::new();
                    if let Some(p) = self.vals.proto_of(&od) { if !repeat { cs.push(Cause::Proto(p)); } }
                    if repeat { cs.push(Cause::Second); }
                    if o.ev == Event::Food { for n in 2..5 { if self.meals % n == 0 { cs.push(Cause::Every(n)); } } }
                    self.causes_now = cs;
                    self.last_od = Some((od, w.t));
                    self.run = if self.causes_now.is_empty() { None } else { Some((i, 0, 0)) };
                }
            }
        }
        if let (Some((at, k, dir)), Some((site, d, _))) = (self.run, self.trying) {
            let hit = o.ev == Event::Hidden && o.site == Some(site);
            let miss = matches!(o.ev, Event::Bitter | Event::TasteEmpty);
            if hit || miss {
                if k == 0 {
                    let now = self.causes_now.clone();
                    if hit {
                        // whatever was not at work now is ruled out, and so is every other sector
                        let mut all: Vec<Cause> = (0..self.vals.proto.len()).map(Cause::Proto).collect();
                        all.push(Cause::Second);
                        all.extend((2..5).map(Cause::Every));
                        for c in all { for s in 0..3 { if (s != d || !now.contains(&c)) && !self.dead.contains(&(c, s)) { self.dead.push((c, s)); } } }
                        let left: Vec<Cause> = now.iter().copied().filter(|c| !self.dead.contains(&(*c, d))).collect();
                        if left.len() == 1 { self.sure = Some((left[0], d)); }
                    } else { for c in now { if self.sure != Some((c, d)) { self.dead.push((c, d)); } } }
                } else if k == 1 {
                    if hit { self.dir0.ok = Some(d); } else if self.dir0.ok.is_none() { self.dir0.no |= 1 << d; }
                } else {
                    let m = (k - 1) as usize;
                    if self.turns.len() < m { self.turns.resize(m, Seen::default()); }
                    let a = TURNS.iter().position(|&t| (dir + t).rem_euclid(6) == d).unwrap_or(0);
                    if hit { self.turns[m - 1].ok = Some(TURNS[a]); } else if self.turns[m - 1].ok.is_none() { self.turns[m - 1].no |= 1 << a; }
                }
                self.run = if hit { Some((site, k + 1, if k == 0 { 0 } else { d })) } else { None };
                self.trying = None;
                let _ = at;
            }
        }
        // the hidden fruit has gone: too late
        if let Some((_, _, t0)) = self.trying { if w.t - t0 > w.cfg.trail_window * 2.0 { self.run = None; self.trying = None; } }
        if self.run.is_some() && lf.trail.is_none() && self.run.unwrap().1 > 0 { self.run = None; self.trying = None; }
    }

    /// The nested rule as the animal understands it now, for display: number of trail steps it is sure of
    pub fn steps_known(&self) -> usize { self.turns.iter().filter(|s| s.ok.is_some()).count() + self.dir0.ok.is_some() as usize + self.sure.is_some() as usize }
}

/// A body for scripted animals and for a person at the keyboard: the same speed and turning rate as the grown animals
#[derive(Clone, Debug)]
pub struct Walker { pub x: f64, pub y: f64, pub ang: f64, pub r: f64, pub speed: f64, pub turn_rate: f64, pub life: Life }

impl Walker {
    pub fn new(w: &Ow2World, seed: u32) -> Self {
        let mut r = Mulberry32::new(fmix32(seed ^ 0x57A6_7000));
        Self { x: r.range(0.0, w.w), y: r.range(0.0, w.h), ang: r.range(-PI, PI), r: 8.0, speed: 70.0, turn_rate: 3.5, life: Life::default() }
    }
    pub fn step(&mut self, w: &mut Ow2World, fwd: f64, turn: f64, mouth: bool, tongue: bool, dt: f64) -> Out {
        let hold = self.life.busy_until > w.t + 1e-9;
        let f = if hold { 0.0 } else { fwd.clamp(0.0, 1.0) };
        self.ang = wrap_angle(self.ang + turn.clamp(-1.0, 1.0) * self.turn_rate * dt);
        self.x = (self.x + self.ang.cos() * f * self.speed * dt).rem_euclid(w.w);
        self.y = (self.y + self.ang.sin() * f * self.speed * dt).rem_euclid(w.h);
        w.interact(&mut self.life, self.x, self.y, self.r, mouth, tongue, f < 0.2, dt)
    }
}

/// One whole life of a scripted animal; the metrics, and the energy gained in each of `bins` equal parts of the life
pub fn run_bot(kind: BotKind, seed: u32, cfg: &Ow2Cfg, seconds: f64, bins: usize) -> (Metrics, Vec<f64>) {
    let dt = crate::params::DT;
    let mut w = Ow2World::new(seed, cfg);
    let mut a = Walker::new(&w, seed);
    let mut b = Bot::new(kind, seed, w.sites.len(), cfg.n_fog);
    let n = (seconds / dt).round() as usize;
    let mut parts = vec![0.0; bins.max(1)];
    for s in 0..n {
        w.tick(dt);
        let (f, tu, m, t) = b.act(&w, &a.life, a.x, a.y, a.ang, a.r);
        let o = a.step(&mut w, f, tu, m, t, dt);
        b.learn(&w, &a.life, &o);
        let k = s * parts.len() / n;
        parts[k] += o.de;
    }
    (a.life.m, parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_is_a_torus_with_one_mute_site_in_three() {
        let w = Ow2World::new(1, &Ow2Cfg::default());
        let mutes = w.sites.iter().filter(|s| s.kind == Kind::Mute).count();
        assert_eq!(mutes * 3, w.sites.len());
        for (i, s) in w.sites.iter().enumerate() {
            assert_eq!(w.nearest(s.x, s.y).0, i);
            let around: Vec<usize> = (0..6).map(|k| w.site_at(i, k as f64 * PI / 3.0, w.cfg.spacing)).collect();
            let m = around.iter().filter(|&&j| w.sites[j].kind == Kind::Mute).count();
            if s.kind == Kind::Mute {
                assert_eq!(m, 0, "a mute tree has only smelling neighbours");
                for d in 0..6 { let j = w.mute_step(i, d); assert!(j != i && w.sites[j].kind == Kind::Mute); assert_eq!(w.mute_step(j, d + 3), i, "steps can be undone"); }
            } else {
                assert_eq!(m, 3, "a smelling tree has three mute neighbours");
                let mut t: Vec<usize> = (0..3).map(|q| w.mute_sector(i, q)).collect();
                t.sort(); t.dedup();
                assert_eq!(t.len(), 3, "each sector has its own mute tree");
            }
        }
    }

    #[test]
    fn same_seed_same_life_and_rules_change_with_the_seed() {
        let c = Ow2Cfg::default();
        let (a, _) = run_bot(BotKind::Model, 5, &c, 120.0, 1);
        let (b, _) = run_bot(BotKind::Model, 5, &c, 120.0, 1);
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        let kinds: std::collections::HashSet<String> = (0..60).map(|s| { let r = Rules::draw(s, 0); format!("{:?}/{}/{}/{:?}", r.herald, r.sector, r.dir0, r.level(1)) }).collect();
        assert!(kinds.len() > 50, "rules must differ between lives ({} of 60)", kinds.len());
    }

    #[test]
    fn turn_rule_is_nested_and_has_no_last_level() {
        for seed in 0..40 {
            let r = Rules::draw(seed, 0);
            let mut nn = 1u64;
            for j in 0..9 {
                let (n, a) = r.level(j);
                nn *= n as u64;
                if j > 0 { assert_ne!(a, r.level(j - 1).1, "a level must differ from the one below"); assert!((2..=4).contains(&n)); }
                if nn > 4_000_000 { break; }
                assert!(r.turn(nn as u32).0 >= j, "turn {nn} is decided by level {j} or deeper");
                if j > 0 { let below = nn / n as u64; assert_eq!(r.turn(below as u32).0, j - 1); }
            }
        }
        let cut = Rules::draw(3, 2);
        assert!((1..5000).all(|m| cut.turn(m).0 <= 2));
    }

    #[test]
    fn nested_inference_recovers_the_rule_from_a_few_steps() {
        // after seeing the first 40 turns, the inferred rule predicts most of the next 40, which a table cannot
        let (mut ok, mut n) = (0, 0);
        for seed in 0..30 {
            let r = Rules::draw(1000 + seed, 0);
            let mut b = Bot::new(BotKind::Model, 1, 10, 1);
            b.turns = (1..=40).map(|m| Seen { ok: Some(r.turn(m).1), no: 0 }).collect();
            for m in 41..=80u32 {
                let (d, _) = b.guess(m + 1, 0);
                n += 1;
                if d == r.turn(m).1.rem_euclid(6) { ok += 1; }
            }
        }
        assert!(ok as f64 / n as f64 > 0.9, "{ok} of {n}");
    }

    #[test]
    fn mute_trees_give_no_cue_and_wrong_ones_end_the_trail() {
        let c = Ow2Cfg::default();
        let mut w = Ow2World::new(11, &c);
        let from = w.sites.iter().position(|s| s.kind == Kind::Herald).unwrap();
        let right = w.mute_sector(from, w.rules.sector);
        let wrong = w.mute_sector(from, w.rules.sector + 1);
        let mut lf = Life { trail: Some(Trail { at: from, k: 0, dir: 0, deadline: 1e9 }), ..Life::default() };
        for &i in &[right, wrong] {
            let s = w.sense(&lf, w.sites[i].x, w.sites[i].y, 8.0);
            assert!(s.od.is_none() && !s.tasted_good && !s.tasted_bad, "nothing may tell where the hidden fruit is");
        }
        let mut lf2 = lf.clone();
        let (x, y) = (w.sites[right].x, w.sites[right].y);
        let o = w.interact(&mut lf, x, y, 8.0, true, false, false, 1.0 / 30.0);
        assert_eq!(o.ev, Event::Hidden);
        assert_eq!(lf.trail.unwrap().k, 1);
        let (x, y) = (w.sites[wrong].x, w.sites[wrong].y);
        let o = w.interact(&mut lf2, x, y, 8.0, true, false, false, 1.0 / 30.0);
        assert_eq!(o.ev, Event::Bitter);
        assert!(lf2.trail.is_none() && o.de < -c.mute_harm);
        // too late: the mouth opens only after the catch window
        let mut lf3 = Life { trail: Some(Trail { at: from, k: 0, dir: 0, deadline: 1e9 }), ..Life::default() };
        let (x, y) = (w.sites[right].x, w.sites[right].y);
        w.interact(&mut lf3, x, y, 8.0, false, false, false, 1.0 / 30.0);
        w.t += 0.5;
        assert_eq!(w.interact(&mut lf3, x, y, 8.0, true, false, false, 1.0 / 30.0).ev, Event::None);
    }

    #[test]
    fn dark_groves_flip_the_map_and_signs_tell_the_fog() {
        let mut w = Ow2World::new(4, &Ow2Cfg::default());
        let i = w.sites.iter().position(|s| s.kind == Kind::Map && s.ground == Ground::Light).unwrap();
        let v = w.value(i);
        w.sites[i].ground = Ground::Dark;
        assert!(v * w.value(i) < 0.0);
        let sgn = w.sites.iter().position(|s| s.kind == Kind::Sign).unwrap();
        let Ground::Fog(g) = w.sites[sgn].ground else { panic!("a sign stands in fog") };
        let (mut seen, mut lf) = (std::collections::HashSet::new(), Life::default());
        for ep in 0..20 {
            w.t = ep as f64 * w.cfg.fog_period + 1.0;
            lf.cur = None;
            let (x, y) = (w.sites[sgn].x, w.sites[sgn].y);
            let mut got = None;
            for _ in 0..30 { if let Event::Sign(v) = w.interact(&mut lf, x, y, 8.0, false, false, true, 1.0 / 30.0).ev { got = Some(v); } }
            seen.insert((got.unwrap(), w.fog_flipped(g)));
        }
        assert_eq!(seen.len(), 2, "one sign value for each state of the fog, both met: {seen:?}");
    }

    /// The ladder: every depth of knowledge earns clearly more than the one before, blind play loses, and both learners
    /// beat every memoryless animal and earn more late in life than early.
    #[test]
    fn every_deeper_rule_pays_and_learners_climb() {
        let c = Ow2Cfg::default();
        let lives = 24;
        let mean = |k: BotKind, bins: usize| -> (f64, Vec<f64>) {
            let rs: Vec<(Metrics, Vec<f64>)> = (0..lives).map(|s| run_bot(k, 7000 + s, &c, 600.0, bins)).collect();
            (rs.iter().map(|r| r.0.energy).sum::<f64>() / lives as f64, (0..bins).map(|b| rs.iter().map(|r| r.1[b]).sum::<f64>() / lives as f64).collect())
        };
        let blind = [BotKind::Open, BotKind::Eat, BotKind::TasteAll, BotKind::EatOn(0), BotKind::EatOn(1), BotKind::EatOn(2)].map(|k| mean(k, 1).0);
        assert!(blind.iter().all(|&e| e < 0.0), "every memoryless animal must lose: {blind:?}");
        let mut last = blind.iter().cloned().fold(0.0, f64::max);
        for d in 1..=8 {
            let e = mean(BotKind::Know(d), 1).0;
            assert!(e > last * 1.1, "depth {d} earns {e:.0}, the best below {last:.0}");
            last = e;
        }
        let best_blind = blind.iter().cloned().fold(0.0, f64::max);
        for k in [BotKind::Rote, BotKind::Model] {
            let (e, parts) = mean(k, 3);
            assert!(e > best_blind * 1.1, "{k:?} {e:.0} vs {best_blind:.0}");
            assert!(parts[2] > parts[0], "{k:?} must earn more late than early: {parts:?}");
        }
    }
}
