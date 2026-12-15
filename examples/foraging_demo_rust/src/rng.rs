use crate::jsmath::JsMath;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mulberry32 {
pub state: u32,
}
impl Mulberry32 {
#[inline]
pub fn new(seed: u32) -> Self {
Self { state: seed }
}
#[inline]
pub fn next_u32(&mut self) -> u32 {
self.state = self.state.wrapping_add(0x6D2B79F5);
let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
t ^ (t >> 14)
}
#[inline]
pub fn next_f64(&mut self) -> f64 {
(self.next_u32() as f64) / 4294967296.0
}
#[inline]
pub fn range(&mut self, a: f64, b: f64) -> f64 {
a + (b - a) * self.next_f64()
}
#[inline]
pub fn rint(&mut self, n: usize) -> usize {
if n == 0 {
return 0;
}
((self.next_f64() * (n as f64)).floor() as usize).min(n - 1)
}
#[inline]
pub fn gauss(&mut self) -> f64 {
let mut u = 0.0;
while u == 0.0 {
u = self.next_f64();
}
(-2.0 * u.jln()).sqrt() * (TAU * self.next_f64()).jcos()
}
}
pub fn hash_str(s: &str) -> u32 {
let mut h: u32 = 0x811c9dc5;
for unit in s.encode_utf16() {
h ^= unit as u32;
h = h.wrapping_mul(0x01000193);
}
h
}
pub fn fmix32(mut h: u32) -> u32 {
h ^= h >> 16;
h = h.wrapping_mul(0x85ebca6b);
h ^= h >> 13;
h = h.wrapping_mul(0xc2b2ae35);
h ^= h >> 16;
h
}
pub struct Stream {
rng: Mulberry32,
}
impl Stream {
pub fn new(seed: u32, name: &str) -> Self {
Self {
rng: Mulberry32::new(fmix32(seed ^ hash_str(name))),
}
}
#[inline]
pub fn random(&mut self) -> f64 {
self.rng.next_f64()
}
#[inline]
pub fn int(&mut self, n: usize) -> usize {
self.rng.rint(n)
}
#[inline]
pub fn next_u32(&mut self) -> u32 {
self.rng.next_u32()
}
#[inline]
pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
self.rng.range(a, b)
}
#[inline]
pub fn normal(&mut self) -> f64 {
self.rng.gauss()
}
}
