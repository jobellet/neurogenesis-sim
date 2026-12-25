//! The clock of the profile counters. In the browser build (wasm32) there is no system clock and it always reads zero;
//! nothing in the simulation itself depends on it.
#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Debug)]
pub struct Instant;
#[cfg(target_arch = "wasm32")]
impl Instant {
    pub fn now() -> Self { Self }
    pub fn elapsed(&self) -> std::time::Duration { std::time::Duration::ZERO }
}
