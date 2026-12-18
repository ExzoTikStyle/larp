#![cfg(feature = "host")]

// A test program of its own, so it needs its own exports; not in dispatch.rs,
// which larp-gpu's tests include beside theirs.
larp_core::agility_for_tests!();

#[path = "page_boundaries/dispatch.rs"]
mod dispatch;

#[path = "page_boundaries/dxil.rs"]
mod dxil;
