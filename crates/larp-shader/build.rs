//! Delay-loads `d3d12.dll` for the tests that make devices.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // The tests pick their Direct3D 12 runtime before Windows loads it
        // (`larp_core::agility_for_tests`).
        println!("cargo:rustc-link-arg=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg=delayimp.lib");
    }
}
