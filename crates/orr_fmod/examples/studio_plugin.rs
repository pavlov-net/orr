//! The library that gives FMOD Studio orr's effect, "orr spatializer". Build it with
//! `cargo build --release -p orr_fmod --features fmod --example studio_plugin`, and copy it from
//! `target/release/examples` to the folder `Plugins` of a Studio project.

/// What FMOD Studio calls to get the effect.
#[unsafe(no_mangle)]
pub extern "system" fn FMODGetDSPDescription() -> *mut orr_fmod::fmod::sys::FMOD_DSP_DESCRIPTION {
    orr_fmod::studio_plugin()
}
