//! Code the test areas share, a module per area under the feature of its name.

#![allow(missing_docs, reason = "not an API")]

#[cfg(feature = "atmosphere")]
pub mod atmosphere;
#[cfg(feature = "clouds")]
pub mod clouds;
#[cfg(feature = "gpu")]
pub mod gpu;
// Bazel makes a crate of each area.
#[cfg(all(
    any(
        feature = "atmosphere",
        feature = "clouds",
        feature = "lighting",
        feature = "ocean",
        feature = "output",
        feature = "pack",
        feature = "renderer",
        feature = "scene",
    ),
    not(feature = "gpu"),
))]
use tests_gpu::gpu;
#[cfg(all(
    any(
        feature = "atmosphere",
        feature = "clouds",
        feature = "lighting",
        feature = "ocean",
        feature = "scene",
    ),
    not(feature = "renderer"),
))]
use tests_renderer::renderer;
pub mod libtest;
#[cfg(feature = "lighting")]
pub mod lighting;
#[cfg(feature = "ocean")]
pub mod ocean;
#[cfg(feature = "output")]
pub mod output;
#[cfg(feature = "pack")]
pub mod pack;
#[cfg(feature = "render")]
pub mod render;
#[cfg(feature = "renderer")]
pub mod renderer;
#[cfg(feature = "scene")]
pub mod scene;
#[cfg(feature = "shaders")]
pub mod shaders;
#[cfg(feature = "terrain")]
pub mod terrain;
