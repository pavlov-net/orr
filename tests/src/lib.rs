//! Code the test areas share, a module per area under the feature of its name.

#![allow(missing_docs, reason = "not an API")]

#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(any(feature = "scene", feature = "shaders"))]
pub mod hot;
pub mod libtest;
#[cfg(feature = "output")]
pub mod output;
#[cfg(feature = "pack")]
pub mod pack;
#[cfg(feature = "render")]
pub mod render;
#[cfg(feature = "scene")]
pub mod scene;
#[cfg(feature = "shaders")]
pub mod shaders;
