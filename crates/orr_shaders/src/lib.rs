//! [Slang](https://shader-slang.org/) shader compilation, ABI code generation and runtime kernel
//! stores for orr.
//!
//! # Build-script workflow
//!
//! Add `orr_shaders` to `[dependencies]` and `orr_shaders = { ..., features = ["build"] }` to
//! `[build-dependencies]`. In `build.rs`, compile your crate's Slang kernels against `orr` (or
//! link custom environment, medium, geometry or surface implementations into `orr`'s kernels):
//!
//! ```rust,ignore
//! use orr_shaders::build::Build;
//!
//! fn main() {
//!     Build::new()
//!         .kernels("shaders")
//!         .dep("orr")
//!         .compile()
//!         .unwrap_or_else(|e| panic!("{e}"));
//! }
//! ```
//!
//! `build::Build` runs the pinned Slang compiler in process (from the directory in
//! `SLANG_DIR`, else the Vulkan SDK in `VULKAN_SDK`), validates struct layout and ABI
//! rules, and generates Rust bindings for every kernel's root struct, records and [`ShaderModule`] into
//! `$OUT_DIR/orr_shaders.rs`. Pull them into your crate with:
//!
//! ```rust,ignore
//! mod shaders {
//!     include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
//! }
//! ```
//!
//! # Runtime types and kernel stores
//!
//! - [`abi`] — GPU-facing handle and address types shared between Rust and Slang
//!   (`GpuAddress`, `GpuPtr`, `TextureIndex`, `StorageImageIndex`, `SamplerIndex`, `Tlas`,
//!   `SpecData`).
//! - [`ShaderModule`], [`EntryPoint`] and [`KernelSet`] — generated module descriptors passed
//!   to `orr_gpu` pipeline builders and `orr`'s linked kernel sets.
//! - [`ShaderModule::code`], [`add_store`], [`set_kernel_store`] and [`trim_kernel_store`] —
//!   look up precompiled [`Code`] for a [`Variant`] from registered kernel stores, and keep and
//!   trim what a process compiles.
//!
//! # Slang modules
//!
//! A crate exposes its Slang API through `src/lib.slang`: any crate that depends on it via
//! `Build::dep` can write `import <crate>;` to load everything `src/lib.slang` re-exports with
//! `__exported import`.
//!
//! # Feature flags
//!
//! - `build` — enables the `build` module (`Build`, `LinkPoint`, `Manifest`, `Lint`,
//!   `CpuLibrary`) for `build.rs` and offline shader tools, and lets runtime code compile
//!   missing kernel variants on demand.
//! - `hot-reload` — enables `Watcher` and `Reload` to recompile changed Slang sources during
//!   development.

// orr's SPIR-V is little-endian words, and code using it casts them without swapping.
const _: () = assert!(cfg!(target_endian = "little"));

pub mod abi;
#[cfg(feature = "build")]
pub mod build;
mod kernel;
#[doc(hidden)]
pub mod lru;
mod module;
mod store;

#[cfg(feature = "hot-reload")]
pub use build::{Reload, Watcher};
pub use kernel::{
    Code, DebugInfo, KernelError, StageCalls, Variant, add_store, kernel_store, set_kernel_store,
    trim_kernel_store,
};
pub use module::{
    DEFAULT_ENVIRONMENT, DEFAULT_LAND, DEFAULT_MEDIUM, DEFAULT_SITE, EntryPoint, KernelMismatch,
    KernelSet, LinkPoint, Mismatch, ShaderModule, Stage, check_data, surface_declares,
};

#[doc(hidden)]
pub use bytemuck;
