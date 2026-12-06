//! Slang shaders for orr.
//!
//! The default feature holds the types shared by Rust and Slang ([`abi`]), the module types that
//! generated code fills in, and the lookup of a module's code ([`ShaderModule::code`]) in packs
//! and the kernel store. The `build` feature is for `build.rs`: it reads a crate's Slang kernels
//! in process with the pinned Slang release, checks their layout and ABI rules, and generates
//! Rust for their roots, records and modules. In a program it also compiles code the store
//! lacks, and tools compile a build's modules ahead and pack them through its `build::Manifest`
//! and `build::write_pack`. The `hot-reload` feature adds [`Watcher`], which recompiles modules
//! from their sources as they change.

// orr's SPIR-V is little-endian words, and code using it casts them without swapping.
const _: () = assert!(cfg!(target_endian = "little"));

pub mod abi;
#[cfg(feature = "build")]
pub mod build;
mod kernel;
mod module;
mod store;

#[cfg(feature = "hot-reload")]
pub use build::{Reload, Watcher};
pub use kernel::{Code, DebugInfo, KernelError, Variant, add_pack};
pub use module::{
    DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM, EntryPoint, KernelMismatch, KernelSet, Mismatch,
    ShaderModule, Stage, surface_declares,
};

#[doc(hidden)]
pub use bytemuck;
