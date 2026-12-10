//! Slang shaders for orr.
//!
//! The default feature holds the types shared by Rust and Slang ([`abi`]), the module types that
//! generated code fills in ([`ShaderModule`] and its [`EntryPoint`]s, and the [`KernelSet`] of
//! an application's linked types), and [`ShaderModule::code`], which finds a module's [`Code`]
//! of a [`Variant`] in the kernel stores ([`add_store`], [`kernel_store`]).
//!
//! The `build` feature is for `build.rs`: it reads a crate's Slang kernels in process with the
//! pinned Slang release, checks their layout and ABI rules, and generates Rust for their roots,
//! records and modules. In a program it also compiles code the stores lack, and tools compile a
//! build's modules ahead through its `build::Manifest`. The `hot-reload` feature adds `Watcher`,
//! which recompiles modules from their sources as they change.
//!
//! A crate's Slang API is its `src/lib.slang`: `import <crate>;` loads the modules it
//! `__exported import`s.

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
pub use kernel::{Code, DebugInfo, KernelError, Variant, add_store, kernel_store};
pub use module::{
    DEFAULT_ENVIRONMENT, DEFAULT_MEDIUM, EntryPoint, KernelMismatch, KernelSet, Mismatch,
    ShaderModule, Stage, surface_declares,
};

#[doc(hidden)]
pub use bytemuck;
