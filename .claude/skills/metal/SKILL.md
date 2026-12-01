---
name: metal
description: "Explains orr's Metal backend: how it mirrors the Vulkan backend's API, argument tables, memory by address, residency sets and shared-event timelines, the acceleration structures it emulates, what isn't implemented, MSL limits, and checking Metal code without a Mac. Use when editing crates/orr_gpu/src/metal, orr_memory or orr_metalfx, Apple-only code paths, or orr_gpu's shared API, which the Metal backend must match."
---

# Metal in orr

`crates/orr_gpu/src/metal` is a backend on Metal's `MTL4` API, and uses new Metal features as
they ship. It has the Vulkan backend's public items under the same names, so the crates above
orr_gpu build unchanged. Read `metal/mod.rs` first.

## Where the answer comes from

- Apple's Metal documentation and the Metal Shading Language specification, for the OS and
  feature set the backend targets. The current release is Metal 4.1 (MSL 4.1, with the
  27 OS releases), which may be newer than what you know: read the spec's "New in Metal 4.1"
  section and Apple's current docs rather than answering from memory. The shader build passes
  its MSL version to `metal` in `crates/orr_shaders/src/build/metal.rs`.
- The Vulkan backend's behavior, for what an orr_gpu call must do. Metal matches it, or the code
  says why it can't.

## The backend's model

- **Argument tables.** Buffer 0 holds the root's address, buffer 1 the texture view pool's base
  resource id, and buffer 2 the sampler resource ids, as `abi.slang` lays them out for Metal.
- **Memory by address.** Each allocation is a buffer placed in a heap that orr_memory's
  `HeapPool` sub-allocates, reached through `gpuAddress`. Every heap is in one residency set.
- **Timelines.** Each queue's timeline is an `MTLSharedEvent`.
- **Lifetimes.** What is dropped while command lists are open is released only once those lists
  resolve.
- **Ray tracing.** Cluster (CLAS) and partitioned (PTLAS) acceleration structures are emulated
  over Metal's classic acceleration structures (`cluster.rs`, `cluster.msl`). The emulation must
  keep the Vulkan behavior, including the opaque-triangle commit shortcut for forced non-opaque
  instances.
- **Not implemented.** Calls that return a `Result` fail with `Error::NotImplemented`, and the
  others panic saying so. Don't make one silently do nothing.

## Shaders on Metal

- Slang emits MSL, and Apple's compiler builds it into the libraries the modules embed. The
  build's `Metal` lint compares root layouts with the SPIR-V and rejects 64-bit fetch atomics, a
  ray query in a struct, and kernel parameters without a binding.
- Beyond the lint: Metal can't take the address of an array element, and can't emit a struct
  pointing at its own type. See the slang skill.

## Debugging

`Validation::Environment` follows `MTL_DEBUG_LAYER` and `MTL_SHADER_VALIDATION`;
`Validation::Full` compiles every pipeline with shader validation, needs `MTL_DEBUG_LAYER=1`, and
takes a pipeline cache and store of its own.
Metal fills in no diagnostics report: no checkpoints, fault addresses or crash dumps.

## Checking without a Mac

CI runs clippy on a macOS runner, which builds the Metal backend; `.github/workflows/ci.yml` says
which test steps run there. No GPU code runs in CI. From Linux,
`cargo clippy -p orr_gpu --all-targets --target aarch64-apple-darwin` type-checks the backend if
the C++ compiler and `xcrun` are faked to write empty outputs. The shader build caches its
failures under `target/aarch64-apple-darwin/.../out/orr_shaders/`, so delete that directory after
fixing the fake. Code that only type-checks hasn't run, so say so in a PR's testing notes.
