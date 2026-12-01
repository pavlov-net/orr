---
name: metal
description: orr's Metal 4 backend on Apple GPUs: how it mirrors the Vulkan backend's API, argument tables and memory by address, residency sets and shared-event timelines, the cluster and partitioned acceleration structures it emulates, what is not implemented yet, MSL emission limits, and how to check Metal code without a Mac. Use when editing crates/orr_gpu/src/metal, orr_metalfx, Apple paths in orr_window, orr_output or the examples, cfg-selected Apple code anywhere, or any change to orr_gpu's API that the Metal backend must match.
---

# Metal in orr

`crates/orr_gpu/src/metal` is a Metal 4 backend with the Vulkan backend's public items under the
same names, so the crates above orr_gpu build unchanged. Read `metal/mod.rs` first.

## Where the answer comes from

- Apple's Metal 4 documentation and the Metal Shading Language specification, for the OS and
  feature set the backend targets.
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
  instances. Custom indices past 24 bits are refused.
- **Not implemented yet.** Calls that return a `Result` fail with `Error::NotImplemented`, and the
  others panic saying so. Don't make one silently do nothing.

## Shaders on Metal

- Slang emits MSL, and Apple's compiler builds it into the libraries the modules embed. The
  build's `Metal` lint compares root layouts with the SPIR-V and rejects 64-bit fetch atomics, a
  ray query in a struct, and kernel parameters without a binding.
- Beyond the lint: Metal can't take the address of an array element, and can't emit a struct
  pointing at its own type. See the slang skill.
- Pipeline caches are one file per executable in the store, and the cache's directory must exist
  before the archive is serialized.

## Checking without a Mac

CI builds and lints Metal and runs the no-GPU tests on a macOS runner, but runs no GPU code. From
Linux, `cargo clippy -p orr_gpu --all-targets --target aarch64-apple-darwin` type-checks the
backend if the C++ compiler and `xcrun` are faked to write empty outputs. The shader build caches
its failures under `target/aarch64-apple-darwin/.../out/orr_shaders/`, so delete that directory
after fixing the fake. Code that only type-checks hasn't run, so say so in a PR's testing notes.
