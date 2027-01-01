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
  feature set the backend targets, read in their current versions rather than from memory. The
  shader build passes its MSL version to `metal` in `crates/orr_shaders/src/build/metal.rs`.
- The Vulkan backend's behavior, for what an orr_gpu call must do. Metal matches it, or the code
  says why it can't.

## The backend's model

- **Argument tables.** Buffer 0 holds the root's address, buffer 1 the texture view pool's base
  resource id, and buffer 2 the sampler resource ids, as `abi.slang` lays them out for Metal.
- **Memory by address.** Each allocation is a buffer placed in a heap that orr_memory's
  `HeapPool` sub-allocates, reached through `gpuAddress`. Every heap is in one residency set, and so
  is every texture placed in one: shader validation takes a texture that only its heap makes
  resident for a missing one, and reads zeros from it.
- **Timelines.** Each queue's timeline is an `MTLSharedEvent`.
- **Lifetimes.** What is dropped while command lists are open is released only once those lists
  resolve.
- **Ray tracing.** Cluster (CLAS) and partitioned (PTLAS) acceleration structures are emulated
  over plain ones by the `clusters` module and its Slang kernels, shared with Vulkan devices
  without them; the backend encodes the builds. The emulation must keep the native behavior,
  including the opaque-triangle commit shortcut for forced non-opaque instances. The structure of a
  large PTLAS is updated in place and built anew only now and then (`clusters/tlas.rs`), so its
  instances aren't numbered as the PTLAS's: `Tlas.ptlas_instance` translates.
- **Linear swept spheres.** Round curves of the linear basis (`ClassicGeometry::Lss`). A trace meets
  curves only when told to look for them, which `orr_ray_set_flags` does for every trace.
- **Opacity micromaps.** Emulated too (`micromap.rs`): a CLAS build puts each triangle's micromap
  in its primitive data, and whatever handles a triangle candidate first asks
  `orr_ray_triangle_opacity` (`orr_shaders/src/trace.msl`) what the ray makes of it. Metal alone would
  force or cull by opacity without seeing the micromap, so traces leave that to the function.
  Foliage cards bake 2-state micromaps (format 1, a bit per micro-triangle) in card sets that
  several meshes' clusters index, beside 4-state page micromaps, so the function must read the
  format from the entry and never assume one entry per triangle.
- **Ray tracing pipelines.** They run as a compute form of their stages (`orr_shaders.pipeline`,
  `build/metal_pipeline.rs`, `ray.rs`): a launch kernel per raygen links the other stages its
  launches run (`Reach`) as pipeline-independent binary functions, and hits go through
  intersection function buffers, whose records are the hit table's.
  Launch kernels sort each threadgroup's invokes, so a raygen that reorders keeps its loop in
  step across the group (`UNIFORM_REORDER`).
- **Pipeline store.** A compile the store keeps goes through a pipeline data set serializer, for
  which Metal's compiler service makes a folder in the user's cache directory that it never
  removes. `scratch.rs` finds the compile's own by a mark in its first function's name and removes
  it. The archive knows the function by that name only, so the store's file holds the mark too.
- **Not implemented.** Calls that return a `Result` fail with `Error::NotImplemented`, and the
  others panic saying so. Don't make one silently do nothing.

## Shaders on Metal

- Slang emits MSL, and Apple's compiler builds it into the libraries the modules embed. The
  build's `Metal` lint compares root layouts with the SPIR-V and rejects 64-bit fetch atomics, a
  ray query in a struct, and kernel parameters without a binding.
- Kernels build with safe math and contract across statements, as Vulkan drivers do. Slang drops
  `precise` from MSL, so the build opens each MSL function holding code of a Slang function with
  a `precise` value with `#pragma METAL fp` pragmas for safe math and no contractions
  (`metal::precise_scopes`, found through Slang's `#line` directives). Contraction is a
  file-scope pragma: Clang's `-ffp-contract=fast` ignores pragmas.
- MSL the backend compiles at run time goes through `metal::source_library`: MSL 4.1, safe math,
  no contractions. Metal's defaults are the OS's newest version and fast math.
- Beyond the lint: Metal can't take the address of an array element, and can't emit a struct
  pointing at its own type. See the slang skill.

## Debugging

`Validation::Environment` follows `MTL_DEBUG_LAYER` and `MTL_SHADER_VALIDATION`;
`Validation::Full`, which `ORR_VALIDATION=full` asks for, compiles every pipeline with shader
validation and needs `MTL_DEBUG_LAYER=1`.
Under shader validation there is no pipeline store, since Metal refuses to load the archives.
Metal fills in no diagnostics report: no checkpoints, fault addresses or crash dumps. A device
asked for them, as by `ORR_DIAGNOSTICS`, logs a warning that they change nothing.

### Under Metal's capture layer

A process started with `MTL_CAPTURE_ENABLED=1` runs every Metal object through Apple's capture
layer, which `cache::capture_layer` detects. There the backend changes two things, to work around
capture-layer bugs:

- **No pipeline store.** A compile that looks up an `MTL4Archive` faults or spins in the driver's
  archive conversion, and archives and the pipeline data set serializer throw on unwrapped driver
  objects. `cache::usable_path` drops the store's path and logs it.
- **Ray pipelines link statically.** The capture layer's compiler returns binary functions
  unwrapped, and linking one throws (`baseObject` unrecognized). So each launch kernel links its
  stages with `MTL4StaticLinkingDescriptor`, and finds their handles by function name
  (specializations get a `specializedName` of the label and key hash, which must start with a
  letter). Statically linked functions get different resource ids in each launch kernel, so
  a launch whose ids differ from the hit table's binds a copy whose handles the `remap_handles`
  kernel rewrites to its own. `DeviceDesc::static_ray_linking` turns this on without a
  capture; `//tests/gpu:ray_pipeline_static_test` runs those tests that way.

Statically linked kernels compile differently, so a captured frame's shaders and image differ
slightly from an uncaptured run's: per-pass and per-line costs read from a capture describe the
static build.

Encoders carry their pass name as a label, also in command buffers a CPU step splits off, so
captures and traces attribute GPU time by pass. Libraries get line tables and their source when
shader debug info is on, which per-line shader cost needs.

## Checking without a Mac

CI runs clippy on a macOS runner, which builds the Metal backend; `.github/workflows/ci.yml` says
which test steps run there. No GPU code runs in CI. From Linux,
`cargo clippy -p orr_gpu --all-targets --target aarch64-apple-darwin` type-checks the backend if
the C++ compiler and `xcrun` are faked to write empty outputs. The shader build caches its
failures under `target/aarch64-apple-darwin/.../out/orr_shaders/`, so delete that directory after
fixing the fake. Code that only type-checks hasn't run, so say so in a PR's testing notes.
