---
name: slang
description: Writing Slang in orr: the pinned compiler and language version, how the shader build checks roots and layouts, generics over interfaces, forward-mode autodiff, the ABI modules that own heap, ray query and pipeline calls, constructs Metal or NVIDIA's driver get wrong, and how Slang code is tested on the CPU. Use when writing or changing any .slang file, a Rust type shared with Slang, a build.rs that compiles kernels, or Slang tests in tests/shader_*. For what a kernel costs, use kernel-cost alongside it.
---

# Slang in orr

orr compiles Slang in process with one pinned release (`tools/fetch-slang.sh`, into `.tools/`),
at language version 2026. Each crate's `build.rs` compiles its kernels through `orr_shaders`'s
`build` feature, which checks layouts and lints and generates Rust for roots, records and
modules. Read `crates/orr_shaders/src/build/lint.rs` for the rules the build enforces. Don't
restate them in code, and don't work around one with `Build::allow` without a reason the lint
can't see.

## Language version 2026

- Zero-initialize with `T()`. Uninitialized struct fields are undefined.
- Types used across modules, and types a consumer links in, are `public`.
- The OpenPBR wrapper stays on the legacy version. Check before moving it.

## The ABI

- A kernel's only parameter is its `root`, reached by pointer (or inline for ray tracing roots
  with `ORR_ROOT_INLINE`). Buffers are pointers in the root, textures and samplers are heap slots,
  and acceleration structures are TLAS addresses.
- Heap handles, `RayQuery`, `TraceRay`/`HitObject`/`ReorderThread` and cooperative vectors each
  appear only in their owning module (`orr_shaders.abi`, `.trace`, `.pipeline`, `.coopvec`). Call
  through those modules.
- No `bool` in roots or records, no implicit padding, and explicit `[vk::constant_id(N)]` ids.
  The build compares the generated Rust `#[repr(C)]` layout with the SPIR-V. A layout mismatch is
  a build error, not something to check by eye.
- A heap read whose slot can differ between invocations of a wave goes through `get_nonuniform`.
  Material textures and samplers, neural latents and per-light textures are such reads. A missing
  nonuniform mark reads the wrong texture on some lanes, and only on some GPUs.

## Generics and interfaces

- Share one body across numeric types or widths with a generic over an interface
  (`upper_bound<T : IComparable>`), not copies per type. Value generics (`let N : int`) cover
  array lengths.
- Every call is inlined, and each instantiation is another copy. A generic is free in source but
  not in the kernel, so read kernel-cost before adding one that a heavy body reaches from many sites.
- A linked type that declares a method named like one of its interface's optional methods must
  really override it. The build fails one whose signature doesn't match.

## Autodiff

- orr uses forward mode only: `[ForwardDifferentiable]` functions and `fwd_diff(f)(diffPair(x, dx))`.
  The manifold caustics' facet normal and the BSDF fit (`bsdf.slang`) use it.
- Mark fields that carry no derivative `no_diff`, such as frames, flags and the view. Use
  `[TreatAsDifferentiable]` only for a function whose result doesn't depend on the differentiated
  input, and say so in a comment.
- Check a derivative against a finite difference in the CPU tests. Autodiff of a function with
  branches differentiates the branch taken, which is wrong across a discontinuity.

## Constructs that break

- **Metal** rejects 64-bit fetch atomics, a ray query inside a struct, and a kernel parameter
  without a binding (the build's `Metal` lint checks these). It also can't take the address of an
  array element (`&cdf[0]`), can't emit a struct holding a pointer to its own type (hold a byte
  pointer instead), and the smoke splats only compiled right on Metal once they read their
  polygons from local corner arrays.
- **NVIDIA's driver** adds a constant pointer step backwards (`p - 1`) as an unsigned 32-bit
  offset, which lands 4 GiB away. The `PointerStep` lint catches the plain forms. Index forward
  from a base instead.
- **Halves.** Devices may truncate float-to-half stores. Round explicitly where the bias matters
  (radiance and fog histories) with the exact helpers in `orr_shaders.packing`.
- **64-bit atomics** are limited to a max whose result is unused.

## Gating

Code that not every scene runs sits behind a direct `may()` or `may2()` test. The specialization
fold (`orr_gpu/src/specialize.rs`) deletes what a scene's mask rules out before the driver sees
it. Add a rendered test that fails with the bit forced clear (see kernel-cost).

## Testing Slang

- `tests/shader_math` compiles orr's Slang math for the CPU (`slang/`) and the GPU (`gpu/`), and
  checks it against Rust or closed forms. Put a numeric helper's test there.
- `tests/shader_abi`, `shader_link` and `shader_corpus` cover the ABI, linking and whole kernels.
- A Slang module that mirrors Rust (orr_color's matrices, pack layouts) is checked against the
  Rust in a test, not by keeping two copies in step by hand.

## Upgrading Slang

Renovate bumps the pin (`slang_version` in `tools/fetch-slang.sh`); `SLANG_VERSION` in
`crates/orr_shaders/src/build/locate.rs` must match it. Regenerate the bindings with
`tools/gen-slang-bindings.sh`, which runs only on Windows, and read the release notes for changes to the language version,
autodiff, generics and SPIR-V or MSL emission.
