---
title: Contributing
description: Norms, expectations, development setup, testing, and docs workflow for contributing to orr.
sidebar:
  label: Guide
  order: 1
---

Thanks for your interest in working on orr. This page covers the project's norms and
expectations alongside the day-to-day developer workflow. For questions or to talk through a
change, join the [orr Discord](https://discord.orr.graphics).

## Norms and expectations

- **Keep orr generic and low level.** orr is a renderer: don't introduce game mechanics or
  consumer-specific assumptions into crates, APIs, or docs.
- **Fix the root cause, not the symptom.** orr has no external compatibility guarantees yet, so
  breaking API or archive format changes are welcome when they lead to a cleaner design. Avoid
  defensive clamps, silent fallbacks, or workarounds that mask upstream bugs.
- **Keep third-party code out of the repo.** Prefer Cargo dependencies, bindgen against an SDK, or
  a fetch pinned in `MODULE.bazel` rather than vendoring sources or submodules.
- **Keep history linear and commits concise.** Rebase onto `main` rather than merging. Commit
  messages are a single-line title stating what the change does to the code (no body or attribution
  lines).
- **Use the pull request template.** State the problem from the user's or developer's perspective
  without describing the fix, explain the solution and any trade-offs, list what you tested, and
  update docs in the same PR when behavior or usage changes.
- **Keep tests sharp.** Add tests that can catch real bugs (numerical accuracy, encodings and
  layouts, cross-module invariants, GPU output against a CPU reference, or regressions) rather
  than trivial getter or construction checks.

## Developer setup

orr builds two ways from the same manifests. Cargo builds the crates for the apps that use them,
your editor and the examples. [Bazel](https://bazel.build/) builds and tests the whole repository:
it reuses what any worktree on your machine built and reruns only the tests whose inputs changed.

1. Complete [Setup](/start/setup/), for Cargo. Bazel downloads its own Rust, Slang, linker and test
   data, at the versions `MODULE.bazel` pins, when something first needs them.
2. Install [Bazelisk](https://github.com/bazelbuild/bazelisk): `winget install Bazel.Bazelisk` on
   Windows, or `brew install bazelisk`. It runs the Bazel version `.bazelversion` names.
   On Windows, run it in PowerShell: Git Bash turns a label such as `//tests:gpu_test` into
   `/tests:gpu_test`.
3. Install the tools the git hooks run, at the versions `Cargo.toml` pins or later, and the hooks:

   ```sh
   cargo install --locked prek typos-cli cargo-deny
   prek install
   ```

The hooks check each commit and put their formatting fixes in it. Fix any other failure rather than
skipping them. CI also runs `clippy`, as `bazelisk build --config=clippy //...` does.

To get diagnostics and completion in `.slang` files, set up your editor's Slang language server
with [Slang in your editor](/contributing/editors/).

### Bazel's cache

Every worktree shares one cache in `~/.cache/orr-bazel`, which Bazel keeps under the size and age
`.bazelrc` gives. To change either, or where it lives, put the options in a `user.bazelrc` at the
root of the checkout, which git ignores:

```sh
common --disk_cache_gc_max_size=50G
common --disk_cache_gc_max_age=7d
```

Visual C++ opens no path over 260 characters. If a build on Windows can't open a file that exists,
give Bazel a shorter directory in the same file:

```sh
startup --output_user_root=C:/bazel
```

Each worktree also has an output directory of its own, which stays after you delete the worktree.
`cargo run -p xtask -- clean` deletes those whose worktree is gone.

### Adding code

A crate's dependencies and features stay in its `Cargo.toml`, which Bazel reads. Its `BUILD.bazel`
lists what `Cargo.toml` can't say: each test target, the files a build script or test reads, and
the crates whose Slang its kernels import. macOS and Linux run most builds and tests in a sandbox
that hides any other file, so a file missing from the list fails there. Windows has no sandbox.
GPU tests and the build scripts that read Slang run without one everywhere, because they share
stores outside it, but CI on macOS runs those build scripts in the sandbox.

## Running tests

Run the narrowest targets while iterating, and everything before merging:

```sh
bazelisk test //tests:gpu_test                         # one test target
bazelisk test //tests:gpu_test --test_arg=emissive     # those in it whose names contain "emissive"
bazelisk test //tests/render/...                       # every test in a directory
bazelisk test //crates/orr_cook/...                    # every test of a crate
bazelisk test //... --test_tag_filters=-gpu            # every test that needs no GPU
bazelisk test //...                                    # everything
```

A crate's doc tests are a target of their own, such as `//crates/orr_math:orr_math_doc_test`. A link
in its docs to an item that doesn't exist fails the build of `//crates/orr_math:orr_math_doc`. Both
are part of `//crates/orr_math/...`.

`//tests:gpu_test` holds most tests that need a GPU, as one program, which compiles each pipeline
once. Its modules are the directories `tests/main.rs` names: `--test_arg=scene::` runs one, and
`--test_arg=--skip=lighting::` leaves one out. NVIDIA's driver keeps what it compiles by the
program's file name, and gives programs that run at the same time a cache each. So Bazel names the
program of every GPU test `gpu_test`, and runs one at a time.

Without a GPU, on x86-64 Linux, `//tests:gpu_software_test` runs the backend's tests on Mesa's
software driver, with validation, as CI does for each push. The others are slow there, so CI runs
them each night, as targets that run only when you name them, such as
`//tests:lighting_software_slow_test`. Those that trace paths can take 16 GB of memory.

A failing test's log is in `bazel-testlogs/<package>/<test>/test.log`, with any files it wrote
beside it in `test.outputs`. After a GPU run, `cargo run -p xtask -- compiles` lists the pipelines
that took the driver longest to compile.

A test's label is its directory and what it tests, as in `//tests/render:quick_test`. The few tests
that need a large download run only when you name them. `//tests/render:complete_test` renders every
scene in place of the quick set, and `//tests/render:denoised_test` renders them with DLSS or MetalFX
and reports how far from their references they are. On Windows and Linux, `--dlss` downloads NVIDIA's
DLSS SDK and builds with it. The frame generation test runs only on Windows with it.

A feature that needs an SDK you download yourself is tested with Cargo, as in
`cargo test -p tests --features nsight-perf --test gpu_counters`.

### Validation

On Vulkan, turn on the Khronos validation layer for correctness runs (never for timings):

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation bazelisk test //tests:gpu_test --test_arg=gpu::
```

Synchronization validation is significantly slower and stays off unless explicitly enabled:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true \
bazelisk test //tests:gpu_test --test_arg=gpu::
```

`ORR_VALIDATION=full` turns on synchronization validation, the layer's checks on the GPU, which
name a bad address before it faults the device, and NVIDIA's ray tracing validation, so it needs an
NVIDIA driver. Every pipeline compiles again with the checks in it, which takes minutes for a test
that renders, so run one test at a time:

```sh
ORR_VALIDATION=full NV_ALLOW_RAYTRACING_VALIDATION=1 \
bazelisk test //tests:gpu_test --test_arg=gpu::vertex::
```

On macOS it turns on Metal's shader validation, and needs `MTL_DEBUG_LAYER=1` in place of
`NV_ALLOW_RAYTRACING_VALIDATION=1`.

### When a run loses the device

A report of what the device was doing is logged. Two settings add to it, for GPU tests and
examples alike, on Vulkan:

- `ORR_DIAGNOSTICS=checkpoints` names the passes, and the other labeled work such as a mount's
  builds, that had begun and not ended. They then run one at a time.
- `ORR_DIAGNOSTICS=aftermath` also writes an NVIDIA Nsight Aftermath crash dump to the directory
  `ORR_AFTERMATH_DIR`, for Nsight Graphics to open. `AFTERMATH_SDK` names the directory of the
  Aftermath SDK, and can be left out on Windows with Nsight Graphics installed, which has it.

### Regenerating lookup tables

The glare and subsurface lookup tables are generated and committed to the repository. After
changing the glare fit, the subsurface simulation, or code that reads either table, regenerate them:

```sh
cargo run -p xtask -- regen
```

Each published crate also commits a copy of `LICENSE-MIT` and `LICENSE-APACHE`, and of the
sections of `THIRD_PARTY_LICENSES.md` that name its files (as a path in backticks), because cargo
packages only the crate's own directory. After editing one of them at the root, the same command
rewrites every crate's copies.

## Working on the docs site

The site at [orr.graphics](https://orr.graphics/) lives in `docs/` (Astro Starlight +
[Bun](https://bun.sh/)), so documentation updates ship in the same PR as the code they describe:

```sh
cd docs
bun install
bun run dev      # local preview at http://localhost:4321/ (generates Rust API pages first)
bun run check    # Biome lint/format + astro check
bun run build    # full production build + link validation
```

See `docs/README.md` in the repository for details on adding pages and how `rust-api.ts` generates
the Rust API reference.

Write math in doc comments and pages as TeX between dollar signs, inline as
`$2 \times 10^{-4}\,\mathrm{cd/m^2}$`, or with `$$` on lines of their own around a displayed
formula. The site renders it as MathML,
and TeX that doesn't parse fails the build. A dollar sign in a code span stays literal.
