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

1. Complete [Setup](/start/setup/), for Cargo. Bazel downloads its own Rust, Vulkan SDK and test
   data, at the versions `MODULE.bazel` pins, when something first needs them.
2. Install [Bazelisk](https://github.com/bazelbuild/bazelisk): `winget install Bazel.Bazelisk` on
   Windows, or `brew install bazelisk`. It runs the Bazel version `.bazelversion` names.
3. Install the tools the git hooks run, at the versions `Cargo.toml` pins or later, and the hooks:

   ```sh
   cargo install --locked prek typos-cli cargo-deny
   prek install
   ```

The `prek` commit hooks format Rust with `rustfmt` and Bazel files with `buildifier`, trim
whitespace at the ends of lines and files, and put those fixes in the commit. `git commit -a` and
`git commit <file>` stop with the files fixed instead, and you commit again. The hooks also run
`typos`, `cargo-deny` (when dependencies change) and the docs check (when files under `docs/`
change), and refuse a commit message that credits Claude. Fix any failure rather than skipping them.
To run the hooks on Windows without committing, use `prek run` in Git Bash: `buildifier`'s is a Bash
script, and PowerShell finds WSL's Bash, which can't read its path.

CI runs `clippy` on Windows, macOS and Linux. To run it yourself:

```sh
bazelisk build --config=clippy //...
```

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

`//tests:gpu_test` holds most tests that need a GPU, as one program, which compiles each pipeline
once. Its modules are the directories `tests/main.rs` names: `--test_arg=scene::` runs one, and
`--test_arg=--skip=lighting::` leaves one out. NVIDIA's driver keeps what it compiles by the
program's file name, and gives programs that run at the same time a cache each. So Bazel names the
program of every GPU test `gpu_test`, and runs one at a time.

A failing test's log is in `bazel-testlogs/<package>/<test>/test.log`, with any files it wrote
beside it in `test.outputs`. After a GPU run, `cargo run -p xtask -- compiles` lists the pipelines
that took the driver longest to compile.

A test's label is its directory and what it tests, as in `//tests/render:quick_test`. The few tests
that need a large download run only when you name them. One is `//tests/render:complete_test`, which
renders every scene in place of the quick set. On Windows, `--dlss` downloads NVIDIA's DLSS SDK and
builds with it. Without it, the frame generation test is skipped.

A feature that needs an SDK you download yourself is tested with Cargo, as in
`cargo test -p tests --features nsight-perf --test gpu_counters`.

### Vulkan validation

Turn on the Khronos validation layer for correctness runs (never for timings):

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation bazelisk test //tests:gpu_test --test_arg=gpu::
```

Synchronization validation is significantly slower and stays off unless explicitly enabled:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true \
bazelisk test //tests:gpu_test --test_arg=gpu::
```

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
