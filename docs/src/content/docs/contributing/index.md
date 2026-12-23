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
  pinned fetches managed by `tools/setup` rather than vendoring sources or submodules.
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

Complete [Setup](/start/setup/) first, then run `setup` with `--dev` to fetch the render test
playlists and check your contributor tools (`prek`, `typos`, `cargo-nextest`, `cargo-deny`) against
the versions pinned in `Cargo.toml`:

```sh
cargo run -p setup -- --dev
```

If any tool is missing or older than pinned, `setup --dev` prints the exact
`cargo install --locked ...` command to install or update it. Once installed, register the git
pre-commit hook:

```sh
cargo install --locked prek typos-cli cargo-nextest cargo-deny
prek install
```

Building the whole workspace, as the hook and the tests do, also builds Jolt from source for
[`orr_jolt`](/rust/orr_jolt/). That takes [CMake](https://cmake.org/) and libclang: Visual Studio's
**C++ Clang tools for Windows** component has one, and so do Xcode and the LLVM packages of Linux
distributions. If the build can't find it, set `LIBCLANG_PATH` to its folder.

The `prek` commit hook runs `rustfmt`, `clippy`, `typos`, `cargo-deny` (when dependencies change),
and the docs check (when files under `docs/` change). Fix any failure rather than skipping the hook.

To get diagnostics and completion in `.slang` files, set up your editor's Slang language server
with [Slang in your editor](/contributing/editors/).

## Running tests

Run tests through `xtask`. Use a narrow filter while iterating, and run the full suite before
merging:

```sh
cargo run -p xtask -- test [FILTER]
```

### Vulkan validation

Turn on the Khronos validation layer for correctness runs (never for timings):

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo run -p xtask -- test [FILTER]
```

Synchronization validation is significantly slower and stays off unless explicitly enabled:

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true \
cargo run -p xtask -- test [FILTER]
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
cargo run -p setup   # once, from the repository root: fetches the Slang grammar the site uses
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
