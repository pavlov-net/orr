---
title: Getting started
description: What orr needs, how to build it, and how to run the examples.
sidebar:
  order: 1
---

This page gets orr built, runs its examples, and sets up a crate of your own that uses it.

## What you need

- An NVIDIA RTX card with a current driver (Vulkan 1.4), or a Mac with Apple silicon on macOS 27
  or later with Xcode 27 or later and its Metal toolchain. Metal support is a work in progress.
- On x86-64, a CPU that supports x86-64-v3.
- Rust. `rust-toolchain.toml` picks the version, and rustup installs it on first use.
- A C++17 compiler.
- Optionally, for DLSS ray reconstruction, upscaling and frame generation on Windows: the NVIDIA
  DLSS SDK (`DLSS_SDK`), Vulkan headers (`VULKAN_SDK`) and clang. orr builds without them.

## Build it

```sh
git clone https://github.com/pavlov-net/orr
cd orr
cargo run -p setup
```

`setup` fetches the pinned Slang compiler and the other sources the build reads into `.tools/`,
and checks the tools contributors use (`--no-tools` skips that check). Run it again whenever a pin
in `Cargo.toml` changes. `--dlss` also fetches the DLSS SDK and the Vulkan headers, into
`.tools/DLSS` and `.tools/vulkan-headers`, for `DLSS_SDK` and `VULKAN_SDK`.

## Run an example

```sh
cargo run -p orr_examples --example viewer
```

`viewer` path traces a small cooked scene under a physical sky, with auto exposure and, where
DLSS or MetalFX is available, ray reconstruction. The first run compiles orr's path tracing
kernels in the background, which takes minutes. Until they finish the view is black, but the
window keeps responding. Later runs load them from the pipeline cache.

Most examples take `--headless`, which renders a fixed number of frames with no window, and
`--out file.png`, which writes the last frame. The rest each show one feature:

| Example | What it shows |
| --- | --- |
| `scene-viewer` | Any USD stage or glTF file, cooked at startup and seen through its cameras |
| `sky` | `orr_atmosphere`'s sky and haze under two suns and a moon, with towers fading into the air |
| `dielectrics` | Water, glass and a scattering jade block under a low sun |
| `many-lights` | A square at night lit by hundreds of local lights |
| `skinned` | A field of skinned, animated tentacles |
| `dense-vegetation` | A forest, grass and a pond over a 1 km heightfield (run with `--synthetic`, which grows stand-in trees) |
| `reconstruction` | Frame generation with DLSS, or MetalFX on Apple |
| `gpui-overlay` | A GPUI interface drawn through orr's UI hook (`--features gpui`) |

`examples/` has more. Each file's header says what it shows and the options it takes.

`scene-viewer` is the quickest way to see your own content:

```sh
cargo run -p orr_examples --example scene-viewer -- path/to/scene.usda
```

## Use orr in your crate

orr isn't on crates.io yet. Depend on it from git at a fixed commit. Add `orr_cook` if you cook
assets at run time, and `orr_math` for the vector and transform types orr's API takes:

```toml
[dependencies]
orr = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_cook = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_math = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
```

Your crate needs Rust 1.100 or later. On x86-64, build it with `-C target-cpu=x86-64-v3` in
`.cargo/config.toml`'s `rustflags`, as orr does.

orr's build compiles Slang, so it needs the tools `setup` fetches. Run `cargo run -p setup` in a
checkout of orr at that commit, and again in a new checkout when you move `rev`. Then set
`ORR_TOOLS` to that checkout's `.tools` folder and `ORR_SLANGC` to the `slangc` in it, at
`.tools/slang-<version>/bin/slangc` (`slangc.exe` on Windows). Both must be absolute paths.

Next, [Render a scene](/orr/guides/render-a-scene/) walks through what an orr program does.
