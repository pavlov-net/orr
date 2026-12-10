---
title: Build orr
description: What orr needs, and how to build it and run its first example.
sidebar:
  order: 1
---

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
cargo run -p setup -- --no-tools
```

`setup` fetches the pinned Slang compiler and the other sources the build reads into `.tools/`.
Run it again whenever a pin in `Cargo.toml` changes. `--no-tools` skips its check of the tools
contributors use, which the README's
[Contributing](https://github.com/pavlov-net/orr#contributing) section lists. `--dlss` also
fetches the DLSS SDK and the Vulkan headers, into `.tools/DLSS` and `.tools/vulkan-headers`, for
`DLSS_SDK` and `VULKAN_SDK`.

## Run the viewer

```sh
cargo run -p orr_examples --example viewer
```

`viewer` path traces a small cooked scene under a physical sky, with auto exposure and, where
DLSS or MetalFX is available, ray reconstruction. The first run compiles orr's path tracing
kernels in the background, which takes minutes. Until they finish the view is black, but the
window keeps responding. Later runs load them from the pipeline cache.

[Examples](/orr/start/examples/) lists the others.
