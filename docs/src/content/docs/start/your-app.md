---
title: Create your app
description: Set up a new Rust project that depends on orr, configure Cargo, and get fast dev builds.
sidebar:
  order: 4
---

Most people use orr as a library inside their own application. This page walks through creating a
new Cargo project, adding orr as a dependency, pointing Cargo at the SDKs you installed in
[Setup](/start/setup/), and configuring dev builds so asset cooking stays fast.

## 1. Create a new Rust project

```sh
cargo new my-orr-app
cd my-orr-app
```

## 2. Add orr to `Cargo.toml`

orr isn't published to crates.io yet, so depend on it from Git pinned to a specific commit (`rev`):

```toml
[package]
name = "my-orr-app"
version = "0.1.0"
edition = "2024"

[dependencies]
orr = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_cook = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_color = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }

# Windowing is up to you; add a crate such as `winit` that exposes `raw-window-handle`.
```

:::tip[Which crates do you actually need?]
- **[`orr`](/rust/orr/)** is always required and exposes its sub-crates as modules ([`orr::gpu`](/rust/orr_gpu/), [`orr::scene`](/rust/orr_scene/),
  [`orr::lighting`](/rust/orr_lighting/), [`orr::output`](/rust/orr_output/), [`orr::pack`](/rust/orr_pack/), and [`orr::math`](/rust/orr_math/) for `glam` vector/quaternion types
  and camera helpers).
- **[`orr_cook`](/rust/orr_cook/)** lets you cook glTF, USD, and procedural meshes at startup. If you only cook assets
  offline with the `orr_cook` CLI, you can leave it out of your runtime dependencies.
- **[`orr_color`](/rust/orr_color/)** provides helpers like `rec709_to_rec2020` for specifying colors in orr's linear
  Rec.2020 working space.
- You can add **[`orr_atmosphere`](/rust/orr_atmosphere/)**, **[`orr_shaders`](/rust/orr_shaders/)**, **[`orr_egui`](/rust/orr_egui/)**, **[`orr_animation`](/rust/orr_animation/)**, or **[`orr_jolt`](/rust/orr_jolt/)** later
  as you need them.
:::

## 3. Configure Cargo

Create `.cargo/config.toml` in your project root for two things:

1. **CPU target on x86-64:** Copy the `target-cpu` `rustflags` and the `CPPFLAGS` variables from
   orr's own `.cargo/config.toml`, so your crate and the C and C++ it depends on build for the same
   CPU level.
2. **SDK paths:** Slang comes from the Vulkan SDK in `VULKAN_SDK`, and DLSS from `DLSS_SDK`. Set
   them here if nothing else does.

Putting environment variables in `[env]` keeps the configuration local to your project (you can
also set them as normal OS environment variables instead, especially if you don't want
machine-specific paths checked into git):

```toml
# .cargo/config.toml

[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=<same as orr's .cargo/config.toml>"]

[env]
# CPPFLAGS_<target> = "<same as orr's .cargo/config.toml>"

# Or set these in your shell / OS environment instead of committing local paths.
# On Windows, use forward slashes or escaped backslashes.
# The pinned Vulkan SDK, if its installer or setup-env.sh doesn't set it:
# VULKAN_SDK = "C:/VulkanSDK/<version>"

# Windows only, for DLSS (omit if set as a system environment variable):
# DLSS_SDK = "C:/path/to/DLSS"
```

:::caution[Updating your pinned `rev`]
When you bump `rev = "<commit>"` to a newer orr commit, install the Vulkan SDK version it pins if
that changed. The build says which.
:::

## 4. Speed up dev builds

Unoptimized debug builds make CPU-heavy work (especially cooking meshes and textures with
`orr_cook` and unpacking geometry in `orr_pack`) dramatically slower. Just like in `orr`'s own
workspace, optimize those crates in `dev` while keeping your own crate at `opt-level = 0` for fast
incremental compiles:

```toml
# Add to your Cargo.toml

[profile.dev]
opt-level = 1

# Keep your own crate fast to recompile with full debug info.
[profile.dev.package.my-orr-app]
opt-level = 0

# Asset cooking and pack processing do heavy CPU work (meshlets, BC7/BVH/LODs).
[profile.dev.package.orr_cook]
opt-level = 3

[profile.dev.package.orr_pack]
opt-level = 3
```

## 5. Run a test build

Verify that everything compiles before writing any renderer code:

```sh
cargo check
```

The first build compiles orr's Rust crates and Slang shaders, which takes a little while. After
that, Cargo caches them and your own edits recompile quickly.

If you're on Windows with `DLSS_SDK` set, verify that `orr_dlss` built **without** the
`"DLSS_SDK is not set"` warning. If you see a `libclang` error, make sure LLVM is installed and
`LIBCLANG_PATH` points to its `bin` directory.

## What's next?

Your project is ready! Move on to the guides to build out your application step by step:

1. [How orr works](/guides/overview/): the mental model, core types, and conventions (units,
   Rec.2020 color, coordinates).
2. [Device, display, and renderer](/guides/renderer/): open a window, set up pipeline caching,
   and lend worker threads to orr.
3. [Cooking and loading assets](/guides/assets/): turn a glTF or USD file into a `.orr` pack and
   mount it.
4. [Scenes, transforms, and lights](/guides/scenes/): place models and light them.
5. [The frame loop and camera](/guides/frames/): render your first live frames.
