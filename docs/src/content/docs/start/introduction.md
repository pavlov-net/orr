---
title: Introduction
description: What orr is, what hardware it targets, how its crates fit together, and where to start.
sidebar:
  order: 1
---

Welcome to orr (OpenPBR Raytracing Renderer), a path-tracing-first renderer for Rust targeting
modern GPUs on Vulkan and Apple silicon (Metal 4).

If you want to drop a path tracer into your own Rust application, this guide will get your
environment set up, walk you through creating your project, and help you build a solid base: a
window, cooked assets, a lit scene, a sky, ray reconstruction, and a UI overlay. For the full list
of rendering and streaming capabilities, see [Features](/start/features/).

:::caution[Early development]
orr is in early development. Expect breaking changes to its APIs, asset formats and crate layout
at any time.
:::

## How it fits into your app

orr is a low-level renderer. Your application keeps the window and event loop (for example with
`winit`), input handling, camera controls, simulation, and world state, while orr handles the GPU
scene, meshlet LOD and culling, path tracing, asset streaming, ray reconstruction (DLSS / MetalFX),
exposure, tonemapping, and presentation.

There is no render graph, scene graph, or ECS to adopt. Each frame follows a fixed order on your
render thread: open the frame, write changes (transforms, lights, materials) straight into mapped
GPU memory, update the scenes, render your views, and end the frame.

## Hardware and platform support

For real-time rendering, orr needs a GPU with ray tracing hardware and a current driver:

| System | GPU | Does it run? | Denoising and upscaling |
| --- | --- | --- | --- |
| Windows | NVIDIA RTX | Yes, tested on an RTX 5090 | DLSS |
| Windows | AMD Radeon RX 7000 and 9000 | Should run, untested | Open Image Denoise 3 |
| Linux | NVIDIA RTX, with NVIDIA's own driver | Yes, tested on an RTX 5090 | DLSS |
| Linux | AMD Radeon RX 6000, 7000 and 9000, with a current Mesa | Should run, untested | Open Image Denoise 3 |
| Linux | Intel Arc, with a current Mesa | Should run, untested | Open Image Denoise 3 |
| macOS | Apple M3 or later, with a current macOS | Yes, tested on an M5 Pro | MetalFX |

"Should run" means that the GPU's driver lists every feature orr requires, but nobody has tried orr on
it, so its speed there is unknown. If you try it, please say how it went on
[Discord](https://discord.orr.graphics).

On Windows, AMD's driver for the Radeon RX 6000 series and Intel's driver for Arc lack features orr
requires. So does NVK, the open source driver for NVIDIA GPUs on Linux.

DLSS and MetalFX also generate frames, which Open Image Denoise doesn't. On Linux, orr presents to
X11 and Wayland windows, in SDR.

On a Linux machine without a GPU, orr also runs on
[lavapipe](https://docs.mesa3d.org/drivers/llvmpipe.html), the Vulkan driver of Mesa 26.3 that
renders on the CPU. That is enough to run tests, but far too slow for real time.

On x86-64, orr also targets a modern CPU level configured via `target-cpu` in its
`.cargo/config.toml`.

## A tour of the crates

The repository contains several crates, each with a focused job. You don't need all of them; most
apps start with three or four:

### Crates you typically depend on

| Crate | What it does |
| --- | --- |
| [`orr`](/rust/orr/) | The renderer itself (`Renderer`, `Frame`, `LitView`, `ViewHooks`), plus its sub-crates as short modules (`orr::gpu`, `orr::scene`, `orr::lighting`, `orr::output`, `orr::pack`, and `orr::math`) so you don't need to depend on them separately. |
| [`orr_cook`](/rust/orr_cook/) | Asset cooker (both a CLI tool and a Rust library) that turns glTF, USD, MaterialX, images, and OpenVDB volumes into GPU-ready `.orr` packs. |
| [`orr_color`](/rust/orr_color/) | Color space math and conversions, handy because orr renders in linear Rec.2020 (`rec709_to_rec2020`). |

### Optional building blocks

| Crate | When to add it |
| --- | --- |
| [`orr_atmosphere`](/rust/orr_atmosphere/) | Spectral sky, sun, moon, aerial perspective, clouds and wind. |
| [`orr_terrain`](/rust/orr_terrain/) | Your land under your own materials, from stones to mountains, fields of grass that sway in the wind, and a sea whose waves calm toward its shores. See the guides on [terrain](/guides/terrain/) and [oceans](/guides/ocean/). |
| [`orr_liquid`](/rust/orr_liquid/) | Water simulated on the GPU as it pours into a glass, sloshes and fizzes. |
| [`orr_shaders`](/rust/orr_shaders/) | Used in `build.rs` to link `orr_atmosphere` or your own Slang shaders into orr's kernels. |
| [`orr_animation`](/rust/orr_animation/) | Skeletal animation playback, nested crossfades, two-bone IK, and GPU skinning pools. See [Animated characters](/guides/characters/). |
| [`orr_jolt`](/rust/orr_jolt/) | Physics with [Jolt](https://github.com/jrouwe/JoltPhysics): rigid bodies, joints, and collision shapes cooked from USD, moving orr's models, cloth, and hair. See [Physics, cloth, and hair](/guides/physics/). |
| [`orr_fmod`](/rust/orr_fmod/) | Sound with [FMOD](https://www.fmod.com/), which you install yourself: walls muffle it and rooms echo as the scene is built. See [Sound](/guides/sound/). |
| [`orr_egui`](/rust/orr_egui/) | Paints an `egui` UI into orr's transparent UI layer. |
| [`orr_gpui`](/rust/orr_gpui/) | Paints a `gpui` UI into orr's transparent UI layer. |

`orr` ties these lower-level crates together and exposes them through its modules:

<ul class="crate-list not-content">
  <li><a href="/rust/orr_gpu/"><code>orr_gpu</code></a></li>
  <li><a href="/rust/orr_scene/"><code>orr_scene</code></a></li>
  <li><a href="/rust/orr_pack/"><code>orr_pack</code></a></li>
  <li><a href="/rust/orr_lighting/"><code>orr_lighting</code></a></li>
  <li><a href="/rust/orr_output/"><code>orr_output</code></a></li>
  <li><a href="/rust/orr_math/"><code>orr_math</code></a></li>
  <li><a href="/rust/orr_anr/"><code>orr_anr</code></a></li>
  <li><a href="/rust/orr_dlss/"><code>orr_dlss</code></a></li>
  <li><a href="/rust/orr_metalfx/"><code>orr_metalfx</code></a></li>
  <li><a href="/rust/orr_oidn/"><code>orr_oidn</code></a></li>
  <li><a href="/rust/orr_io/"><code>orr_io</code></a></li>
  <li><a href="/rust/orr_memory/"><code>orr_memory</code></a></li>
  <li><a href="/rust/orr_window/"><code>orr_window</code></a></li>
</ul>

## Two ways to get started

1. **Build your own app (recommended):** Follow [Setup](/start/setup/) to install the prerequisites
   and fetch orr's build tools, then follow [Create your app](/start/your-app/) to wire up a fresh
   Cargo project.
2. **Try the examples first:** If you want to see orr running before writing code, jump
   straight to [Try the examples](/start/examples/) to run `viewer`, or open your own glTF/USD
   models with [the `orr` command](/start/cli/).
