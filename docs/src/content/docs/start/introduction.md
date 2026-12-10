---
title: Introduction
description: What orr is, what hardware it targets, how its crates fit together, and where to start.
sidebar:
  order: 1
---

Welcome to **orr** (OpenPBR Raytracing Renderer) — an experimental, path-tracing-first renderer for
Rust targeting modern GPUs on Vulkan and Apple silicon (Metal 4).

If you want to drop a path tracer into your own Rust application, this guide will get your
environment set up, walk you through creating your project, and help you build a solid base: a
window, cooked assets, a lit scene, a sky, ray reconstruction, and a UI overlay.

## What orr owns — and what you own

orr is a renderer, not an engine or framework:

- **Your application owns** the window and event loop (for example with `winit`), input handling,
  camera controls, simulation, and world state.
- **orr owns** the GPU scene, meshlet LOD and culling, path tracing, asset streaming, ray
  reconstruction (DLSS / MetalFX), exposure, tonemapping, and frame presentation.

There is no render graph, scene graph, or ECS to adopt. Each frame follows a fixed order on your
render thread: open the frame, write changes (transforms, lights, materials) straight into mapped
GPU memory, update the scenes, render your views, and end the frame.

## Hardware and platform support

orr targets modern GPU features without older fallbacks:

| Platform | GPU & Driver | Upscaling & Ray Reconstruction |
| --- | --- | --- |
| **Windows** | NVIDIA RTX GPU with a current driver | **DLSS** (Ray Reconstruction, Super Resolution, DLAA, Frame Generation) via NVIDIA's DLSS SDK |
| **macOS** | Apple silicon on a current macOS with Xcode and its Metal toolchain | **MetalFX** (Ray Reconstruction, upscaling, frame interpolation) built into the macOS SDK |
| **Linux** | NVIDIA RTX GPU with a current driver | Runs without DLSS (NGX linking is Windows-only for now) |

On x86-64, orr also targets a modern CPU level configured via `target-cpu` in its
`.cargo/config.toml`.

## A tour of the crates

The repository contains several crates, each with a focused job. You don't need all of them — most
apps start with three or four:

### Crates you typically depend on

| Crate | What it does |
| --- | --- |
| `orr` | The renderer itself (`Renderer`, `Frame`, `LitView`, `ViewHooks`), plus its sub-crates as short modules (`orr::gpu`, `orr::scene`, `orr::lighting`, `orr::output`, `orr::pack`, and `orr::math`) so you don't need to depend on them separately. |
| `orr_cook` | Asset cooker (both a CLI tool and a Rust library) that turns glTF, USD, MaterialX, images, and OpenVDB volumes into GPU-ready `.orr` packs. |
| `orr_color` | Color space math and conversions — especially handy because orr renders in linear **Rec.2020** (`rec709_to_rec2020`). |

### Optional building blocks

| Crate | When to add it |
| --- | --- |
| `orr_atmosphere` | Physically based spectral sky, sun, moon, and aerial perspective (haze/fog). |
| `orr_shaders` | Used in `build.rs` to link `orr_atmosphere` or your own Slang shaders into orr's kernels. |
| `orr_animation` | Skeletal animation playback, nested crossfades, two-bone IK, and GPU skinning pools. |
| `orr_egui` | Paints an `egui` UI into orr's transparent UI layer. |
| `orr_gpui` | Paints a `gpui` UI into orr's transparent UI layer. |

Every published crate's types and methods are documented in the [Rust API reference](/rust/).

Lower-level crates (`orr_gpu`, `orr_scene`, `orr_pack`, `orr_lighting`, `orr_output`, `orr_math`,
`orr_dlss`, `orr_metalfx`, `orr_io`, `orr_memory`, `orr_window`) are implementation layers that
`orr` ties together and exposes through its modules.

## Two ways to get started

1. **Build your own app (recommended):** Follow [Setup](/start/setup/) to install the prerequisites
   and fetch orr's build tools, then follow [Create your app](/start/your-app/) to wire up a fresh
   Cargo project.
2. **Try the examples first:** If you want to see orr running before writing code, complete
   [Setup](/start/setup/) and jump straight to [Try the examples](/start/examples/) to run `viewer`
   or inspect your own glTF/USD models with `scene-viewer`.
